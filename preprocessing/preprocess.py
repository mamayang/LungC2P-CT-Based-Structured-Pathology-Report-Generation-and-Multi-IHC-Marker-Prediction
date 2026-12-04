from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Tuple

try:
    import SimpleITK as sitk
except ImportError as exc:  # pragma: no cover - dependency hint for runtime
    sitk = None
    SIMPLEITK_IMPORT_ERROR = exc

import numpy as np
from PIL import Image


VOLUME_SUFFIXES = (".nrrd", ".nii.gz", ".nii")


def natural_key(s: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


def volume_stem(path: Path) -> str:
    name = path.name
    lower = name.lower()
    if lower.endswith(".nii.gz"):
        return name[:-7]
    return path.stem


def is_volume_file(path: Path) -> bool:
    lower = path.name.lower()
    return any(lower.endswith(suffix) for suffix in VOLUME_SUFFIXES)


def is_image_label_layout(root: Path) -> bool:
    return (Path(root) / "image").is_dir() and (Path(root) / "label").is_dir()


# Manuscript default: largest tumour-mask slice + up to 3 neighbours each side.
PAPER_MAX_SLICES = 7


@dataclass
class PreprocessConfig:
    input_root: Path
    output_root: Path
    min_size: int = 224
    overwrite: bool = False
    hospital_name: str | None = None
    # Cap on contiguous axial slices written per case (paper uses <= 7).
    max_slices: int = PAPER_MAX_SLICES


class CTPreprocessor:
    """Standalone CT + tumor mask preprocessing.

    Supports two layouts:
    1) Case folder: ``Case_xxx/image.nrrd`` + ``Case_xxx/DL_mask.nrrd``
    2) Hospital folders: ``hospital/image/Case_xxx.nrrd`` + ``hospital/label/Case_xxx.nrrd``

    Slice policy (aligned with the manuscript):
    - Rank axial slices by tumour-mask area; take the largest as the centre.
    - Keep a contiguous z-window of up to ``max_slices`` neighbours around it.
    - Crop with the per-slice mask bounding box, but **do not** zero CT outside
      the mask so peri-tumour parenchyma inside the crop is preserved.
    """

    def __init__(self, config: PreprocessConfig):
        self.config = config
        self.config.input_root = Path(self.config.input_root).resolve()
        self.config.output_root = Path(self.config.output_root).resolve()
        self.config.output_root.mkdir(parents=True, exist_ok=True)
        self.config.max_slices = max(1, min(int(self.config.max_slices), PAPER_MAX_SLICES))

    def load_volume(self, file_path: Path) -> np.ndarray:
        if sitk is None:
            raise ImportError(
                "SimpleITK is required to read NRRD/NIfTI volumes. "
                f"Import error: {SIMPLEITK_IMPORT_ERROR}"
            )
        img = sitk.ReadImage(str(file_path))
        array = sitk.GetArrayFromImage(img).astype(np.float32)
        if array.ndim == 3:
            array = np.transpose(array, (1, 2, 0))
        return array

    def save_slice(self, array: np.ndarray, out_path: Path) -> None:
        window_width = 1400.0
        window_level = -500.0
        lower = window_level - window_width / 2.0
        upper = window_level + window_width / 2.0
        array = np.clip(array, lower, upper)
        array = ((array - lower) / (upper - lower) * 255.0).astype(np.uint8)
        Image.fromarray(array).convert("L").save(out_path)

    def has_existing_slices(self, output_dir: Path) -> bool:
        if not output_dir.exists():
            return False
        for name in os.listdir(output_dir):
            if name.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".tiff")):
                return True
        return False

    @staticmethod
    def _mask_bbox(mask_slice: np.ndarray) -> Tuple[int, int, int, int] | None:
        coords = np.argwhere(mask_slice > 0)
        if coords.size == 0:
            return None
        row0, col0 = coords.min(axis=0)
        row1, col1 = coords.max(axis=0) + 1
        return int(row0), int(row1), int(col0), int(col1)

    def _select_contiguous_indices(self, areas: List[int]) -> List[int]:
        """Largest-mask centre + anatomically adjacent slices (paper rule)."""
        n = len(areas)
        if n == 0:
            return []
        if max(areas) <= 0:
            return []
        centre = max(range(n), key=lambda i: (areas[i], -abs(i - n // 2)))
        limit = self.config.max_slices
        half = limit // 2
        start = max(0, centre - half)
        end = min(n, start + limit)
        start = max(0, end - limit)
        return list(range(start, end))

    def extract_slices(self, ct_file: Path, mask_file: Path, output_dir: Path) -> int:
        ct_all = self.load_volume(ct_file)
        mask_all = self.load_volume(mask_file)
        if ct_all.shape[-1] != mask_all.shape[-1]:
            raise ValueError(f"CT/mask slice count mismatch: {ct_all.shape} vs {mask_all.shape}")

        output_dir.mkdir(parents=True, exist_ok=True)
        n_slices = mask_all.shape[-1]
        areas = [int(np.count_nonzero(mask_all[..., idx] > 0)) for idx in range(n_slices)]
        selected = self._select_contiguous_indices(areas)
        if not selected:
            print(f"[WARN] no valid tumor slices extracted from {ct_file.name} and {mask_file.name}")
            return 0

        centre = max(selected, key=lambda i: (areas[i], -abs(i - selected[len(selected) // 2])))
        centre_bbox = self._mask_bbox(mask_all[..., centre])
        if centre_bbox is None:
            print(f"[WARN] centre slice has empty mask: {ct_file.name} z={centre}")
            return 0

        # Drop stale slices when re-extracting with the contiguous policy.
        for name in list(os.listdir(output_dir)):
            if name.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".tiff")):
                try:
                    (output_dir / name).unlink()
                except OSError:
                    pass

        count = 0
        for idx in selected:
            try:
                ct_slice = ct_all[..., idx]
                mask_slice = mask_all[..., idx]
                bbox = self._mask_bbox(mask_slice) or centre_bbox
                row0, row1, col0, col1 = bbox
                # Keep native CT intensities inside the crop (no mask zeroing).
                cropped = ct_slice[row0:row1, col0:col1]
                area = areas[idx]
                slice_name = (
                    f"slice_{count:04d}_z{idx:04d}_a{area:06d}_"
                    f"x{col0:04d}-{col1 - 1:04d}_y{row0:04d}-{row1 - 1:04d}.png"
                )
                self.save_slice(cropped, output_dir / slice_name)
                count += 1
            except Exception as exc:
                print(f"[WARN] failed to process {ct_file.name} slice {idx}: {exc}")
        if count == 0:
            print(f"[WARN] no valid tumor slices extracted from {ct_file.name} and {mask_file.name}")
        else:
            print(
                f"[INFO] {ct_file.name}: wrote {count} contiguous slices "
                f"(centre z={centre}, area={areas[centre]}, max_slices={self.config.max_slices})"
            )
        return count

    def _iter_image_label_pairs(self, hosp_dir: Path) -> Iterable[Tuple[Path, Path, str, str]]:
        image_dir = hosp_dir / "image"
        label_dir = hosp_dir / "label"
        hosp_name = self.config.hospital_name or hosp_dir.name
        label_files = sorted(
            [p for p in label_dir.iterdir() if p.is_file() and is_volume_file(p)],
            key=lambda p: natural_key(p.name),
        )
        for mask_file in label_files:
            # Prefer exact same filename under image/, then same stem with common suffixes.
            ct_file = image_dir / mask_file.name
            if not ct_file.exists():
                stem = volume_stem(mask_file)
                ct_file = None
                for suffix in VOLUME_SUFFIXES:
                    candidate = image_dir / f"{stem}{suffix}"
                    if candidate.exists() and candidate.is_file():
                        ct_file = candidate
                        break
            if ct_file is None or not ct_file.exists():
                print(f"[WARN] {hosp_name}: label={mask_file.name} 在 image/ 中找不到同名 CT")
                continue
            yield ct_file, mask_file, hosp_name, volume_stem(mask_file)

    def _iter_case_dir_pair(self, case_dir: Path) -> Iterable[Tuple[Path, Path, str, str]]:
        ct_file = None
        mask_file = None
        for name in ("image.nrrd", "image.nii.gz", "image.nii"):
            candidate = case_dir / name
            if candidate.exists() and candidate.is_file():
                ct_file = candidate
                break
        for name in (
            "DL_mask.nrrd",
            "DL_mask.nii.gz",
            "DL_mask.nii",
            "mask.nrrd",
            "mask.nii.gz",
            "mask.nii",
            "tumor_mask.nrrd",
            "tumor_mask.nii.gz",
            "tumor_mask.nii",
            "label.nrrd",
            "label.nii.gz",
            "label.nii",
        ):
            candidate = case_dir / name
            if candidate.exists() and candidate.is_file():
                mask_file = candidate
                break
        if ct_file is None or mask_file is None:
            print(f"[WARN] missing image/mask in case dir: {case_dir}")
            return
        hosp_name = self.config.hospital_name or case_dir.parent.name
        yield ct_file, mask_file, hosp_name, case_dir.name

    def iter_pairs(self) -> Iterable[Tuple[Path, Path, str, str]]:
        root = self.config.input_root
        if not root.is_dir():
            return iter(())
        if is_image_label_layout(root):
            yield from self._iter_image_label_pairs(root)
            return
        yield from self._iter_case_dir_pair(root)

    def _case_output_dir(self, hosp_name: str, case_id: str) -> Path:
        return self.config.output_root / hosp_name / case_id / "slice_data"

    def run(self) -> List[Path]:
        outputs: List[Path] = []
        matched_cases = 0
        for ct_file, mask_file, hosp_name, case_id in self.iter_pairs():
            matched_cases += 1
            case_out = self._case_output_dir(hosp_name, case_id)
            if case_out.exists() and self.has_existing_slices(case_out) and not self.config.overwrite:
                print(
                    f"[INFO] {case_id}: keep existing slices "
                    f"(pass overwrite=True to regenerate contiguous / non-zeroed crops)"
                )
                outputs.append(case_out)
                continue
            case_out.mkdir(parents=True, exist_ok=True)
            try:
                extracted = self.extract_slices(ct_file, mask_file, case_out)
                if extracted == 0:
                    print(f"[WARN] {case_id}: preprocessing finished but no slices were written")
            except Exception as exc:
                print(f"[WARN] {case_id}: preprocessing failed: {exc}")
                continue
            outputs.append(case_out)
        if matched_cases == 0:
            print(f"[WARN] no CT/mask pairs found under: {self.config.input_root}")
            print(
                "[WARN] supported layouts: "
                "1) hospital/image/Case_xxx.nrrd + hospital/label/Case_xxx.nrrd; "
                "2) Case_xxx/image.nrrd + Case_xxx/DL_mask.nrrd"
            )
        return outputs
