from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple


@dataclass
class FoldSplitConfig:
    external_hospital: str
    num_folds: int = 5
    seed: int = 42
    shuffle: bool = True

from openpyxl import load_workbook
from PIL import Image


QUERY_SUFFIX = "该患者病灶切片如上,请生成其病理报告与免疫组结果。"


def natural_key(s: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


@dataclass
class DatasetBuildConfig:
    root: Path
    excel_root: Path | None = None
    excel_name: str = "ID_Pathological_results.xlsx"
    train_out: Path = Path("QAdata.json")
    val_out: Path = Path("QAtest.json")
    max_slices: int = 12
    max_slices_test: int = 6
    shuffle: bool = True
    seed: int = 42
    test_hospitals: Optional[Set[str]] = None
    train_hospitals: Optional[Set[str]] = None
    test_out: Path | None = None
    exclude_cases: Optional[Set[str]] = None
    min_response_len: int = 5
    dataset_mode: str = "train"
    cv_mode: bool = False


def read_xlsx_rows(xlsx_path: Path, sheet=0, header_row: int = 1):
    wb = load_workbook(filename=str(xlsx_path), read_only=True, data_only=True)
    ws = wb.worksheets[sheet] if isinstance(sheet, int) else wb[sheet]
    columns = []
    out_rows = []
    for i, row in enumerate(ws.iter_rows(values_only=True), start=1):
        if i < header_row:
            continue
        if i == header_row:
            columns = [str(c).strip() if c is not None else "" for c in row]
            continue
        if not any(v is not None and str(v).strip() != "" for v in row):
            continue
        r = {}
        for cidx, col in enumerate(columns):
            if col:
                r[col] = row[cidx] if cidx < len(row) else None
        out_rows.append(r)
    return columns, out_rows


def find_excel_for_root(root: Path, preferred_name: str, excel_root: Path | None = None) -> Path:
    search_roots = []
    if excel_root is not None:
        search_roots.append(Path(excel_root).resolve())
    search_roots.append(Path(root).resolve())

    for search_root in search_roots:
        preferred = search_root / preferred_name
        if preferred.exists():
            return preferred
        xlsx_candidates = sorted(search_root.rglob("*.xlsx"), key=lambda p: natural_key(p.name))
        for x in xlsx_candidates:
            if x.name != preferred_name:
                continue
            return x
        for x in xlsx_candidates:
            try:
                cols, _ = read_xlsx_rows(x, sheet=0, header_row=1)
                cols = {str(c).strip().lower() for c in cols}
                if {"id", "text"}.issubset(cols):
                    return x
            except Exception:
                pass
    return Path()


def find_excel_for_hospital(hosp_dir: Path, preferred_name: str, excel_root: Path | None = None) -> Path:
    search_dirs = [hosp_dir]
    if excel_root is not None:
        excel_root = Path(excel_root).resolve()
        search_dirs.append(excel_root)
        search_dirs.append(excel_root / hosp_dir.name)
    seen: set[Path] = set()
    matches: list[Path] = []
    for search_dir in search_dirs:
        if not search_dir.is_dir():
            continue
        for p in sorted(search_dir.glob("*.xlsx"), key=lambda p: natural_key(p.name)):
            if "ID_Pathological" in p.name:
                rp = p.resolve()
                if rp not in seen:
                    seen.add(rp)
                    matches.append(rp)
    if not matches:
        searched = ", ".join(str(d) for d in search_dirs if d.is_dir())
        raise FileNotFoundError(
            f"[ERROR] Hospital '{hosp_dir.name}': no xlsx file containing 'ID_Pathological' found under {searched}"
        )
    if len(matches) > 1:
        candidates = ", ".join(str(p) for p in matches)
        raise ValueError(
            f"[ERROR] Hospital '{hosp_dir.name}': multiple xlsx files containing 'ID_Pathological' found: {candidates}. "
            "Keep exactly one such file per hospital folder."
        )
    return matches[0]


def load_id2text(excel_path: Path) -> Dict[str, str]:
    cols, rows = read_xlsx_rows(excel_path, sheet=0, header_row=1)
    norm = lambda s: str(s).strip().lower()
    col_norm_map = {norm(c): c for c in cols if str(c).strip()}
    id_keys = {"id", "patient_id", "??", "????"}
    text_keys = {"text", "????", "result", "label", "??", "????", "pathological result"}
    id_col = next((col_norm_map[k] for k in id_keys if k in col_norm_map), None)
    text_col = next((col_norm_map[k] for k in text_keys if k in col_norm_map), None)
    if not id_col or not text_col:
        raise ValueError(f"Excel missing id/text columns: {excel_path} (got: {cols})")
    out = {}
    for r in rows:
        rid = r.get(id_col, None)
        if rid is None:
            continue
        rid_str = str(rid).strip()
        if rid_str and rid_str not in out:
            t = r.get(text_col, "")
            out[rid_str] = "" if t is None else str(t)
    return out


def normalize_case_id(s: str) -> str:
    """Return canonical case key for matching.

    Examples:
    - Case_532 -> case_532
    - Henan_SCLC_Case_023 -> henan_sclc_case_23
    - Lung218 -> lung_218
    """
    if s is None:
        return ""
    t = str(s).strip()
    if not t:
        return ""
    # Excel may store numeric ids as floats, e.g. 2.0
    if re.fullmatch(r"\d+\.0+", t):
        t = t.split(".", 1)[0]
    t = re.sub(r"_\(\s*dl\s*\)\s*$", "", t, flags=re.IGNORECASE).strip()
    m = re.match(r"Case_0*(\d+)$", t, flags=re.IGNORECASE)
    if m:
        return f"case_{int(m.group(1))}"
    m = re.match(r"Henan_SCLC_Case_0*(\d+)$", t, flags=re.IGNORECASE)
    if m:
        return f"henan_sclc_case_{int(m.group(1))}"
    m = re.match(r"Lung_?0*(\d+)$", t, flags=re.IGNORECASE)
    if m:
        return f"lung_{int(m.group(1))}"
    m = re.match(r"(.+?)_0*(\d+)$", t, flags=re.IGNORECASE)
    if m:
        return f"{m.group(1).lower()}_{int(m.group(2))}"
    m = re.match(r"([a-zA-Z]+)0*(\d+)$", t)
    if m:
        return f"{m.group(1).lower()}_{int(m.group(2))}"
    return t.lower()


def find_patient_dir(
    id_str: str,
    patient_map: Dict[str, Path],
    patient_dirs: Sequence[Path],
) -> Optional[Path]:
    raw = str(id_str).strip()
    if re.fullmatch(r"\d+\.0+", raw):
        raw = raw.split(".", 1)[0]
    candidates = [raw]
    if raw.isdigit():
        candidates.extend((f"Case_{raw}", f"case_{raw}"))
    for candidate in candidates:
        key = normalize_case_id(candidate)
        if key and key in patient_map:
            return patient_map[key]
    return next((d for d in patient_dirs if d.name == raw), None)


def load_exclude_cases(excel_path: Path, column: str = "Empty_case") -> Set[str]:
    p = Path(excel_path).expanduser().resolve()
    if not p.exists():
        raise FileNotFoundError(f"Exclude Excel not found: {p}")

    cols, rows = read_xlsx_rows(p, sheet=0, header_row=1)
    want = str(column).strip().lower()
    col_map = {str(c).strip().lower(): c for c in cols}
    if want not in col_map:
        raise ValueError(f'Exclude Excel missing column "{column}" (got: {cols})')
    col = col_map[want]

    out: Set[str] = set()
    for r in rows:
        v = r.get(col, None)
        if v is None:
            continue
        cell = str(v).strip()
        if not cell:
            continue
        parts = [x.strip() for x in re.split(r"[,\s;]+", cell) if x.strip()]
        out.update(normalize_case_id(x) for x in parts if normalize_case_id(x))
    return out


def collect_case_images(case_dir: Path) -> List[str]:
    candidates = []
    for folder_name in ("resized_data", "slice_data", "slices_data"):
        slice_dir = case_dir / folder_name
        if slice_dir.exists() and slice_dir.is_dir():
            for p in sorted(slice_dir.rglob("*"), key=lambda x: natural_key(x.name)):
                if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".tiff"}:
                    candidates.append(p)
            if candidates:
                return [str(p.resolve()) for p in candidates]

    for name in ("image.nrrd", "image.nii.gz", "image.nii", "image.png", "image.jpg", "image.jpeg"):
        p = case_dir / name
        if p.exists() and p.is_file():
            candidates.append(p)
    return [str(p.resolve()) for p in candidates]


PAPER_MAX_SLICES = 7
_SLICE_Z_RE = re.compile(r"_z(\d+)_")
_SLICE_AREA_RE = re.compile(r"_a(\d+)_")


def estimate_slice_area(image_path: str) -> int:
    """Tumour-mask area used to locate the largest tumour slice.

    Prefer the ``_a######_`` token written by :mod:`preprocessing.preprocess`
    (true mask voxel count). Fall back to nonzero pixel count only for legacy
    PNGs that were saved with mask zeroing.
    """
    match = _SLICE_AREA_RE.search(Path(image_path).name)
    if match:
        return int(match.group(1))
    try:
        with Image.open(image_path) as im:
            gray = im.convert("L")
            gray.thumbnail((128, 128))
            try:
                import numpy as np

                return int(np.count_nonzero(np.asarray(gray) > 0))
            except Exception:
                return sum(1 for v in gray.getdata() if v > 0)
    except Exception:
        return 0


def _slice_z_index(path: str, fallback: int) -> int:
    match = _SLICE_Z_RE.search(Path(path).name)
    return int(match.group(1)) if match else fallback


def select_tumor_centered_slices(seq: Sequence[str], k: int) -> List[str]:
    """Paper rule: largest tumour-mask slice + contiguous neighbours in z.

    Slices are ordered by the z index in the filename
    (``slice_0000_z0042_a001234_...png``). The slice with the largest
    tumour-mask area is the centre; a contiguous axial window of up to
    ``min(k, 7)`` slices is kept (not a scattered top-k by area).
    """
    paths = list(seq)
    if not paths:
        return []
    limit = max(1, min(int(k), PAPER_MAX_SLICES))

    indexed = [(_slice_z_index(path, idx), idx, path) for idx, path in enumerate(paths)]
    indexed.sort(key=lambda item: (item[0], item[1]))
    ordered = [item[2] for item in indexed]
    if len(ordered) <= limit:
        return ordered

    areas = [estimate_slice_area(path) for path in ordered]
    centre = max(range(len(ordered)), key=lambda idx: (areas[idx], -abs(idx - len(ordered) // 2)))
    # Contiguous window around the centre (anatomical neighbours), not top-k.
    half = limit // 2
    start = max(0, centre - half)
    end = min(len(ordered), start + limit)
    start = max(0, end - limit)
    return ordered[start:end]


def select_top_slices_by_area(seq: Sequence[str], k: int) -> List[str]:
    """Backward-compatible alias for :func:`select_tumor_centered_slices`."""
    return select_tumor_centered_slices(seq, k)


def _make_query(images: Sequence[str]) -> str:
    return "<image>" * len(images) + f"\n{QUERY_SUFFIX}"


def _finalize_item(
    hospital_id: str,
    patient_id: str,
    response: str,
    images: Sequence[str],
    max_slices: int,
    dataset_mode: str,
) -> dict:
    selected = select_tumor_centered_slices(images, max_slices)
    return {
        "mode": dataset_mode,
        "hospital_id": hospital_id,
        "patient_id": patient_id,
        "query": _make_query(selected),
        "response": response,
        "images": selected,
    }


def build_train_val_dataset(config: DatasetBuildConfig) -> Tuple[List[dict], List[dict], dict]:
    root = Path(config.root).expanduser().resolve()
    excel_root = Path(config.excel_root).resolve() if config.excel_root else root
    train_items: List[dict] = []
    val_items: List[dict] = []
    pooled: List[dict] = []

    stat = {
        "hospitals": 0,
        "patients": 0,
        "cases_with_images": 0,
        "rows_skipped_empty_text": 0,
        "rows_skipped_no_images": 0,
        "rows_skipped_no_match": 0,
        "rows_skipped_excluded": 0,
        "train": 0,
        "val": 0,
    }

    reserved_dirs = {
        "preprocessed",
        "resized",
        "dataset_outputs",
        "__pycache__",
        "Original",
        "Auto_preprocessed",
        "image",
        "label",
    }
    hospital_dirs = sorted(
        [d for d in root.iterdir() if d.is_dir() and not d.name.startswith(".") and d.name not in reserved_dirs],
        key=lambda p: natural_key(p.name),
    )

    only_one_hospital = len(hospital_dirs) == 1
    use_pool_split = config.test_hospitals is None or only_one_hospital
    # Hospital split: train_hospitals build a 4:1 train/val pool, test_hospitals
    # go to a separate OOD test set (never used for training/early stopping).
    use_hospital_split = (
        config.train_hospitals is not None
        and config.test_hospitals is not None
        and not only_one_hospital
    )
    if use_hospital_split:
        use_pool_split = False
    if only_one_hospital and config.test_hospitals is not None:
        print("[WARN] Only one hospital found; ignore test_hospitals and use random 4:1 split.")

    train_pool: List[dict] = []
    test_pool: List[dict] = []

    skip_patient_names = {"image", "label", "slices_data", "slice_data", "resized_data", "__pycache__"}
    for hosp_dir in hospital_dirs:
        stat["hospitals"] += 1
        is_test_hospital = False
        if not use_pool_split and config.test_hospitals is not None:
            is_test_hospital = hosp_dir.name.lower() in config.test_hospitals

        excel_path = find_excel_for_hospital(hosp_dir, config.excel_name, excel_root)
        if not excel_path.exists():
            print(f"[WARN] Skip {hosp_dir.name}: Excel not found")
            continue

        id2text = load_id2text(excel_path)
        exclude_keys = (
            {normalize_case_id(x) for x in config.exclude_cases if normalize_case_id(x)}
            if config.exclude_cases
            else set()
        )
        patient_dirs = sorted(
            [
                d
                for d in hosp_dir.iterdir()
                if d.is_dir() and not d.name.startswith(".") and d.name not in skip_patient_names
            ],
            key=lambda p: natural_key(p.name),
        )
        patient_map = {normalize_case_id(d.name): d for d in patient_dirs}
        stat["patients"] += len(patient_dirs)

        for id_str, text in id2text.items():
            pid = normalize_case_id(str(id_str))
            if exclude_keys and pid in exclude_keys:
                stat["rows_skipped_excluded"] += 1
                continue
            if len(str(text).strip()) < config.min_response_len:
                stat["rows_skipped_empty_text"] += 1
                continue

            patient_dir = find_patient_dir(str(id_str), patient_map, patient_dirs)
            if patient_dir is None:
                stat["rows_skipped_no_match"] += 1
                print(
                    f"[WARN] {hosp_dir.name}: id={id_str} "
                    f"no matching preprocessed case folder "
                    f"(Excel has this id, but no CT/mask or slice output; skipped)"
                )
                continue

            images = collect_case_images(patient_dir)
            if not images:
                stat["rows_skipped_no_images"] += 1
                print(
                    f"[WARN] {hosp_dir.name}/{patient_dir.name}: "
                    f"case folder exists but no slice images; skipped"
                )
                continue

            stat["cases_with_images"] += 1
            raw = {
                "hospital_id": hosp_dir.name,
                "patient_id": patient_dir.name,
                "response": text,
                "images": images,
            }
            if use_hospital_split:
                hname = hosp_dir.name.lower()
                if hname in (config.test_hospitals or set()):
                    test_pool.append(raw)
                elif hname in (config.train_hospitals or set()):
                    train_pool.append(raw)
                else:
                    print(f"[INFO] Skip hospital {hosp_dir.name}: not in train/test lists")
                    continue
            elif use_pool_split:
                pooled.append(raw)
            else:
                if is_test_hospital:
                    val_items.append(
                        _finalize_item(
                            raw["hospital_id"],
                            raw["patient_id"],
                            raw["response"],
                            raw["images"],
                            config.max_slices_test,
                            config.dataset_mode,
                        )
                    )
                else:
                    train_items.append(
                        _finalize_item(
                            raw["hospital_id"],
                            raw["patient_id"],
                            raw["response"],
                            raw["images"],
                            config.max_slices,
                            config.dataset_mode,
                        )
                    )

    if use_hospital_split and (train_pool or test_pool):
        rng = random.Random(config.seed)
        if config.shuffle:
            rng.shuffle(train_pool)
        split = int(len(train_pool) * 0.8)
        print(
            f"[INFO] hospital split: train_pool={len(train_pool)} "
            f"(train={split}, val={len(train_pool) - split}), "
            f"ood_test={len(test_pool)}; this may take a while",
            flush=True,
        )
        for i, raw in enumerate(train_pool[:split], start=1):
            train_items.append(
                _finalize_item(
                    raw["hospital_id"],
                    raw["patient_id"],
                    raw["response"],
                    raw["images"],
                    config.max_slices,
                    config.dataset_mode,
                )
            )
            if i == 1 or i % 50 == 0 or i == split:
                print(f"[INFO] finalized train cases {i}/{split}", flush=True)
        val_total = len(train_pool) - split
        for i, raw in enumerate(train_pool[split:], start=1):
            val_items.append(
                _finalize_item(
                    raw["hospital_id"],
                    raw["patient_id"],
                    raw["response"],
                    raw["images"],
                    config.max_slices_test,
                    config.dataset_mode,
                )
            )
            if i == 1 or i % 50 == 0 or i == val_total:
                print(f"[INFO] finalized val cases {i}/{val_total}", flush=True)
        test_items: List[dict] = []
        for i, raw in enumerate(test_pool, start=1):
            test_items.append(
                _finalize_item(
                    raw["hospital_id"],
                    raw["patient_id"],
                    raw["response"],
                    raw["images"],
                    config.max_slices_test,
                    config.dataset_mode,
                )
            )
            if i == 1 or i % 50 == 0 or i == len(test_pool):
                print(f"[INFO] finalized ood-test cases {i}/{len(test_pool)}", flush=True)
        if config.test_out is not None:
            dump_dataset(test_items, Path(config.test_out))
            print(f"[INFO] wrote ood-test dataset {config.test_out} (n={len(test_items)})", flush=True)
        stat["ood_test"] = len(test_items)

    if use_pool_split and pooled:
        rng = random.Random(config.seed)
        if config.shuffle:
            rng.shuffle(pooled)
        split = int(len(pooled) * 0.8)
        print(
            f"[INFO] selecting top slices for {len(pooled)} cases "
            f"(train={split}, val={len(pooled) - split}); this may take a while",
            flush=True,
        )
        for i, raw in enumerate(pooled[:split], start=1):
            train_items.append(
                _finalize_item(
                    raw["hospital_id"],
                    raw["patient_id"],
                    raw["response"],
                    raw["images"],
                    config.max_slices,
                    config.dataset_mode,
                )
            )
            if i == 1 or i % 50 == 0 or i == split:
                print(f"[INFO] finalized train cases {i}/{split}", flush=True)
        val_total = len(pooled) - split
        for i, raw in enumerate(pooled[split:], start=1):
            val_items.append(
                _finalize_item(
                    raw["hospital_id"],
                    raw["patient_id"],
                    raw["response"],
                    raw["images"],
                    config.max_slices_test,
                    config.dataset_mode,
                )
            )
            if i == 1 or i % 50 == 0 or i == val_total:
                print(f"[INFO] finalized val cases {i}/{val_total}", flush=True)

    stat["train"] = len(train_items)
    stat["val"] = len(val_items)
    print(f"[INFO] dataset items ready: train={stat['train']} val={stat['val']}", flush=True)
    return train_items, val_items, stat


def dump_dataset(items: List[dict], out_path: Path) -> None:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")


def parse_test_hospitals(raw: str | None) -> Optional[Set[str]]:
    if not raw or not str(raw).strip():
        return None
    names = [x.strip() for x in re.split(r"[,\s;]+", str(raw).strip()) if x.strip()]
    return {n.lower() for n in names} if names else None


def parse_train_hospitals(raw: str | None) -> Optional[Set[str]]:
    if not raw or not str(raw).strip():
        return None
    names = [x.strip() for x in re.split(r"[,\s;]+", str(raw).strip()) if x.strip()]
    return {n.lower() for n in names} if names else None


def split_kfold(items: Sequence[dict], num_folds: int = 5, seed: int = 42, shuffle: bool = True) -> List[List[dict]]:
    data = list(items)
    if shuffle:
        rng = random.Random(seed)
        rng.shuffle(data)
    folds: List[List[dict]] = [[] for _ in range(num_folds)]
    for idx, item in enumerate(data):
        folds[idx % num_folds].append(item)
    return folds


def build_kfold_datasets(items: Sequence[dict], num_folds: int = 5, seed: int = 42, shuffle: bool = True) -> List[Tuple[List[dict], List[dict]]]:
    folds = split_kfold(items, num_folds=num_folds, seed=seed, shuffle=shuffle)
    out: List[Tuple[List[dict], List[dict]]] = []
    for i in range(num_folds):
        val_items = list(folds[i])
        train_items: List[dict] = []
        for j, fold in enumerate(folds):
            if j != i:
                train_items.extend(fold)
        out.append((train_items, val_items))
    return out
