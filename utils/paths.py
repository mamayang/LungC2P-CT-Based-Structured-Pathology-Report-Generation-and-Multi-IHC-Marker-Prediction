from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DatasetLayout:
    """Resolved layout for a given ``.../Original`` dataset_root."""

    original_root: Path
    workspace_base: Path
    auto_pre_root: Path
    dataset_out_root: Path
    train_json: Path
    val_json: Path


def resolve_dataset_layout(
    dataset_root: str | Path,
    *,
    mode: str = "train",
    max_slices: int | None = None,
    max_slices_test: int | None = None,
    hospital_split: bool = False,
) -> DatasetLayout:
    """Resolve Original / Auto_preprocessed / dataset_outputs from dataset_root.

    ``dataset_root`` must point to the ``Original`` directory itself, e.g.
    ``dataset_dual_seg/Original`` or ``dataset/Original``.

    Then:
      Auto_preprocessed -> <parent>/Auto_preprocessed
      QAtest.json       -> <parent>/dataset_outputs/<mode>/QAtest.json

    When ``max_slices`` / ``max_slices_test`` are given, the split JSON names
    carry a suffix, e.g. ``QAdata_slice_6.json`` / ``QAtest_slice_6.json``.
    """
    original_root = Path(dataset_root).expanduser().resolve()
    if (original_root / "Original").is_dir():
        raise ValueError(
            "dataset_root must point to the Original directory itself "
            f"(e.g. dataset_dual_seg/Original), not its parent: {original_root}"
        )
    if original_root.name != "Original":
        raise ValueError(
            "dataset_root must be a directory named Original "
            f"(e.g. dataset_dual_seg/Original), got: {original_root}"
        )
    workspace_base = original_root.parent
    auto_pre_root = workspace_base / "Auto_preprocessed"
    dataset_out_root = workspace_base / "dataset_outputs" / mode
    if hospital_split:
        train_name = f"QAtrain_hospital_slice_{max_slices}.json" if max_slices else "QAtrain_hospital.json"
        val_name = f"QAval_hospital_slice_{max_slices_test}.json" if max_slices_test else "QAval_hospital.json"
    else:
        train_name = f"QAdata_slice_{max_slices}.json" if max_slices else "QAdata.json"
        val_name = f"QAtest_slice_{max_slices_test}.json" if max_slices_test else "QAtest.json"
    return DatasetLayout(
        original_root=original_root,
        workspace_base=workspace_base,
        auto_pre_root=auto_pre_root,
        dataset_out_root=dataset_out_root,
        train_json=dataset_out_root / train_name,
        val_json=dataset_out_root / val_name,
    )
