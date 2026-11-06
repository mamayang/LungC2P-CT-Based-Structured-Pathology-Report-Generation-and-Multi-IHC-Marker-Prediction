#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Build ms-swift DPO preference jsonl from s2 Excel (Case Detail).

Preference pairs come from Ground Truth vs Generation Result.
Slice images are joined from an eval jsonl by case ID.

chosen / rejected keep the s2 ``Fields:`` schema, but **omit Location and
Tumor size** for DPO (those will be re-injected later by another pipeline):

    Fields:
    Cancer type: ...
    Differentiation: ...
    Growth patterns: ...
    Invasion: ...
    Margin: ...
    Immunohistochemistry: ...

Primary path (C): parse existing Field: value lines, then assemble (drop Loc/Size).
Fallback path (A): heuristic structure of free-form Pred/GT, then assemble.
Never write raw semicolon Pred text into rejected_response.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path
from typing import Any

from dataset_builder import QUERY_SUFFIX, select_top_slices_by_area


# Full s2 field order (used when parsing source text).
STRUCTURED_FIELD_ORDER = [
    "Location",
    "Cancer type",
    "Differentiation",
    "Growth patterns",
    "Tumor size",
    "Invasion",
    "Margin",
    "Immunohistochemistry",
]
# DPO training targets: Location / Tumor size are intentionally excluded.
# Margin is tolerated when parsing legacy reports but is not part of the
# optimised five-field schema used by AW-DPO (Supplementary Table S5).
DPO_FIELD_ORDER = [
    "Cancer type",
    "Differentiation",
    "Growth patterns",
    "Invasion",
    "Immunohistochemistry",
]
DPO_DROP_FIELDS = {"Location", "Tumor size"}
DPO_IGNORED_FIELDS = {"Margin"}

FIELD_ALIASES = {
    "location": "Location",
    "cancer type": "Cancer type",
    "cancer_type": "Cancer type",
    "diagnosis": "Cancer type",
    "differentiation": "Differentiation",
    "differentiation & patterns": "Differentiation",
    "differentiation and patterns": "Differentiation",
    "growth patterns": "Growth patterns",
    "growth_patterns": "Growth patterns",
    "patterns": "Growth patterns",
    "tumor size": "Tumor size",
    "tumor_size": "Tumor size",
    "invasion": "Invasion",
    "margin": "Margin",
    "accompanying changes": "Margin",
    "accompanying_changes": "Margin",
    "immunohistochemistry": "Immunohistochemistry",
    "ihc": "Immunohistochemistry",
}

FIELD_HEADER_RE = re.compile(
    r"^(Location|Cancer type|Differentiation|Growth patterns|Tumor size|Invasion|Margin|Immunohistochemistry)\s*:\s*(.*)$",
    flags=re.IGNORECASE,
)

IHC_MARKER_HINT = re.compile(
    r"\b(?:TTF\s*-?\s*1|Napsin\s*A|CD\s*56|P\s*63|P\s*40|Syn(?:aptophysin)?|"
    r"CgA|Chromogranin|CK\s*5\s*/?\s*6|Ki\s*-?\s*67)\b",
    flags=re.IGNORECASE,
)
SIZE_HINT = re.compile(
    r"\b\d+(?:\.\d+)?\s*[×xX]\s*\d+(?:\.\d+)?(?:\s*[×xX]\s*\d+(?:\.\d+)?)?\s*(?:cm|mm)\b"
    r"|\b\d+(?:\.\d+)?\s*(?:cm|mm)\b",
    flags=re.IGNORECASE,
)
STAGE_HINT = re.compile(r"\bp?T\d[a-c]?(?:N\d)?(?:M[x0-9])?\b", flags=re.IGNORECASE)


def drop_loc_size(fields: dict[str, str]) -> dict[str, str]:
    """Remove Location / Tumor size (and the ignored Margin) before assemble."""
    drop = DPO_DROP_FIELDS | DPO_IGNORED_FIELDS
    return {k: v for k, v in fields.items() if k not in drop and (v or "").strip()}


def assemble_structured(fields: dict[str, str]) -> str:
    """Assemble DPO target text: Fields: + the five optimised fields only."""
    kept = drop_loc_size(fields)
    lines = ["Fields:"]
    for name in DPO_FIELD_ORDER:
        value = (kept.get(name) or "").strip()
        if value:
            lines.append(f"{name}: {value}")
    return "\n".join(lines)


def validate_structured(text: str) -> bool:
    """Require Fields: header and only DPO_FIELD_ORDER keys in order."""
    if not text or not text.startswith("Fields:"):
        return False
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines or lines[0] != "Fields:":
        return False
    if len(lines) == 1:
        return False
    seen: list[str] = []
    for ln in lines[1:]:
        m = FIELD_HEADER_RE.match(ln)
        if not m:
            return False
        canon = FIELD_ALIASES[m.group(1).lower()]
        if canon in DPO_DROP_FIELDS:
            return False
        if canon in DPO_IGNORED_FIELDS:
            continue
        if canon not in DPO_FIELD_ORDER:
            return False
        if canon in seen:
            return False
        seen.append(canon)
    order_idx = {n: i for i, n in enumerate(DPO_FIELD_ORDER)}
    idxs = [order_idx[n] for n in seen]
    return idxs == sorted(idxs)


def parse_structured_fields(text: str | None) -> dict[str, str]:
    """Parse Field: value lines. Ignore a leading Fields: header."""
    if not text or not isinstance(text, str):
        return {}
    fields: dict[str, str] = {}
    current: str | None = None
    for raw in text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        line = raw.strip()
        if not line:
            continue
        if re.fullmatch(r"Fields\s*:", line, flags=re.IGNORECASE):
            continue
        m = FIELD_HEADER_RE.match(line)
        if m:
            current = FIELD_ALIASES[m.group(1).lower()]
            fields[current] = m.group(2).strip()
            continue
        if current is not None:
            prev = fields.get(current, "")
            fields[current] = f"{prev} {line}".strip() if prev else line
    return {k: v for k, v in fields.items() if v}


def _split_semicolon_chunks(text: str) -> list[str]:
    parts = re.split(r"[;；]\s*", text.strip())
    return [p.strip(" ,，") for p in parts if p.strip(" ,，")]


DIFFERENTIATION_KEYWORDS = (
    "well differentiated",
    "moderately differentiated",
    "poorly differentiated",
    "undifferentiated",
    "squamous differentiation",
)

GROWTH_PATTERN_KEYWORDS = (
    "acinar",
    "lepidic",
    "papillary",
    "micropapillary",
    "solid",
    "cribriform",
    "complex glandular",
    "mucinous",
    "neuroendocrine",
    "clear cell",
    "spindle cell",
    "sarcomatoid",
    "basaloid",
)

INVASION_KEYWORDS = (
    "pleural",
    "vascular",
    "lymphovascular",
    "perineural",
    "stas",
    "invasion",
    "air spaces",
    "emboli",
    "angioinvasion",
)

MARGIN_KEYWORDS = (
    "margin",
    "staple line",
    "resection line",
    "bronchial stump",
    "staple line",
    "surgical margin",
)

LN_KEYWORDS = (
    "lymph node",
    "lymph nodes",
    "station",
    "ln mets",
    "ln metastasis",
    "nodal",
)


def heuristic_structure(text: str | None) -> dict[str, str]:
    """Best-effort map free-form Pred/GT into the structured fields (path A)."""
    if not text or not isinstance(text, str):
        return {}
    cleaned = re.sub(r"\s+", " ", text.replace("\n", " ")).strip()
    if not cleaned or cleaned.lower() in {"none", "nan"}:
        return {}

    parsed = parse_structured_fields(text)
    if parsed:
        return parsed

    chunks = _split_semicolon_chunks(cleaned)

    def add_field(fields: dict, name: str, value: str) -> None:
        prev = fields.get(name, "")
        fields[name] = f"{prev}; {value}".strip("; ").strip() if prev else value

    fields: dict[str, str] = {}
    leftover: list[str] = []

    for chunk in chunks:
        low = chunk.lower()
        if IHC_MARKER_HINT.search(chunk) or low.startswith("ihc") or "immunohistochem" in low:
            add_field(fields, "Immunohistochemistry", chunk)
            continue
        if SIZE_HINT.search(chunk):
            if re.fullmatch(
                r"\d+(?:\.\d+)?(?:\s*[×xX]\s*\d+(?:\.\d+)?){0,2}\s*(?:cm|mm)",
                chunk,
                flags=re.IGNORECASE,
            ):
                if "Tumor size" not in fields:
                    fields["Tumor size"] = chunk
                    continue
        if any(k in low for k in MARGIN_KEYWORDS):
            add_field(fields, "Margin", chunk)
            continue
        if any(k in low for k in INVASION_KEYWORDS):
            add_field(fields, "Invasion", chunk)
            continue
        if any(k in low for k in LN_KEYWORDS):
            continue  # lymph node info excluded per user request
        if any(k in low for k in ("necrosis", "fibrosis", "hemorrhage", "edema", "inflammation", "metaplasia", "hyperplasia", "emphysema")):
            add_field(fields, "Margin", chunk)
            continue
        leftover.append(chunk)

    if leftover:
        first = leftover[0]
        size_m = SIZE_HINT.search(first)
        if size_m and "Tumor size" not in fields:
            fields["Tumor size"] = size_m.group(0)
            first = (first[: size_m.start()] + first[size_m.end() :]).strip(" ,;")
        cancer_keys = (
            "adenocarcinoma",
            "carcinoma",
            "squamous",
            "small cell",
            "neuroendocrine",
            "hamartoma",
            "metastatic",
            "negative for",
            "biopsy",
            "thymoma",
        )
        low_first = first.lower()
        split_at = None
        for key in cancer_keys:
            idx = low_first.find(key)
            if idx > 0:
                split_at = idx
                break
        if split_at is not None and "Location" not in fields:
            loc = first[:split_at].strip(" ,;")
            diag = first[split_at:].strip(" ,;")
            if loc:
                fields["Location"] = loc
            if diag:
                fields["Cancer type"] = diag
        else:
            if "Location" not in fields and not STAGE_HINT.search(first):
                fields["Location"] = first
            elif "Cancer type" not in fields:
                fields["Cancer type"] = first

        for r in leftover[1:]:
            low_r = r.lower()
            if SIZE_HINT.search(r) and "Tumor size" not in fields:
                fields["Tumor size"] = SIZE_HINT.search(r).group(0)
                continue
            if any(k in low_r for k in MARGIN_KEYWORDS):
                add_field(fields, "Margin", r)
                continue
            if any(k in low_r for k in INVASION_KEYWORDS):
                add_field(fields, "Invasion", r)
                continue
            if any(k in low_r for k in LN_KEYWORDS):
                continue
            if any(k in low_r for k in DIFFERENTIATION_KEYWORDS):
                add_field(fields, "Differentiation", r)
                continue
            if any(k in low_r for k in GROWTH_PATTERN_KEYWORDS):
                add_field(fields, "Growth patterns", r)
                continue
            add_field(fields, "Cancer type", r)

    if not fields:
        fields["Cancer type"] = cleaned
    return {k: v for k, v in fields.items() if v}


def normalize_image_entry(img: Any) -> str | None:
    if isinstance(img, str):
        return img
    if isinstance(img, dict):
        path = img.get("path") or img.get("bytes")
        return path if isinstance(path, str) and path else None
    return None


def remap_image_path(path: str, workspace_root: Path) -> str:
    """Try to remap Linux absolute dataset paths onto local workspace trees."""
    p = Path(path)
    if p.exists():
        return str(p.resolve())

    normalized = path.replace("\\", "/")
    for marker in ("/dataset/", "/dataset_dual_seg/"):
        if marker in normalized:
            rel = normalized.split(marker, 1)[1]
            for root_name in ("dataset", "dataset_dual_seg"):
                candidate = workspace_root / root_name / rel
                if candidate.exists():
                    return str(candidate.resolve())
    return path


def extract_images(entry: dict, workspace_root: Path, max_slices: int | None) -> list[str]:
    raw = entry.get("images") or []
    paths: list[str] = []
    for img in raw:
        p = normalize_image_entry(img)
        if not p:
            continue
        paths.append(remap_image_path(p, workspace_root))
    if max_slices is not None and max_slices > 0:
        paths = select_top_slices_by_area(paths, max_slices)
    return paths


def extract_case_id(entry: dict, fallback: str = "") -> str:
    images = entry.get("images") or []
    if images:
        img_path = normalize_image_entry(images[0]) or ""
        m = re.search(r"Case_(\d+)", img_path)
        if m:
            return f"Case_{m.group(1)}"
        m2 = re.search(r"(?i)Lung(\d+)", img_path)
        if m2:
            return f"Lung{m2.group(1)}"
        m3 = re.search(r"(?i)Henan_SCLC_Case_(\d+)", img_path)
        if m3:
            return f"Henan_SCLC_Case_{m3.group(1)}"
    return fallback or "Unknown"


def make_query(n_images: int) -> str:
    return "<image>" * n_images + f"\n{QUERY_SUFFIX}"


def build_preference_pair(gt_raw: str, pred_raw: str) -> tuple[str, str, str] | None:
    """Return (chosen, rejected, path_tag) or None if no usable pair."""
    gt_parsed = parse_structured_fields(gt_raw)
    pred_parsed = parse_structured_fields(pred_raw)

    if gt_parsed and pred_parsed:
        path_tag = "C"
        chosen = assemble_structured(gt_parsed)
        rejected = assemble_structured(pred_parsed)
    elif gt_parsed and not pred_parsed:
        path_tag = "A"
        chosen = assemble_structured(gt_parsed)
        rejected = assemble_structured(heuristic_structure(pred_raw))
    elif pred_parsed and not gt_parsed:
        path_tag = "A"
        chosen = assemble_structured(heuristic_structure(gt_raw))
        rejected = assemble_structured(pred_parsed)
    else:
        path_tag = "A"
        chosen = assemble_structured(heuristic_structure(gt_raw))
        rejected = assemble_structured(heuristic_structure(pred_raw))

    if not validate_structured(chosen) or not validate_structured(rejected):
        return None
    if chosen.strip() == rejected.strip():
        return None
    return chosen, rejected, path_tag


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_from_jsonl(path: Path) -> list[dict]:
    items = []
    for i, entry in enumerate(read_jsonl(path)):
        gt = entry.get("labels") or entry.get("Ground Truth") or ""
        pred = entry.get("response") or entry.get("Generation Result") or ""
        items.append(
            {
                "gt": str(gt),
                "pred": str(pred),
                "images": entry.get("images") or [],
                "case_id": extract_case_id(entry, fallback=f"row_{i}"),
            }
        )
    return items


def load_from_xlsx(path: Path, images_jsonl: Path | None, sheet_name: str = "Case Detail") -> list[dict]:
    import pandas as pd

    try:
        df = pd.read_excel(path, sheet_name=sheet_name)
    except ValueError:
        df = pd.read_excel(path)
        print(f"[WARN] sheet '{sheet_name}' not found; using first sheet")

    gt_col = next((c for c in ("Ground Truth", "labels", "GT") if c in df.columns), None)
    pred_col = next(
        (
            c
            for c in (
                "Generation Result",
                "Structured Generation Result",
                "response",
                "Pred",
                "Prediction",
            )
            if c in df.columns
        ),
        None,
    )
    if gt_col is None or pred_col is None:
        raise KeyError(
            f"xlsx missing GT/Pred columns. Have: {list(df.columns)}. "
            "Need Ground Truth + Generation Result."
        )
    id_col = next((c for c in ("ID", "case_id", "Case", "patient_id") if c in df.columns), None)
    print(f"[INFO] xlsx sheet columns: GT={gt_col}, Pred={pred_col}, ID={id_col}")

    image_by_id: dict[str, list] = {}
    image_by_order: list[list] = []
    if images_jsonl is not None:
        for entry in read_jsonl(images_jsonl):
            cid = extract_case_id(entry)
            imgs = entry.get("images") or []
            image_by_id[cid] = imgs
            image_by_order.append(imgs)

    items = []
    n_img_hit = 0
    for i, row in df.iterrows():
        if id_col is not None and pd.notna(row[id_col]):
            case_id = str(row[id_col]).strip()
        else:
            case_id = f"row_{i}"
        images = image_by_id.get(case_id)
        if images is None and int(i) < len(image_by_order):
            images = image_by_order[int(i)]
        if images:
            n_img_hit += 1
        items.append(
            {
                "gt": str(row[gt_col]) if pd.notna(row[gt_col]) else "",
                "pred": str(row[pred_col]) if pd.notna(row[pred_col]) else "",
                "images": images or [],
                "case_id": case_id,
            }
        )
    print(f"[INFO] xlsx rows={len(items)}; image-matched={n_img_hit}")
    return items


def build_dpo_dataset(
    items: list[dict],
    workspace_root: Path,
    max_slices: int | None,
    seed: int,
    val_ratio: float,
    max_samples: int = 0,
) -> tuple[list[dict], list[dict], dict]:
    stats = {
        "input": len(items),
        "max_samples": max_samples if max_samples > 0 else None,
        "kept": 0,
        "path_C": 0,
        "path_A": 0,
        "skipped_empty": 0,
        "skipped_same": 0,
        "skipped_invalid_format": 0,
        "skipped_no_images": 0,
        "format_validation_failed": 0,
    }
    samples: list[dict] = []
    work_items = list(items)
    if max_samples > 0:
        rng_items = random.Random(seed)
        rng_items.shuffle(work_items)

    for item in work_items:
        if max_samples > 0 and len(samples) >= max_samples:
            break
        gt_raw = (item.get("gt") or "").strip()
        pred_raw = (item.get("pred") or "").strip()
        if not gt_raw or not pred_raw:
            stats["skipped_empty"] += 1
            continue

        pair = build_preference_pair(gt_raw, pred_raw)
        if pair is None:
            gt_f = parse_structured_fields(gt_raw) or heuristic_structure(gt_raw)
            pred_f = parse_structured_fields(pred_raw) or heuristic_structure(pred_raw)
            c = assemble_structured(gt_f)
            r = assemble_structured(pred_f)
            if c.strip() == r.strip():
                stats["skipped_same"] += 1
            else:
                stats["skipped_invalid_format"] += 1
                stats["format_validation_failed"] += 1
            continue

        chosen, rejected, path_tag = pair
        images = extract_images(
            {"images": item.get("images") or []},
            workspace_root,
            max_slices,
        )
        if not images:
            stats["skipped_no_images"] += 1
            continue

        samples.append(
            {
                "messages": [
                    {"role": "user", "content": make_query(len(images))},
                    {"role": "assistant", "content": chosen},
                ],
                "rejected_response": rejected,
                "images": images,
            }
        )
        stats["kept"] += 1
        stats[f"path_{path_tag}"] = stats.get(f"path_{path_tag}", 0) + 1

    rng = random.Random(seed)
    rng.shuffle(samples)
    if val_ratio >= 1.0 and samples:
        # All-to-val mode (hospital stage-1 val xlsx rebuild).
        train_samples = []
        val_samples = samples
    elif val_ratio > 0 and samples:
        n_train = int(len(samples) * (1 - val_ratio))
        n_train = min(max(n_train, 1), len(samples))
        train_samples = samples[:n_train]
        val_samples = samples[n_train:]
    else:
        train_samples = samples
        val_samples = []
    stats["train"] = len(train_samples)
    stats["val"] = len(val_samples)
    return train_samples, val_samples, stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build DPO preference dataset "
            "(Fields: Cancer type / Differentiation / Growth patterns / Invasion / Margin / Immunohistochemistry; "
            "omit Location & Tumor size)"
        )
    )
    parser.add_argument(
        "--input_xlsx",
        type=str,
        default="",
        help="s2 Excel (Case Detail: Ground Truth / Generation Result)",
    )
    parser.add_argument(
        "--xlsx_sheet",
        type=str,
        default="Case Detail",
        help="Excel sheet name for preference pairs",
    )
    parser.add_argument(
        "--images_jsonl",
        type=str,
        default="",
        help="Eval jsonl used only to join slice images by case ID",
    )
    parser.add_argument(
        "--input_jsonl",
        type=str,
        default="",
        help="Deprecated: eval jsonl as preference source. Prefer --input_xlsx",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="dataset/dataset_outputs/dpo",
        help="Directory for train/val jsonl + build_stats.json",
    )
    parser.add_argument("--workspace_root", type=str, default=".")
    parser.add_argument("--max_slices", type=int, default=3)
    parser.add_argument(
        "--val_ratio",
        type=float,
        default=0.2,
        help="Validation fraction (default 0.2 = 4:1 train:val, same as dataset_builder)",
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=0,
        help="Cap valid DPO pairs (0 = no limit). val_ratio applied after cap.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train_name", type=str, default="llava16_dpo_train.jsonl")
    parser.add_argument("--val_name", type=str, default="llava16_dpo_val.jsonl")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    workspace_root = Path(args.workspace_root).resolve()
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = workspace_root / output_dir

    if args.input_xlsx:
        images_jsonl = Path(args.images_jsonl) if args.images_jsonl else None
        if images_jsonl is None:
            print("[WARN] --images_jsonl not set; samples without images will be skipped")
        items = load_from_xlsx(Path(args.input_xlsx), images_jsonl, sheet_name=args.xlsx_sheet)
        source = str(Path(args.input_xlsx).resolve())
    elif args.input_jsonl:
        print("[WARN] --input_jsonl is deprecated; prefer --input_xlsx")
        items = load_from_jsonl(Path(args.input_jsonl))
        source = str(Path(args.input_jsonl).resolve())
    else:
        raise SystemExit("Provide --input_xlsx (preferred) or --input_jsonl")

    train_samples, val_samples, stats = build_dpo_dataset(
        items,
        workspace_root=workspace_root,
        max_slices=args.max_slices if args.max_slices > 0 else None,
        seed=args.seed,
        val_ratio=args.val_ratio,
        max_samples=args.max_samples,
    )
    stats["source"] = source

    train_path = output_dir / args.train_name
    val_path = output_dir / args.val_name
    write_jsonl(train_path, train_samples)
    write_jsonl(val_path, val_samples)
    stats_path = output_dir / "build_stats.json"
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[INFO] source={source}")
    print(f"[INFO] kept={stats['kept']} path_C={stats['path_C']} path_A={stats['path_A']}")
    print(
        f"[INFO] skipped empty={stats['skipped_empty']} same={stats['skipped_same']} "
        f"invalid={stats['skipped_invalid_format']} no_images={stats['skipped_no_images']}"
    )
    print(f"[INFO] train={stats['train']} -> {train_path}")
    print(f"[INFO] val={stats['val']} -> {val_path}")
    print(f"[INFO] stats -> {stats_path}")


if __name__ == "__main__":
    main()
