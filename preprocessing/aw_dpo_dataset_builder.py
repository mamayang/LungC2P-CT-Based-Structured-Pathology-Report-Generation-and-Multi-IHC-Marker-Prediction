"""AW-DPO dataset builder: extend the standard DPO pairs with AW-DPO metadata.

Reuses dpo_dataset_builder.build_preference_pair / parse_structured_fields /
heuristic_structure / extract_images / load_from_xlsx / load_from_jsonl so
the pair semantics stay identical (GT=chosen, fixed SFT output=rejected,
Fields: schema without Location/Tumor size).

Added per sample (spec section 2):
  chosen_fields / rejected_fields ............ parsed structured fields
  discrepancy_fields ......................... sorted list of F_n
  pair_index ................................. row position in the fixed set P

Dropped: identical chosen/rejected pairs (empty F_n), with a counter kept for
the epoch log (spec section 11). Field token masks are built at train time
inside aw_dpo_train.py because they depend on the training tokenizer.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

try:
    from . import dpo_dataset_builder as std
except ImportError:  # allows `python preprocessing/aw_dpo_dataset_builder.py`
    from preprocessing import dpo_dataset_builder as std
from aw_dpo.config import AWDPOConfig, DEFAULT_FIELD_ORDER
from aw_dpo.fields import discrepancy_fields


def build_aw_samples(
    items: list[dict],
    workspace_root: Path,
    max_slices: int | None,
    seed: int,
    val_ratio: float,
    max_samples: int,
    field_order: list[str],
) -> tuple[list[dict], list[dict], dict]:
    stats = {
        "input": len(items),
        "max_samples": max_samples if max_samples > 0 else None,
        "kept": 0,
        "dropped_identical": 0,
        "skipped_empty": 0,
        "skipped_invalid_format": 0,
        "skipped_no_images": 0,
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

        pair = std.build_preference_pair(gt_raw, pred_raw)
        if pair is None:
            # Mirror std build_dpo_dataset classification: distinguish the
            # identical-pair drop (spec: delete empty F_n) from invalid format.
            gt_f = std.parse_structured_fields(gt_raw) or std.heuristic_structure(gt_raw)
            pred_f = std.parse_structured_fields(pred_raw) or std.heuristic_structure(pred_raw)
            c = std.assemble_structured(gt_f)
            r = std.assemble_structured(pred_f)
            if c.strip() == r.strip():
                stats["dropped_identical"] += 1
            else:
                stats["skipped_invalid_format"] += 1
            continue

        chosen, rejected, path_tag = pair
        images = std.extract_images({"images": item.get("images") or []}, workspace_root, max_slices)
        if not images:
            stats["skipped_no_images"] += 1
            continue

        chosen_fields = std.parse_structured_fields(chosen)
        rejected_fields = std.parse_structured_fields(rejected)
        disc = discrepancy_fields(chosen_fields, rejected_fields, field_order)
        if not disc:
            # Safety net: build_preference_pair already rejects identical text,
            # but normalization could still collapse a pair to empty F_n.
            stats["dropped_identical"] += 1
            continue

        samples.append(
            {
                "messages": [
                    {"role": "user", "content": std.make_query(len(images))},
                    {"role": "assistant", "content": chosen},
                ],
                "rejected_response": rejected,
                "images": images,
                "case_id": item.get("case_id", "Unknown"),
                "chosen_fields": chosen_fields,
                "rejected_fields": rejected_fields,
                "discrepancy_fields": sorted(disc),
                "build_path": path_tag,
            }
        )
        stats["kept"] += 1

    rng = random.Random(seed)
    rng.shuffle(samples)
    for idx, s in enumerate(samples):
        s["pair_index"] = idx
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
    disc_hist: dict[str, int] = {}
    for s in samples:
        for f in s["discrepancy_fields"]:
            disc_hist[f] = disc_hist.get(f, 0) + 1
    stats["discrepancy_histogram"] = disc_hist
    return train_samples, val_samples, stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build AW-DPO preference dataset (extends standard DPO pairs)")
    parser.add_argument("--input_xlsx", type=str, default="")
    parser.add_argument("--xlsx_sheet", type=str, default="Case Detail")
    parser.add_argument("--images_jsonl", type=str, default="")
    parser.add_argument("--input_jsonl", type=str, default="")
    parser.add_argument("--output_dir", type=str, default="dataset/dataset_outputs/aw_dpo")
    parser.add_argument("--workspace_root", type=str, default=".")
    parser.add_argument("--max_slices", type=int, default=3)
    parser.add_argument("--val_ratio", type=float, default=0.2)
    parser.add_argument("--max_samples", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train_name", type=str, default="aw_dpo_train.jsonl")
    parser.add_argument("--val_name", type=str, default="aw_dpo_val.jsonl")
    parser.add_argument(
        "--field_order",
        type=str,
        default=",".join(DEFAULT_FIELD_ORDER),
        help="Comma-separated field list (config-provided, not hard-coded in trainer)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    workspace_root = Path(args.workspace_root).resolve()
    field_order = [f.strip() for f in str(args.field_order).split(",") if f.strip()]
    AWDPOConfig(field_order=field_order)  # validate only; priors default
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = workspace_root / output_dir

    if args.input_xlsx:
        images_jsonl = Path(args.images_jsonl) if args.images_jsonl else None
        items = std.load_from_xlsx(Path(args.input_xlsx), images_jsonl, sheet_name=args.xlsx_sheet)
        source = str(Path(args.input_xlsx).resolve())
    elif args.input_jsonl:
        items = std.load_from_jsonl(Path(args.input_jsonl))
        source = str(Path(args.input_jsonl).resolve())
    else:
        raise SystemExit("Provide --input_xlsx (preferred) or --input_jsonl")

    train_samples, val_samples, stats = build_aw_samples(
        items,
        workspace_root=workspace_root,
        max_slices=args.max_slices if args.max_slices > 0 else None,
        seed=args.seed,
        val_ratio=args.val_ratio,
        max_samples=args.max_samples,
        field_order=field_order,
    )
    stats["source"] = source
    stats["field_order"] = field_order

    train_path = output_dir / args.train_name
    val_path = output_dir / args.val_name
    std.write_jsonl(train_path, train_samples)
    std.write_jsonl(val_path, val_samples)
    stats_path = output_dir / "build_stats.json"
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[INFO] kept={stats['kept']} dropped_identical={stats['dropped_identical']}")
    print(f"[INFO] train={stats['train']} -> {train_path}")
    print(f"[INFO] val={stats['val']} -> {val_path}")


if __name__ == "__main__":
    main()
