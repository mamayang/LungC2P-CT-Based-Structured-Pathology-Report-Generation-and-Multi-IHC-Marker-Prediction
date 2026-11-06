from __future__ import annotations

import argparse
import os
import sys


def _configure_stdio() -> None:
    """Make console prints readable on Windows (avoid ????????)."""
    os.environ["USE_LIBUV"] = "0"
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


try:
    __import__("sitecustomize")
except Exception:
    pass

# Prefer absolute imports when launched as `python -m cli` / `python cli.py`
# (no package parent). Fall back to relative imports for package installs.
if __package__ in (None, ""):
    from core import BACKBONE_PROFILES
    from main import run_train
else:
    from .core import BACKBONE_PROFILES
    from .main import run_train


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="LungPathGPT standalone train/eval pipeline")
    parser.add_argument(
        "--mode",
        default="train",
        choices=["train", "eval"],
        help="train: SFT pipeline; eval: rebuild(optional)+swift infer on QAtest",
    )
    parser.add_argument(
        "--dataset_root",
        required=True,
        help="Path to Original directory, e.g. dataset_dual_seg/Original or dataset/Original",
    )
    parser.add_argument("--workspace_root", default=None)
    parser.add_argument("--excel_name", default="ID_Pathological_results.xlsx")
    parser.add_argument("--min_size", type=int, default=224)
    parser.add_argument("--max_slices", type=int, default=12, help="Max slices per train case")
    parser.add_argument("--max_slices_test", type=int, default=6, help="Max slices per val case")
    parser.add_argument(
        "--test_hospitals",
        default="",
        help="Test hospital names (comma/space separated); empty = mixed 4:1 split",
    )
    parser.add_argument(
        "--train_hospitals",
        default="",
        help="Train hospital names (comma/space separated); with --test_hospitals, "
        "train hospitals are split 4:1 into train/val and test hospitals go to "
        "a separate OOD test file",
    )
    parser.add_argument("--exclude_excel", default="", help="Optional Excel listing empty cases")
    parser.add_argument("--exclude_col", default="Empty_case")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")

    parser.add_argument(
        "--backbone",
        default="llava15",
        choices=sorted(BACKBONE_PROFILES.keys()),
        help="Model backbone profile (sets default model_path/model_type/output_dir)",
    )
    parser.add_argument("--model_path", default="", help="Override profile model_path")
    parser.add_argument("--output_dir", default="", help="Override profile output_dir")
    parser.add_argument("--model_type", default="", help="Override profile model_type")
    parser.add_argument(
        "--adapters_path",
        default="",
        help="LoRA checkpoint path (required for --mode eval)",
    )
    parser.add_argument(
        "--result_path",
        default="",
        help="Eval predictions jsonl path (mode=eval)",
    )
    parser.add_argument("--torch_dtype", default="bfloat16")
    parser.add_argument("--learning_rate", type=float, default=5e-4)
    parser.add_argument("--lora_rank", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--num_train_epochs", type=int, default=8)
    parser.add_argument("--per_device_train_batch_size", type=int, default=1)
    parser.add_argument("--per_device_eval_batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=2)
    parser.add_argument("--eval_steps", type=int, default=20)
    parser.add_argument("--save_steps", type=int, default=20)
    parser.add_argument(
        "--early_stop_interval",
        type=int,
        default=None,
        help="ms-swift official early_stop_interval: stop after N consecutive saves "
        "without best_metric improvement (default metric is loss). Keep eval_steps "
        "and save_steps equal. Leave unset to disable.",
    )
    parser.add_argument("--max_length", type=int, default=None)
    parser.add_argument(
        "--truncation_strategy",
        default="right",
        choices=["delete", "left", "right", "split"],
        help="How to handle overlong samples. Prefer 'right' for multi-image VL training; "
        "'delete' can crash eval when all val samples exceed max_length.",
    )
    parser.add_argument(
        "--dataloader_num_workers",
        type=int,
        default=None,
        help="DataLoader workers. Default 0 on Windows (avoids CUDA OOM when spawning workers).",
    )
    parser.add_argument(
        "--dataset_num_proc",
        type=int,
        default=None,
        help="Dataset preprocess workers. Default 1 on Windows.",
    )
    parser.add_argument(
        "--deepspeed",
        default="",
        help="DeepSpeed stage (e.g. zero2, zero3). Leave empty to disable (recommended on Windows single GPU).",
    )
    parser.add_argument("--cuda_devices", default="0", help="e.g. 0 or 0,1")
    parser.add_argument("--nproc_per_node", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=0.1, help="Eval decoding temperature")
    parser.add_argument("--max_new_tokens", type=int, default=2048, help="Eval max new tokens")
    parser.add_argument(
        "--skip_train",
        action="store_true",
        help="Only preprocess and build QAdata/QAtest; do not run swift sft",
    )
    parser.add_argument(
        "--skip_preprocess",
        action="store_true",
        help="Skip NRRD slice extraction and resize; reuse existing Auto_preprocessed slices",
    )
    parser.add_argument(
        "--rebuild_dataset",
        action="store_true",
        help="For mode=eval: rebuild Auto_preprocessed + target split from --dataset_root before infer",
    )
    parser.add_argument(
        "--eval_on_train",
        action="store_true",
        help="For mode=eval: run inference on QAdata.json instead of QAtest.json",
    )
    parser.add_argument(
        "--eval_on_hospital",
        action="store_true",
        help="For mode=eval: run inference on QAtest_hospital_slice_N.json "
             "(hold-out hospital external test) instead of QAtest.json",
    )
    return parser


def main() -> None:
    _configure_stdio()
    args = build_parser().parse_args()
    response = run_train(
        mode=args.mode,
        dataset_root=args.dataset_root,
        workspace_root=args.workspace_root,
        excel_name=args.excel_name,
        min_size=args.min_size,
        max_slices=args.max_slices,
        max_slices_test=args.max_slices_test,
        test_hospitals=args.test_hospitals,
        train_hospitals=args.train_hospitals,
        exclude_excel=args.exclude_excel,
        exclude_col=args.exclude_col,
        seed=args.seed,
        overwrite=args.overwrite,
        backbone=args.backbone,
        model_path=args.model_path,
        output_dir=args.output_dir,
        model_type=args.model_type,
        adapters_path=args.adapters_path,
        result_path=args.result_path,
        torch_dtype=args.torch_dtype,
        learning_rate=args.learning_rate,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        num_train_epochs=args.num_train_epochs,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        eval_steps=args.eval_steps,
        save_steps=args.save_steps,
        early_stop_interval=args.early_stop_interval,
        max_length=args.max_length,
        truncation_strategy=args.truncation_strategy,
        dataloader_num_workers=args.dataloader_num_workers,
        dataset_num_proc=args.dataset_num_proc,
        deepspeed=args.deepspeed,
        cuda_devices=args.cuda_devices,
        nproc_per_node=args.nproc_per_node,
        temperature=args.temperature,
        max_new_tokens=args.max_new_tokens,
        skip_train=args.skip_train,
        skip_preprocess=args.skip_preprocess,
        rebuild_dataset=args.rebuild_dataset,
        eval_on_train=args.eval_on_train,
        eval_on_hospital=args.eval_on_hospital,
    )
    print(response.status)
    print(response.message)
    print(response.payload)


if __name__ == "__main__":
    main()
