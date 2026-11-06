#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""DPO training wrapper around ms-swift `swift rlhf --rlhf_type dpo`.

Continues from an existing SFT LoRA via --adapters / --ref_adapters.
Mirrors train.py env / LoRA-flag detection patterns.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional


DEFAULT_SYSTEM = "你是一个肺癌影像学专家，可以根据肺癌病灶切片预测患者的病理检验报告"


@dataclass
class DPOTrainConfig:
    model_path: Path
    train_dataset: Path
    val_dataset: Path
    output_dir: Path
    adapters_path: Path
    ref_adapters_path: Optional[Path] = None
    model_type: str = "llava1_6_mistral_hf"
    train_type: str = "lora"
    torch_dtype: str = "bfloat16"
    num_train_epochs: int = 2
    per_device_train_batch_size: int = 1
    per_device_eval_batch_size: int = 1
    learning_rate: float = 5e-5
    lora_rank: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    target_modules: str = "all-linear"
    gradient_accumulation_steps: int = 8
    eval_steps: int = 10
    save_steps: int = 10
    early_stop_interval: Optional[int] = None
    save_total_limit: int = 2
    logging_steps: int = 5
    max_length: int = 10240
    truncation_strategy: str = "right"
    system: str = DEFAULT_SYSTEM
    warmup_ratio: float = 0.05
    dataloader_num_workers: int = 0 if sys.platform == "win32" else 4
    dataset_num_proc: int = 1 if sys.platform == "win32" else 4
    deepspeed: str = ""
    freeze_vit: bool = True
    freeze_aligner: bool = True
    gradient_checkpointing: bool = True
    cuda_devices: str = "0"
    nproc_per_node: int = 1
    beta: float = 0.1
    rpo_alpha: float = 0.1
    loss_type: str = "sigmoid"
    extra_args: List[str] = field(default_factory=list)


class DPOTrainPipeline:
    _train_type_flag: Optional[str] = None

    def __init__(self, workspace_root: str | Path):
        self.workspace_root = Path(workspace_root).resolve()
        self.runtime_dir = self.workspace_root / "lungpathgpt_intermediate" / "dpo"
        self.runtime_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _resolve_swift_cmd() -> str:
        for name in ("swift", "swift.exe"):
            candidate = shutil.which(name)
            if candidate:
                return candidate
        scripts_dir = Path(sys.executable).resolve().parent / "Scripts"
        for candidate in (scripts_dir / "swift.exe", scripts_dir / "swift"):
            if candidate.exists():
                return str(candidate)
        raise FileNotFoundError(
            "Cannot find swift executable. Activate the conda/venv with ms-swift installed."
        )

    @classmethod
    def _resolve_train_type_flag(cls) -> str:
        if cls._train_type_flag is not None:
            return cls._train_type_flag

        flag = "--tuner_type"
        try:
            import importlib.util

            if importlib.util.find_spec("swift.pipelines.train.sft") is not None:
                flag = "--tuner_type"
            elif importlib.util.find_spec("swift.llm.train.sft") is not None:
                flag = "--train_type"
            else:
                proc = subprocess.run(
                    [cls._resolve_swift_cmd(), "rlhf", "--help"],
                    capture_output=True,
                    text=True,
                    timeout=60,
                )
                help_text = f"{proc.stdout}\n{proc.stderr}"
                has_tuner = bool(re.search(r"(?m)^\s*--tuner_type\b", help_text))
                has_train = bool(re.search(r"(?m)^\s*--train_type\b", help_text))
                if has_tuner:
                    flag = "--tuner_type"
                elif has_train:
                    flag = "--train_type"
        except Exception:
            flag = "--tuner_type"

        cls._train_type_flag = flag
        print(f"[INFO] ms-swift LoRA flag: {flag}")
        return cls._train_type_flag

    @staticmethod
    def _assert_exists(path: Path, label: str) -> None:
        if not path.exists():
            raise FileNotFoundError(f"{label} does not exist: {path}")

    @staticmethod
    def _assert_nonempty_jsonl(path: Path, label: str) -> int:
        n = 0
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    n += 1
        if n == 0:
            raise ValueError(f"{label} is empty: {path}")
        return n

    def build_command(self, config: DPOTrainConfig) -> List[str]:
        ref_adapters = config.ref_adapters_path or config.adapters_path
        cmd = [
            self._resolve_swift_cmd(),
            "rlhf",
            "--rlhf_type",
            "dpo",
            "--model",
            str(Path(config.model_path).resolve()),
            self._resolve_train_type_flag(),
            config.train_type,
            "--adapters",
            str(Path(config.adapters_path).resolve()),
            "--ref_adapters",
            str(Path(ref_adapters).resolve()),
            "--dataset",
            str(Path(config.train_dataset).resolve()),
            "--val_dataset",
            str(Path(config.val_dataset).resolve()),
            "--output_dir",
            str(Path(config.output_dir).resolve()),
            "--torch_dtype",
            config.torch_dtype,
            "--num_train_epochs",
            str(config.num_train_epochs),
            "--per_device_train_batch_size",
            str(config.per_device_train_batch_size),
            "--per_device_eval_batch_size",
            str(config.per_device_eval_batch_size),
            "--learning_rate",
            str(config.learning_rate),
            "--lora_rank",
            str(config.lora_rank),
            "--lora_alpha",
            str(config.lora_alpha),
            "--lora_dropout",
            str(config.lora_dropout),
            "--beta",
            str(config.beta),
            "--rpo_alpha",
            str(config.rpo_alpha),
            "--loss_type",
            config.loss_type,
        ]
        target_modules = [m.strip() for m in config.target_modules.split(",") if m.strip()]
        if target_modules:
            cmd.append("--target_modules")
            cmd.extend(target_modules)
        cmd.extend(
            [
                "--gradient_accumulation_steps",
                str(config.gradient_accumulation_steps),
                "--eval_steps",
                str(config.eval_steps),
                "--save_steps",
                str(config.save_steps),
                "--save_total_limit",
                str(config.save_total_limit),
                "--logging_steps",
                str(config.logging_steps),
                "--max_length",
                str(config.max_length),
                "--truncation_strategy",
                config.truncation_strategy,
                "--system",
                config.system,
                "--warmup_ratio",
                str(config.warmup_ratio),
                "--dataloader_num_workers",
                str(config.dataloader_num_workers),
                "--dataset_num_proc",
                str(config.dataset_num_proc),
                "--model_author",
                "swift",
                "--model_name",
                "swift-robot",
                "--model_type",
                config.model_type,
                "--freeze_vit",
                str(config.freeze_vit).lower(),
                "--freeze_aligner",
                str(config.freeze_aligner).lower(),
                "--gradient_checkpointing",
                str(config.gradient_checkpointing).lower(),
            ]
        )
        if config.deepspeed and str(config.deepspeed).strip():
            cmd.extend(["--deepspeed", str(config.deepspeed).strip()])
        if config.early_stop_interval is not None and int(config.early_stop_interval) > 0:
            cmd.extend(["--early_stop_interval", str(int(config.early_stop_interval))])
        if config.extra_args:
            cmd.extend(config.extra_args)
        return cmd

    def build_env(self, config: DPOTrainConfig) -> Dict[str, str]:
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = config.cuda_devices
        env["USE_LIBUV"] = "0"
        env.setdefault("PYTHONUNBUFFERED", "1")
        env.setdefault("OMP_NUM_THREADS", "1")
        env.setdefault("TORCH_CUDNN_V8_API_DISABLED", "1")
        env.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        root = str(self.workspace_root)
        old_pp = env.get("PYTHONPATH", "")
        parts = [p for p in old_pp.split(os.pathsep) if p]
        if root not in parts:
            env["PYTHONPATH"] = root + (os.pathsep + old_pp if old_pp else "")
        if config.nproc_per_node > 1:
            env["NPROC_PER_NODE"] = str(config.nproc_per_node)
        else:
            env.pop("NPROC_PER_NODE", None)
        return env

    def run(self, config: DPOTrainConfig) -> Dict[str, object]:
        model_path = Path(config.model_path).resolve()
        train_dataset = Path(config.train_dataset).resolve()
        val_dataset = Path(config.val_dataset).resolve()
        output_dir = Path(config.output_dir).resolve()
        adapters_path = Path(config.adapters_path).resolve()
        ref_adapters = Path(config.ref_adapters_path or config.adapters_path).resolve()

        self._assert_exists(model_path, "model_path")
        self._assert_exists(train_dataset, "train_dataset")
        self._assert_exists(val_dataset, "val_dataset")
        self._assert_exists(adapters_path, "adapters_path")
        self._assert_exists(ref_adapters, "ref_adapters_path")
        train_n = self._assert_nonempty_jsonl(train_dataset, "train_dataset")
        val_n = self._assert_nonempty_jsonl(val_dataset, "val_dataset")
        output_dir.mkdir(parents=True, exist_ok=True)

        config = DPOTrainConfig(
            model_path=model_path,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            output_dir=output_dir,
            adapters_path=adapters_path,
            ref_adapters_path=ref_adapters,
            model_type=config.model_type,
            train_type=config.train_type,
            torch_dtype=config.torch_dtype,
            num_train_epochs=config.num_train_epochs,
            per_device_train_batch_size=config.per_device_train_batch_size,
            per_device_eval_batch_size=config.per_device_eval_batch_size,
            learning_rate=config.learning_rate,
            lora_rank=config.lora_rank,
            lora_alpha=config.lora_alpha,
            lora_dropout=config.lora_dropout,
            target_modules=config.target_modules,
            gradient_accumulation_steps=config.gradient_accumulation_steps,
            eval_steps=config.eval_steps,
            save_steps=config.save_steps,
            early_stop_interval=config.early_stop_interval,
            save_total_limit=config.save_total_limit,
            logging_steps=config.logging_steps,
            max_length=config.max_length,
            truncation_strategy=config.truncation_strategy,
            system=config.system,
            warmup_ratio=config.warmup_ratio,
            dataloader_num_workers=config.dataloader_num_workers,
            dataset_num_proc=config.dataset_num_proc,
            deepspeed=config.deepspeed,
            freeze_vit=config.freeze_vit,
            freeze_aligner=config.freeze_aligner,
            gradient_checkpointing=config.gradient_checkpointing,
            cuda_devices=config.cuda_devices,
            nproc_per_node=config.nproc_per_node,
            beta=config.beta,
            rpo_alpha=config.rpo_alpha,
            loss_type=config.loss_type,
            extra_args=list(config.extra_args),
        )

        cmd = self.build_command(config)
        env = self.build_env(config)
        manifest = {
            "command": cmd,
            "cwd": str(self.workspace_root),
            "env": {
                "CUDA_VISIBLE_DEVICES": env.get("CUDA_VISIBLE_DEVICES"),
                "NPROC_PER_NODE": env.get("NPROC_PER_NODE"),
                "USE_LIBUV": env.get("USE_LIBUV"),
            },
            "train_samples": train_n,
            "val_samples": val_n,
            "model_path": str(model_path),
            "adapters_path": str(adapters_path),
            "ref_adapters_path": str(ref_adapters),
            "train_dataset": str(train_dataset),
            "val_dataset": str(val_dataset),
            "output_dir": str(output_dir),
            "beta": config.beta,
            "rpo_alpha": config.rpo_alpha,
        }
        manifest_path = self.runtime_dir / "dpo_manifest.json"
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

        print(f"[INFO] DPO train samples={train_n}, val samples={val_n}", flush=True)
        print(f"[INFO] adapters={adapters_path}", flush=True)
        print(f"[INFO] ref_adapters={ref_adapters}", flush=True)
        print(f"[INFO] writing manifest: {manifest_path}", flush=True)
        print(f"[INFO] running: {' '.join(cmd)}", flush=True)

        proc = subprocess.run(
            cmd,
            cwd=str(self.workspace_root),
            env=env,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if proc.returncode != 0:
            raise RuntimeError(f"swift rlhf dpo failed with return code {proc.returncode}")

        checkpoints = sorted(
            output_dir.glob("**/checkpoint-*"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        return {
            "returncode": proc.returncode,
            "manifest_path": str(manifest_path),
            "command": cmd,
            "output_dir": str(output_dir),
            "latest_checkpoint": str(checkpoints[0]) if checkpoints else None,
            "checkpoints": [str(p) for p in checkpoints[:10]],
            "train_samples": train_n,
            "val_samples": val_n,
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run ms-swift DPO from an existing LoRA checkpoint")
    parser.add_argument("--workspace_root", type=str, default=".")
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--adapters_path", type=str, required=True, help="SFT LoRA checkpoint")
    parser.add_argument(
        "--ref_adapters_path",
        type=str,
        default="",
        help="Reference LoRA (default: same as adapters_path)",
    )
    parser.add_argument("--train_dataset", type=str, required=True)
    parser.add_argument("--val_dataset", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--model_type", type=str, default="llava1_6_mistral_hf")
    parser.add_argument("--torch_dtype", type=str, default="bfloat16")
    parser.add_argument("--num_train_epochs", type=int, default=3)
    parser.add_argument("--learning_rate", type=float, default=1e-5)
    parser.add_argument("--lora_rank", type=int, default=8)
    parser.add_argument("--lora_alpha", type=int, default=16)
    parser.add_argument("--per_device_train_batch_size", type=int, default=1)
    parser.add_argument("--per_device_eval_batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=8)
    parser.add_argument("--eval_steps", type=int, default=10)
    parser.add_argument("--save_steps", type=int, default=10)
    parser.add_argument("--early_stop_interval", type=int, default=10)
    parser.add_argument("--max_length", type=int, default=8192)
    parser.add_argument("--warmup_ratio", type=float, default=0.05)
    parser.add_argument("--truncation_strategy", type=str, default="right")
    parser.add_argument("--dataloader_num_workers", type=int, default=None)
    parser.add_argument("--dataset_num_proc", type=int, default=None)
    parser.add_argument("--deepspeed", type=str, default="")
    parser.add_argument("--cuda_devices", type=str, default="0")
    parser.add_argument("--nproc_per_node", type=int, default=1)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--rpo_alpha", type=float, default=0.1)
    parser.add_argument("--loss_type", type=str, default="sigmoid")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    workspace_root = Path(args.workspace_root).resolve()
    pipeline = DPOTrainPipeline(workspace_root)

    dl_workers = (
        args.dataloader_num_workers
        if args.dataloader_num_workers is not None
        else (0 if sys.platform == "win32" else 4)
    )
    ds_proc = (
        args.dataset_num_proc
        if args.dataset_num_proc is not None
        else (1 if sys.platform == "win32" else 4)
    )

    config = DPOTrainConfig(
        model_path=Path(args.model_path),
        train_dataset=Path(args.train_dataset),
        val_dataset=Path(args.val_dataset),
        output_dir=Path(args.output_dir),
        adapters_path=Path(args.adapters_path),
        ref_adapters_path=Path(args.ref_adapters_path) if args.ref_adapters_path else None,
        model_type=args.model_type,
        torch_dtype=args.torch_dtype,
        num_train_epochs=args.num_train_epochs,
        learning_rate=args.learning_rate,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        eval_steps=args.eval_steps,
        save_steps=args.save_steps,
        early_stop_interval=args.early_stop_interval,
        max_length=args.max_length,
        warmup_ratio=args.warmup_ratio,
        truncation_strategy=args.truncation_strategy,
        dataloader_num_workers=dl_workers,
        dataset_num_proc=ds_proc,
        deepspeed=args.deepspeed,
        cuda_devices=args.cuda_devices,
        nproc_per_node=args.nproc_per_node,
        beta=args.beta,
        rpo_alpha=args.rpo_alpha,
        loss_type=args.loss_type,
        # Use a metric that is actually logged by DPO evaluation.
        # `eval_token_acc` is not produced here, so prefer validation loss.
        extra_args=[
            "--metric_for_best_model",
            "loss",
            "--greater_is_better",
            "false",
        ],
    )
    result = pipeline.run(config)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
