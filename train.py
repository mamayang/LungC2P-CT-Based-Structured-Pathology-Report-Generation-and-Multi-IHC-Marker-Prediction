from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional


DEFAULT_SYSTEM = "\u4f60\u662f\u4e00\u4e2a\u80ba\u764c\u5f71\u50cf\u5b66\u4e13\u5bb6\uff0c\u53ef\u4ee5\u6839\u636e\u80ba\u764c\u75c5\u7076\u5207\u7247\u9884\u6d4b\u60a3\u8005\u7684\u75c5\u7406\u68c0\u9a8c\u62a5\u544a"


@dataclass
class TrainConfig:
    model_path: Path
    train_dataset: Path
    val_dataset: Path
    output_dir: Path
    model_type: str = "llava1_5_hf"
    train_type: str = "lora"  # passed as --tuner_type for ms-swift 4.x
    torch_dtype: str = "bfloat16"
    num_train_epochs: int = 8
    per_device_train_batch_size: int = 1
    per_device_eval_batch_size: int = 1
    learning_rate: float = 5e-4
    lora_rank: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: str = "all-linear"
    gradient_accumulation_steps: int = 2
    eval_steps: int = 20
    save_steps: int = 20
    # ms-swift official: stop after N consecutive saves without best_metric improvement.
    early_stop_interval: Optional[int] = None
    save_total_limit: int = 2
    logging_steps: int = 5
    max_length: int = 8192
    # delete/raise drops overlong samples and can crash eval when all val samples overflow.
    # right truncates instead; safer for multi-image VL models (LLaVA-1.6 anyres, InternVL, etc.).
    truncation_strategy: str = "right"
    system: str = DEFAULT_SYSTEM
    warmup_ratio: float = 0.05
    # Windows + CUDA: multi-worker DataLoader pickles CUDA tensors and OOM easily.
    dataloader_num_workers: int = 0 if sys.platform == "win32" else 8
    dataset_num_proc: int = 1 if sys.platform == "win32" else 8
    deepspeed: str = ""
    freeze_vit: bool = True
    freeze_aligner: bool = True
    gradient_checkpointing: bool = True
    cuda_devices: str = "0"
    nproc_per_node: int = 1
    extra_args: List[str] = field(default_factory=list)


class TrainPipeline:
    _train_type_flag: Optional[str] = None

    def __init__(self, workspace_root: str | Path):
        self.workspace_root = Path(workspace_root).resolve()
        self.runtime_dir = self.workspace_root / "lungpathgpt_intermediate" / "train"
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
        """Pick the LoRA flag accepted by the installed ms-swift CLI.

        Newer ms-swift releases route `swift sft` through `swift.pipelines.*`
        and expect `--tuner_type`. Older releases use `--train_type`.

        The installed module layout is more reliable than help text because
        some environments expose compatibility help that still mentions
        `--train_type` even when the pipeline parser only accepts `--tuner_type`.
        """
        if cls._train_type_flag is not None:
            return cls._train_type_flag

        flag = "--train_type"
        try:
            import importlib.util

            if importlib.util.find_spec("swift.pipelines.train.sft") is not None:
                flag = "--tuner_type"
            elif importlib.util.find_spec("swift.llm.train.sft") is not None:
                flag = "--train_type"
            else:
                proc = subprocess.run(
                    [cls._resolve_swift_cmd(), "sft", "--help"],
                    capture_output=True,
                    text=True,
                    timeout=60,
                )
                help_text = f"{proc.stdout}\n{proc.stderr}"
                # Match argparse option lines like "  --train_type" / "  --tuner_type"
                has_tuner = bool(re.search(r"(?m)^\s*--tuner_type\b", help_text))
                has_train = bool(re.search(r"(?m)^\s*--train_type\b", help_text))
                if has_tuner:
                    flag = "--tuner_type"
                elif has_train:
                    flag = "--train_type"
        except Exception:
            # Keep the legacy default only when we truly cannot inspect the CLI.
            flag = "--train_type"

        cls._train_type_flag = flag
        print(f"[INFO] ms-swift LoRA flag: {flag}")
        return cls._train_type_flag

    @staticmethod
    def _assert_exists(path: Path, label: str) -> None:
        if not path.exists():
            raise FileNotFoundError(f"{label} does not exist: {path}")

    @staticmethod
    def _assert_nonempty_json_array(path: Path, label: str) -> int:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            raise ValueError(f"{label} must be a JSON array: {path}")
        if not data:
            raise ValueError(f"{label} is empty: {path}")
        return len(data)

    def build_command(self, config: TrainConfig) -> List[str]:
        cmd = [
            self._resolve_swift_cmd(),
            "sft",
            "--model",
            str(Path(config.model_path).resolve()),
            self._resolve_train_type_flag(),
            config.train_type,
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
            # Official ms-swift early stopping on eval metric (default: loss, lower is better).
            cmd.extend(["--early_stop_interval", str(int(config.early_stop_interval))])
        if config.extra_args:
            cmd.extend(config.extra_args)
        return cmd

    def build_env(self, config: TrainConfig) -> Dict[str, str]:
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = config.cuda_devices
        env["USE_LIBUV"] = "0"
        env.setdefault("PYTHONUNBUFFERED", "1")
        env.setdefault("OMP_NUM_THREADS", "1")
        # DeepSeek-VL vision + multi-GPU DeepSpeed can hit CUDNN_STATUS_NOT_INITIALIZED.
        env.setdefault("TORCH_CUDNN_V8_API_DISABLED", "1")
        env.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        # Ensure workspace sitecustomize.py is importable inside swift/torchrun workers.
        root = str(self.workspace_root)
        old_pp = env.get("PYTHONPATH", "")
        parts = [p for p in old_pp.split(os.pathsep) if p]
        if root not in parts:
            env["PYTHONPATH"] = root + (os.pathsep + old_pp if old_pp else "")
        # ms-swift uses torchrun whenever NPROC_PER_NODE is set, even for 1 GPU.
        # On Windows this triggers libuv errors; single-GPU should run sft directly.
        if config.nproc_per_node > 1:
            env["NPROC_PER_NODE"] = str(config.nproc_per_node)
        else:
            env.pop("NPROC_PER_NODE", None)
        return env

    def run(self, config: TrainConfig) -> Dict[str, object]:
        model_path = Path(config.model_path).resolve()
        train_dataset = Path(config.train_dataset).resolve()
        val_dataset = Path(config.val_dataset).resolve()
        output_dir = Path(config.output_dir).resolve()

        self._assert_exists(model_path, "model_path")
        self._assert_exists(train_dataset, "train_dataset")
        self._assert_exists(val_dataset, "val_dataset")
        train_n = self._assert_nonempty_json_array(train_dataset, "train_dataset")
        val_n = self._assert_nonempty_json_array(val_dataset, "val_dataset")
        output_dir.mkdir(parents=True, exist_ok=True)

        config = TrainConfig(
            model_path=model_path,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            output_dir=output_dir,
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
            "train_dataset": str(train_dataset),
            "val_dataset": str(val_dataset),
            "output_dir": str(output_dir),
        }
        manifest_path = self.runtime_dir / "train_manifest.json"
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

        print(f"[INFO] train samples={train_n}, val samples={val_n}", flush=True)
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
            raise RuntimeError(f"swift sft failed with return code {proc.returncode}")

        checkpoints = sorted(output_dir.glob("**/checkpoint-*"), key=lambda p: p.stat().st_mtime, reverse=True)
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
