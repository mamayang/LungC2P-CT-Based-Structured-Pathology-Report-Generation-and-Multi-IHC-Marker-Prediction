from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional


DEFAULT_SYSTEM = "你是一个肺癌影像学专家，可以根据肺癌病灶切片预测患者的病理检验报告"


@dataclass(frozen=True)
class BackboneProfile:
    model_path: str
    model_type: str
    output_dir: str
    system: str = DEFAULT_SYSTEM
    learning_rate: float = 5e-4
    lora_rank: int = 16
    lora_alpha: int = 32
    max_length: int = 8096
    torch_dtype: str = "bfloat16"
    freeze_vit: bool = True
    freeze_aligner: bool = True
    gradient_checkpointing: bool = True
    target_modules: str = "all-linear"
    target_modules_list: tuple[str, ...] = ()
    extra_args: tuple[str, ...] = ()


BACKBONE_PROFILES: dict[str, BackboneProfile] = {
    "llava15": BackboneProfile(
        model_path="model/llava-1___5-7b-hf",
        model_type="llava1_5_hf",
        output_dir="Result/llava/train_run",
        system=DEFAULT_SYSTEM,
    ),
    "llava16": BackboneProfile(
        model_path="model/llava-v1.6-mistral-7b-hf",
        model_type="llava1_6_mistral_hf",
        output_dir="Result/llava16/train_run",
        system=DEFAULT_SYSTEM,
        max_length=10240,
        torch_dtype="bfloat16",
        # LLaVA may still report eval_loss=nan on some batches; early-stop on
        # token_acc (which stays finite) instead of loss.
        extra_args=(
            "--metric_for_best_model",
            "token_acc",
            "--greater_is_better",
            "true",
        ),
    ),
    "internvl3": BackboneProfile(
        model_path="model/InternVL3-8B",
        # OpenGVLab 自定义格式（InternVLChatConfig + trust_remote_code）。
        # 新版 ms-swift 里 model_type=internvl 走 Transformers 原生 InternVLConfig，
        # 会与本地 InternVL3-8B 冲突；官方对 InternVL3-8B 应使用 internvl_chat。
        model_type="internvl_chat",
        output_dir="Result/InternVL3/train_run",
        system=DEFAULT_SYSTEM,
        learning_rate=1e-4,
        max_length=8200,
        lora_rank=8,
        lora_alpha=16,
        # Freeze vision tower on small CT datasets to reduce overfitting.
        freeze_vit=True,
        freeze_aligner=True,
        target_modules="",
        target_modules_list=("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"),
    ),
    "deepseekvl": BackboneProfile(
        model_path="model/deepseek-vl-7b-chat",
        model_type="deepseek_vl",
        output_dir="Result/deepseek-vl/train_run",
        system=DEFAULT_SYSTEM,
        learning_rate=1e-4,
        lora_rank=8,
        lora_alpha=16,
        max_length=4096,
        torch_dtype="float16",
        freeze_vit=True,
        freeze_aligner=True,
        gradient_checkpointing=False,
        target_modules="all-linear",
    ),
    "qwen2vl": BackboneProfile(
        model_path="model/Qwen2-VL-7B-Instruct",
        model_type="qwen2_vl",
        output_dir="Result/Qwen2-VL/train_run",
        system=DEFAULT_SYSTEM,
        learning_rate=1e-4,
        lora_rank=8,
        lora_alpha=16,
        max_length=4096,
        torch_dtype="float16",
        freeze_vit=True,
        freeze_aligner=True,
        target_modules="all-linear",
    ),
    "qwen3vl": BackboneProfile(
        model_path="model/Qwen3-VL-8B-Instruct",
        model_type="qwen3_vl",
        output_dir="Result/Qwen3-VL/train_run",
        system=DEFAULT_SYSTEM,
        learning_rate=2e-4,
        max_length=4096,
        freeze_vit=False,
        freeze_aligner=False,
        target_modules="",
        target_modules_list=("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"),
    ),
}


def resolve_backbone_profile(backbone: str | None) -> BackboneProfile | None:
    if not backbone:
        return None
    key = backbone.strip().lower()
    return BACKBONE_PROFILES.get(key)

try:
    from .preprocessing.dataset_builder import (
        DatasetBuildConfig,
        build_train_val_dataset,
        dump_dataset,
        load_exclude_cases,
        parse_test_hospitals,
        parse_train_hospitals,
    )
    from .preprocessing.preprocess import CTPreprocessor, PreprocessConfig, is_image_label_layout
    from .preprocessing.resize import ResizeConfig, SliceResizer
    from .train import TrainConfig, TrainPipeline
    from .utils.paths import DatasetLayout, resolve_dataset_layout
    from .utils.pipeline import PipelineManager
except ImportError:  # pragma: no cover - allows running as a plain script
    from preprocessing.dataset_builder import (
        DatasetBuildConfig,
        build_train_val_dataset,
        dump_dataset,
        load_exclude_cases,
        parse_test_hospitals,
        parse_train_hospitals,
    )
    from preprocessing.preprocess import CTPreprocessor, PreprocessConfig, is_image_label_layout
    from preprocessing.resize import ResizeConfig, SliceResizer
    from train import TrainConfig, TrainPipeline
    from utils.paths import DatasetLayout, resolve_dataset_layout
    from utils.pipeline import PipelineManager

try:  # evaluation is optional in the training-only upload package
    from .eval import EvalConfig, EvalPipeline
except ImportError:
    try:
        from eval import EvalConfig, EvalPipeline
    except ImportError:
        EvalConfig = None
        EvalPipeline = None


@dataclass
class AgentRequest:
    dataset_root: str
    mode: str = "train"  # train | eval
    instruction: str = "请生成病理报告。"
    excel_name: str = "ID_Pathological_results.xlsx"
    backbone: str = "llava15"
    model_path: str = ""
    output_dir: str = ""
    model_type: str = ""
    adapters_path: str = ""
    result_path: str = ""
    min_size: int = 224
    max_slices: int = 12
    max_slices_test: int = 6
    test_hospitals: str = ""
    train_hospitals: str = ""
    cv_folds: int = 5
    exclude_excel: str = ""
    exclude_col: str = "Empty_case"
    seed: int = 42
    overwrite: bool = False
    learning_rate: float = 5e-4
    lora_rank: int = 16
    lora_alpha: int = 32
    num_train_epochs: int = 8
    per_device_train_batch_size: int = 1
    per_device_eval_batch_size: int = 1
    gradient_accumulation_steps: int = 2
    eval_steps: int = 20
    save_steps: int = 20
    early_stop_interval: int | None = None
    max_length: int = 8096
    truncation_strategy: str = "right"
    dataloader_num_workers: int | None = None
    dataset_num_proc: int | None = None
    deepspeed: str = ""
    cuda_devices: str = "0"
    nproc_per_node: int = 1
    torch_dtype: str = "bfloat16"
    temperature: float = 0.1
    max_new_tokens: int = 2048
    skip_train: bool = False
    skip_preprocess: bool = False
    rebuild_dataset: bool = False
    eval_on_train: bool = False
    eval_on_hospital: bool = False
    extra: Dict[str, Any] = field(default_factory=dict)


def _hospital_test_json(layout: "DatasetLayout", max_slices_test) -> Path:
    """External (hold-out hospital) test file, e.g. QAtest_hospital_slice_4.json."""
    name = (f"QAtest_hospital_slice_{max_slices_test}.json"
            if max_slices_test else "QAtest_hospital.json")
    return layout.dataset_out_root / name


@dataclass
class AgentResponse:
    status: str
    message: str
    payload: Optional[Dict[str, Any]] = None


class LungPathGPT:
    def __init__(self, workspace_root: str | Path):
        self.workspace_root = Path(workspace_root).resolve()
        self.pipeline = PipelineManager(self.workspace_root)
        self.trainer = TrainPipeline(self.workspace_root)
        self.evaluator = EvalPipeline(self.workspace_root) if EvalPipeline is not None else None

    def _resolve_path(self, raw_path: str | Path | None) -> Path | None:
        if raw_path is None:
            return None
        path = Path(raw_path)
        if path.is_absolute():
            return path.resolve()
        return (self.workspace_root / path).resolve()

    def _resolve_dataset_layout(
        self,
        dataset_root_path: Path,
        mode: str,
        max_slices: int | None = None,
        max_slices_test: int | None = None,
        hospital_split: bool = False,
    ) -> DatasetLayout:
        """Resolve original_root / Auto_preprocessed / split JSONs from dataset_root."""
        return resolve_dataset_layout(
            dataset_root_path,
            mode=mode,
            max_slices=max_slices,
            max_slices_test=max_slices_test,
            hospital_split=hospital_split,
        )

    def validate_request(self, request: AgentRequest) -> None:
        if request.mode not in {"train", "eval"}:
            raise ValueError("mode must be 'train' or 'eval'")
        dataset_root = self._resolve_path(request.dataset_root)
        if dataset_root is None or not dataset_root.exists():
            raise FileNotFoundError(f"dataset_root does not exist: {request.dataset_root}")
        layout = self._resolve_dataset_layout(
            dataset_root,
            mode=request.mode,
            max_slices=request.max_slices,
            max_slices_test=request.max_slices_test,
            hospital_split=bool(request.train_hospitals and request.test_hospitals),
        )
        if not layout.original_root.is_dir():
            raise FileNotFoundError(f"Original directory does not exist: {layout.original_root}")
        profile = resolve_backbone_profile(request.backbone)
        if profile is None:
            raise ValueError(f"Unknown backbone: {request.backbone}. Available: {', '.join(BACKBONE_PROFILES)}")
        model_path = self._resolve_path(request.model_path or profile.model_path)
        if model_path is None or not model_path.exists():
            raise FileNotFoundError(f"model_path does not exist: {request.model_path or profile.model_path}")
        if request.nproc_per_node < 1:
            raise ValueError("nproc_per_node must be >= 1")
        if request.mode == "eval":
            adapters = self._resolve_path(request.adapters_path)
            if adapters is None or not str(request.adapters_path).strip():
                raise ValueError("adapters_path is required when mode='eval'")

    def _build_runtime_payload(self, request: AgentRequest) -> Dict[str, Any]:
        profile = resolve_backbone_profile(request.backbone)
        model_path = request.model_path or (profile.model_path if profile else "")
        output_dir = request.output_dir or (profile.output_dir if profile else "")
        model_type = request.model_type or (profile.model_type if profile else "")
        system = profile.system if profile else DEFAULT_SYSTEM
        dataset_root = self._resolve_path(request.dataset_root)
        layout = (
            self._resolve_dataset_layout(
                dataset_root,
                mode=request.mode,
                max_slices=request.max_slices,
                max_slices_test=request.max_slices_test,
                hospital_split=bool(request.train_hospitals and request.test_hospitals),
            )
            if dataset_root
            else None
        )
        return {
            "dataset_root": str(dataset_root) if dataset_root else request.dataset_root,
            "dataset_layout": {
                "workspace_base": str(layout.workspace_base) if layout else None,
                "auto_pre_root": str(layout.auto_pre_root) if layout else None,
                "val_json": str(layout.val_json) if layout else None,
                "train_json": str(layout.train_json) if layout else None,
            },
            "mode": request.mode,
            "excel_name": request.excel_name,
            "backbone": request.backbone,
            "model_path": str(self._resolve_path(model_path)),
            "output_dir": str(self._resolve_path(output_dir)),
            "model_type": model_type,
            "adapters_path": str(self._resolve_path(request.adapters_path)) if request.adapters_path else "",
            "result_path": str(self._resolve_path(request.result_path)) if request.result_path else "",
            "system": system,
            "min_size": request.min_size,
            "max_slices": request.max_slices,
            "max_slices_test": request.max_slices_test,
            "test_hospitals": request.test_hospitals,
            "train_hospitals": request.train_hospitals,
            "cv_folds": request.cv_folds,
            "exclude_excel": request.exclude_excel,
            "learning_rate": request.learning_rate,
            "lora_rank": request.lora_rank,
            "lora_alpha": request.lora_alpha,
            "num_train_epochs": request.num_train_epochs,
            "per_device_train_batch_size": request.per_device_train_batch_size,
            "per_device_eval_batch_size": request.per_device_eval_batch_size,
            "gradient_accumulation_steps": request.gradient_accumulation_steps,
            "eval_steps": request.eval_steps,
            "save_steps": request.save_steps,
            "early_stop_interval": request.early_stop_interval,
            "max_length": request.max_length,
            "truncation_strategy": request.truncation_strategy,
            "deepspeed": request.deepspeed,
            "cuda_devices": request.cuda_devices,
            "nproc_per_node": request.nproc_per_node,
            "torch_dtype": request.torch_dtype,
            "temperature": request.temperature,
            "max_new_tokens": request.max_new_tokens,
            "skip_train": request.skip_train,
            "rebuild_dataset": request.rebuild_dataset,
            "eval_on_train": request.eval_on_train,
            "overwrite": request.overwrite,
            "extra": request.extra or {},
        }

    def _list_hospitals(self, original_root: Path) -> list[Path]:
        reserved_dirs = {
            "Original",
            "Auto_preprocessed",
            "dataset_outputs",
            "__pycache__",
            "preprocessed",
            "resized",
        }
        return sorted(
            [
                d
                for d in original_root.iterdir()
                if d.is_dir() and not d.name.startswith(".") and d.name not in reserved_dirs
            ],
            key=lambda p: p.name,
        )

    def _resolve_case_dirs(self, original_root: Path) -> list[tuple[str, Path]]:
        """Resolve per-case folders for the case-dir layout only.

        Hospitals that use ``image/`` + ``label/`` are handled separately.
        """
        reserved_dirs = {
            "Original",
            "Auto_preprocessed",
            "dataset_outputs",
            "__pycache__",
            "preprocessed",
            "resized",
            "image",
            "label",
        }
        case_dirs: list[tuple[str, Path]] = []
        for hosp_dir in self._list_hospitals(original_root):
            if is_image_label_layout(hosp_dir):
                continue
            children = [
                d
                for d in hosp_dir.iterdir()
                if d.is_dir() and not d.name.startswith(".") and d.name not in reserved_dirs
            ]
            if children:
                for case_dir in sorted(children, key=lambda p: p.name):
                    case_dirs.append((hosp_dir.name, case_dir))
            else:
                case_dirs.append((hosp_dir.name, hosp_dir))
        return case_dirs

    def _resize_case_slices(
        self,
        case_pre_out: Path,
        case_res_out: Path,
        min_size: int,
        overwrite: bool,
    ) -> None:
        if not case_pre_out.exists():
            return
        resizer = SliceResizer(
            ResizeConfig(
                input_root=case_pre_out,
                output_root=case_res_out,
                min_size=min_size,
                overwrite=overwrite,
            )
        )
        resizer.run()

    def _build_datasets(self, request: AgentRequest, layout: DatasetLayout) -> Dict[str, Any]:
        original_root = layout.original_root
        auto_pre_root = layout.auto_pre_root
        auto_pre_root.mkdir(parents=True, exist_ok=True)
        dataset_out_root = layout.dataset_out_root
        dataset_out_root.mkdir(parents=True, exist_ok=True)

        if request.skip_preprocess:
            print(
                "[INFO] skip_preprocess=True: skipping NRRD slice extraction and resize; "
                f"reusing existing slices under {auto_pre_root}",
                flush=True,
            )
        else:
            # Layout A: hospital/image/Case_xxx.nrrd + hospital/label/Case_xxx.nrrd
            for hosp_dir in self._list_hospitals(original_root):
                if not is_image_label_layout(hosp_dir):
                    continue
                print(f"[INFO] detected image/label layout: {hosp_dir.name}")
                pre = CTPreprocessor(
                    PreprocessConfig(
                        input_root=hosp_dir,
                        output_root=auto_pre_root,
                        overwrite=request.overwrite,
                        hospital_name=hosp_dir.name,
                        max_slices=request.max_slices,
                    )
                )
                case_outs = pre.run()
                for case_pre_out in case_outs:
                    case_res_out = case_pre_out.parent / "resized_data"
                    self._resize_case_slices(
                        case_pre_out, case_res_out, request.min_size, request.overwrite
                    )

            # Layout B: hospital/Case_xxx/image.nrrd + DL_mask.nrrd
            for hosp_name, case_dir in self._resolve_case_dirs(original_root):
                case_pre_out = auto_pre_root / hosp_name / case_dir.name / "slice_data"
                case_res_out = auto_pre_root / hosp_name / case_dir.name / "resized_data"
                pre = CTPreprocessor(
                    PreprocessConfig(
                        input_root=case_dir,
                        output_root=auto_pre_root,
                        overwrite=request.overwrite,
                        hospital_name=hosp_name,
                        max_slices=request.max_slices,
                    )
                )
                pre.run()
                self._resize_case_slices(case_pre_out, case_res_out, request.min_size, request.overwrite)

        exclude_cases = None
        if request.exclude_excel and str(request.exclude_excel).strip():
            exclude_path = self._resolve_path(request.exclude_excel)
            if exclude_path is not None and exclude_path.exists():
                exclude_cases = load_exclude_cases(exclude_path, request.exclude_col)
                print(f"[INFO] Loaded exclude list: {len(exclude_cases)} cases")
            else:
                print(f"[WARN] Exclude Excel not found: {request.exclude_excel}")

        source_root_for_build = auto_pre_root if auto_pre_root.exists() else original_root
        train_out = layout.train_json
        val_out = layout.val_json
        test_out = layout.dataset_out_root / (
            f"QAtest_hospital_slice_{request.max_slices_test}.json"
            if request.max_slices_test else "QAtest_hospital.json"
        )
        cfg = DatasetBuildConfig(
            root=source_root_for_build,
            excel_root=original_root,
            excel_name=request.excel_name,
            train_out=train_out,
            val_out=val_out,
            max_slices=request.max_slices,
            max_slices_test=request.max_slices_test,
            seed=request.seed,
            test_hospitals=parse_test_hospitals(request.test_hospitals),
            train_hospitals=parse_train_hospitals(request.train_hospitals),
            test_out=test_out,
            exclude_cases=exclude_cases,
            dataset_mode="train",
        )
        print(f"[INFO] building train/val dataset from {source_root_for_build}", flush=True)
        print(f"[INFO] auto_pre_root={auto_pre_root}", flush=True)
        train_items, val_items, stat = build_train_val_dataset(cfg)
        print(f"[INFO] dataset build done: stat={stat}", flush=True)
        if not train_items:
            raise ValueError(
                "No training samples generated. Check Original cases, Excel id/text matching, "
                "and whether Auto_preprocessed contains slices."
            )
        if not val_items:
            raise ValueError("Validation set is empty. Check split settings or add more cases.")
        dump_dataset(train_items, train_out)
        dump_dataset(val_items, val_out)
        print(
            f"[INFO] wrote datasets train={train_out} (n={len(train_items)}) "
            f"val={val_out} (n={len(val_items)})",
            flush=True,
        )
        return {
            "original_root": str(original_root),
            "workspace_base": str(layout.workspace_base),
            "preprocess": {"output_root": str(auto_pre_root)},
            "resize": {"output_root": str(auto_pre_root)},
            "dataset": {
                "train_out": str(train_out),
                "val_out": str(val_out),
                "stat": stat,
            },
            "train_out": train_out,
            "val_out": val_out,
        }

    def _run_pipeline(self, request: AgentRequest) -> Dict[str, Any]:
        dataset_root_path = self._resolve_path(request.dataset_root)
        profile = resolve_backbone_profile(request.backbone)
        if profile is None:
            raise ValueError(f"Unknown backbone: {request.backbone}")
        model_path = self._resolve_path(request.model_path or profile.model_path)
        if dataset_root_path is None or model_path is None:
            raise ValueError("dataset_root and model_path are required")

        layout = self._resolve_dataset_layout(
            dataset_root_path,
            mode=request.mode,
            max_slices=request.max_slices,
            max_slices_test=request.max_slices_test,
            hospital_split=bool(request.train_hospitals and request.test_hospitals),
        )
        print(f"[INFO] dataset_root={layout.original_root}")
        print(f"[INFO] auto_pre_root={layout.auto_pre_root}")
        if request.eval_on_hospital:
            target_json = _hospital_test_json(layout, request.max_slices_test)
        else:
            target_json = layout.train_json if request.eval_on_train else layout.val_json
        print(f"[INFO] val_json={layout.val_json}")
        print(f"[INFO] train_json={layout.train_json}")
        print(f"[INFO] eval_target_json={target_json}")

        if request.mode == "eval":
            return self._run_eval_pipeline(request, profile, model_path, layout)

        output_dir = self._resolve_path(request.output_dir or profile.output_dir)
        if output_dir is None:
            raise ValueError("output_dir is required")

        built = self._build_datasets(request, layout)
        result: Dict[str, Any] = {
            "dataset_root": str(dataset_root_path),
            "original_root": built["original_root"],
            "workspace_base": built["workspace_base"],
            "preprocess": built["preprocess"],
            "resize": built["resize"],
            "dataset": built["dataset"],
        }
        if request.skip_train:
            result["train"] = {"skipped": True, "reason": "skip_train=True"}
            return result

        train_out = built["train_out"]
        val_out = built["val_out"]
        train_cfg = TrainConfig(
            model_path=model_path,
            train_dataset=train_out,
            val_dataset=val_out,
            output_dir=output_dir,
            model_type=request.model_type or profile.model_type,
            torch_dtype=request.torch_dtype or profile.torch_dtype,
            system=profile.system,
            num_train_epochs=request.num_train_epochs,
            per_device_train_batch_size=request.per_device_train_batch_size,
            per_device_eval_batch_size=request.per_device_eval_batch_size,
            gradient_accumulation_steps=request.gradient_accumulation_steps,
            eval_steps=request.eval_steps,
            save_steps=request.save_steps,
            early_stop_interval=request.early_stop_interval,
            learning_rate=request.learning_rate if request.learning_rate != 5e-4 else profile.learning_rate,
            lora_rank=request.lora_rank if request.lora_rank != 16 else profile.lora_rank,
            lora_alpha=request.lora_alpha if request.lora_alpha != 32 else profile.lora_alpha,
            max_length=request.max_length if request.max_length != 8096 else profile.max_length,
            truncation_strategy=request.truncation_strategy,
            deepspeed=request.deepspeed,
            cuda_devices=request.cuda_devices,
            nproc_per_node=request.nproc_per_node,
        )
        train_cfg.target_modules = profile.target_modules
        if profile.target_modules_list:
            train_cfg.extra_args = ["--target_modules", *profile.target_modules_list, *list(profile.extra_args)]
        else:
            train_cfg.extra_args = list(profile.extra_args)
        train_cfg.freeze_vit = profile.freeze_vit
        train_cfg.freeze_aligner = profile.freeze_aligner
        train_cfg.gradient_checkpointing = profile.gradient_checkpointing
        if request.dataloader_num_workers is not None:
            train_cfg.dataloader_num_workers = request.dataloader_num_workers
        if request.dataset_num_proc is not None:
            train_cfg.dataset_num_proc = request.dataset_num_proc
        train_result = self.trainer.run(train_cfg)
        result["train"] = train_result
        return result

    def _run_eval_pipeline(
        self,
        request: AgentRequest,
        profile: BackboneProfile,
        model_path: Path,
        layout: DatasetLayout,
    ) -> Dict[str, Any]:
        if self.evaluator is None:
            raise RuntimeError(
                "eval.py is not included in this training-only upload; "
                "run evaluation from the full test package"
            )
        if request.eval_on_hospital:
            target_json = _hospital_test_json(layout, request.max_slices_test)
        else:
            target_json = layout.train_json if request.eval_on_train else layout.val_json
        need_rebuild = request.rebuild_dataset or (not target_json.exists())
        result: Dict[str, Any] = {
            "dataset_root": str(layout.original_root),
            "original_root": str(layout.original_root),
            "workspace_base": str(layout.workspace_base),
            "auto_pre_root": str(layout.auto_pre_root),
            "eval_on_train": request.eval_on_train,
        }
        if need_rebuild:
            split_name = target_json.name
            print(f"[INFO] rebuilding QAdata/QAtest from dataset_root before eval (target={split_name})")
            built = self._build_datasets(request, layout)
            result.update(
                {
                    "preprocess": built["preprocess"],
                    "resize": built["resize"],
                    "dataset": built["dataset"],
                }
            )
            val_out = Path(_hospital_test_json(layout, request.max_slices_test)
                           if request.eval_on_hospital
                           else built["train_out"] if request.eval_on_train else built["val_out"])
        else:
            val_out = target_json
            result["dataset"] = {
                "train_out": str(layout.train_json),
                "val_out": str(layout.val_json),
                "target_out": str(val_out),
                "rebuilt": False,
            }

        adapters_path = self._resolve_path(request.adapters_path)
        if adapters_path is None:
            raise ValueError("adapters_path is required for eval")
        default_result = (
            Path(profile.output_dir).parent / "eval_run" / "predictions.jsonl"
            if profile.output_dir
            else Path("Result/eval_run/predictions.jsonl")
        )
        result_path = self._resolve_path(request.result_path) if request.result_path else (
            self.workspace_root / default_result
        )
        assert result_path is not None

        eval_result = self.evaluator.run(
            EvalConfig(
                model_path=model_path,
                adapters_path=adapters_path,
                val_dataset=val_out,
                result_path=result_path,
                model_type=request.model_type or profile.model_type,
                system=profile.system,
                torch_dtype=request.torch_dtype or profile.torch_dtype,
                temperature=request.temperature,
                max_new_tokens=request.max_new_tokens,
                max_length=request.max_length if request.max_length != 8096 else profile.max_length,
                cuda_devices=request.cuda_devices,
                nproc_per_node=request.nproc_per_node,
            )
        )
        result["eval"] = eval_result
        return result

    def run(self, request: AgentRequest) -> AgentResponse:
        self.validate_request(request)
        request_id = self.pipeline.make_request_id(request.mode)
        request_file = self.pipeline.save_request(request_id, self._build_runtime_payload(request))
        try:
            result_payload = self._run_pipeline(request)
            result_payload.update({"request_id": request_id, "request_file": str(request_file), "status": "done"})
            result_file = self.pipeline.save_result(request_id, result_payload)
            msg = "Eval pipeline completed" if request.mode == "eval" else "Train pipeline completed"
            return AgentResponse(
                status="ok",
                message=msg,
                payload={"request_file": str(request_file), "result_file": str(result_file), "result": result_payload},
            )
        except Exception as exc:
            error_payload = {
                "request_id": request_id,
                "request_file": str(request_file),
                "status": "error",
                "error": str(exc),
            }
            result_file = self.pipeline.save_result(request_id, error_payload)
            return AgentResponse(
                status="error",
                message=str(exc),
                payload={"request_file": str(request_file), "result_file": str(result_file), "result": error_payload},
            )
