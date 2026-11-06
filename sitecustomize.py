from __future__ import annotations

"""Runtime patches for ms-swift / Transformers compatibility.

This module is imported automatically when the workspace root is on PYTHONPATH.
It attaches a ``generate`` attribute to the Transformers base model class so
older ms-swift code that expects ``submodel.generate`` keeps working with newer
Transformers releases where the class no longer inherits ``GenerationMixin``
indirectly. Backbone-specific DeepSeek-VL compatibility patches are applied
separately below.

It also provides a fallback for remote-code VLMs (e.g. InternVLChatModel) that
never call ``post_init()`` and therefore lack ``all_tied_weights_keys``, which
newer Transformers reads during ``from_pretrained`` CUDA allocator warmup.
"""


def _patch_torch_fsdp_module() -> None:
    """ms-swift 4.x imports ``FSDPModule`` (PyTorch FSDP2, torch>=2.4).

    Older torch builds in custom conda envs may lack this symbol and crash while
    importing swift trainers, even when DeepSpeed ZeRO-2 is used.
    """
    try:
        import torch.distributed.fsdp as fsdp
    except Exception:
        return
    if hasattr(fsdp, "FSDPModule"):
        return

    class FSDPModule:  # type: ignore[too-many-ancestors]
        """Compatibility stub for ms-swift callback imports on older torch."""

    fsdp.FSDPModule = FSDPModule  # type: ignore[attr-defined]
    print("[sitecustomize] patched torch.distributed.fsdp.FSDPModule stub for older torch", flush=True)


def _attach_generate() -> None:
    try:
        from transformers.generation.utils import GenerationMixin
        from transformers.modeling_utils import PreTrainedModel
    except Exception:
        return

    # Patch the base class first. This fixes instances whose lookup resolves
    # through PreTrainedModel rather than the concrete DeepSeek subclass.
    if not hasattr(PreTrainedModel, "generate"):
        PreTrainedModel.generate = GenerationMixin.generate  # type: ignore[assignment]
    if hasattr(GenerationMixin, "can_generate") and not hasattr(PreTrainedModel, "can_generate"):
        PreTrainedModel.can_generate = GenerationMixin.can_generate  # type: ignore[assignment]


def _patch_all_tied_weights_keys() -> None:
    """Fallback for trust_remote_code models missing ``all_tied_weights_keys``."""
    try:
        import torch.nn as nn
    except Exception:
        return

    if getattr(nn.Module, "_lungpathgpt_tied_keys_patched", False):
        return

    _orig_getattr = nn.Module.__getattr__

    def _patched_getattr(self, name):  # type: ignore[no-untyped-def]
        if name == "all_tied_weights_keys":
            # Prefer computing via post_init when available; else empty mapping.
            post_init = getattr(type(self), "post_init", None)
            if callable(post_init) and not self.__dict__.get("_lungpathgpt_post_init_tried", False):
                self.__dict__["_lungpathgpt_post_init_tried"] = True
                try:
                    post_init(self)
                except Exception:
                    pass
                if "all_tied_weights_keys" in self.__dict__:
                    return self.__dict__["all_tied_weights_keys"]
            empty: dict = {}
            self.__dict__["all_tied_weights_keys"] = empty
            return empty
        return _orig_getattr(self, name)

    nn.Module.__getattr__ = _patched_getattr  # type: ignore[method-assign]
    nn.Module._lungpathgpt_tied_keys_patched = True  # type: ignore[attr-defined]


_patch_torch_fsdp_module()
_attach_generate()
_patch_all_tied_weights_keys()


def _patch_deepseek_vl_mutable_config_defaults() -> None:
    """Fix DeepSeek-VL VisionConfig/AlignerConfig for new Transformers.

    New transformers turns PretrainedConfig subclasses into dataclasses.
    Upstream DeepSeek-VL still has ``params: AttrDict = {}``, which raises:
      ValueError: mutable default <class 'dict'> for field params is not allowed

    Patch the cached modeling_vlm.py before ms-swift imports it.
    """
    from pathlib import Path

    candidates = [
        Path.home() / ".cache/modelscope/hub/_github/DeepSeek-VL/deepseek_vl/models/modeling_vlm.py",
        Path.home() / ".cache/huggingface/modules/transformers_modules",
    ]
    # Also scan local model trees that may vendor the same file.
    try:
        root = Path(__file__).resolve().parent
        candidates.extend(root.glob("model/**/modeling_vlm.py"))
        candidates.extend(root.glob("**/DeepSeek-VL/**/modeling_vlm.py"))
    except Exception:
        pass

    old_vision = """class VisionConfig(PretrainedConfig):
    model_type = "vision"
    cls: str = ""
    params: AttrDict = {}

    def __init__(self, **kwargs):"""
    new_vision = """class VisionConfig(PretrainedConfig):
    model_type = "vision"

    def __init__(self, **kwargs):"""
    old_aligner = """class AlignerConfig(PretrainedConfig):
    model_type = "aligner"
    cls: str = ""
    params: AttrDict = {}

    def __init__(self, **kwargs):"""
    new_aligner = """class AlignerConfig(PretrainedConfig):
    model_type = "aligner"

    def __init__(self, **kwargs):"""

    # Alternate forms if AttrDict typing differs.
    variants = [
        (old_vision, new_vision),
        (old_aligner, new_aligner),
        (
            "params: AttrDict = {}",
            "# patched: mutable class default removed for transformers dataclass compat",
        ),
        (
            "params: dict = {}",
            "# patched: mutable class default removed for transformers dataclass compat",
        ),
        (
            "params: Dict = {}",
            "# patched: mutable class default removed for transformers dataclass compat",
        ),
    ]

    seen: set[str] = set()
    for path in candidates:
        try:
            if path.is_dir():
                for p in path.rglob("modeling_vlm.py"):
                    _patch_one_deepseek_vlm(p, variants, seen)
            elif path.is_file():
                _patch_one_deepseek_vlm(path, variants, seen)
        except Exception:
            continue


def _patch_one_deepseek_vlm(path, variants, seen: set[str]) -> None:
    key = str(path.resolve())
    if key in seen or not path.exists():
        return
    seen.add(key)
    text = path.read_text(encoding="utf-8")
    if "mutable class default removed" in text:
        return
    if "params: AttrDict = {}" not in text and "params: dict = {}" not in text and "params: Dict = {}" not in text:
        return
    new_text = text
    for old, new in variants:
        if old in new_text:
            new_text = new_text.replace(old, new)
    # If only comment-replaced params lines remain beside cls annotations, drop cls class attrs too.
    new_text = new_text.replace("    cls: str = \"\"\n", "")
    if new_text != text:
        path.write_text(new_text, encoding="utf-8")
        print(f"[sitecustomize] patched DeepSeek-VL config defaults: {path}", flush=True)


_patch_deepseek_vl_mutable_config_defaults()


def _apply_multimodality_peft_methods(cls) -> None:
    if getattr(cls, "_lungpathgpt_peft_patched", False):
        return

    def prepare_inputs_for_generation(self, *args, **kwargs):  # type: ignore[no-untyped-def]
        lm = getattr(self, "language_model", None)
        if lm is not None and hasattr(lm, "prepare_inputs_for_generation"):
            return lm.prepare_inputs_for_generation(*args, **kwargs)
        input_ids = args[0] if args else kwargs.get("input_ids")
        out = {"input_ids": input_ids}
        for key in ("attention_mask", "past_key_values", "use_cache", "position_ids"):
            if key in kwargs:
                out[key] = kwargs[key]
        return out

    def generate(self, *args, **kwargs):  # type: ignore[no-untyped-def]
        lm = getattr(self, "language_model", None)
        if lm is None or not hasattr(lm, "generate"):
            raise AttributeError("MultiModalityCausalLM.language_model.generate is unavailable")
        return lm.generate(*args, **kwargs)

    cls.prepare_inputs_for_generation = prepare_inputs_for_generation  # type: ignore[method-assign,assignment]
    if not hasattr(cls, "generate"):
        cls.generate = generate  # type: ignore[method-assign,assignment]
    cls._lungpathgpt_peft_patched = True  # type: ignore[attr-defined]
    print("[sitecustomize] patched MultiModalityCausalLM.prepare_inputs_for_generation for PEFT", flush=True)


def _patch_deepseek_vl1_peft_compat() -> None:
    """PEFT expects CausalLM APIs on the outer DeepSeek-VL wrapper.

    Official MultiModalityCausalLM only exposes generate/prepare_inputs on
    ``language_model``. Newer peft does:
      self.base_model_prepare_inputs_for_generation = self.base_model.prepare_inputs_for_generation
    and crashes without this method on MultiModalityCausalLM.

    Uses a meta_path finder so the patch applies even when DeepSeek-VL is
    imported via importlib after sitecustomize (ms-swift path).
    """
    import importlib.abc
    import sys

    try:
        from deepseek_vl.models.modeling_vlm import MultiModalityCausalLM

        _apply_multimodality_peft_methods(MultiModalityCausalLM)
    except Exception:
        pass

    if not any(getattr(f, "_lungpathgpt_dsvl_finder", False) for f in sys.meta_path):

        class _DeepSeekVLPeftFinder(importlib.abc.MetaPathFinder):
            _lungpathgpt_dsvl_finder = True

            def find_spec(self, fullname, path, target=None):  # type: ignore[no-untyped-def]
                if fullname != "deepseek_vl.models.modeling_vlm":
                    return None
                for finder in sys.meta_path:
                    if finder is self:
                        continue
                    try:
                        spec = finder.find_spec(fullname, path, target)  # type: ignore[union-attr]
                    except Exception:
                        continue
                    if spec is None or spec.loader is None:
                        continue
                    orig_loader = spec.loader

                    class _Loader:
                        def create_module(self, spec):  # type: ignore[no-untyped-def]
                            create = getattr(orig_loader, "create_module", None)
                            return create(spec) if callable(create) else None

                        def exec_module(self, module):  # type: ignore[no-untyped-def]
                            orig_loader.exec_module(module)
                            cls = getattr(module, "MultiModalityCausalLM", None)
                            if cls is not None:
                                _apply_multimodality_peft_methods(cls)

                    spec.loader = _Loader()  # type: ignore[assignment]
                    return spec
                return None

        sys.meta_path.insert(0, _DeepSeekVLPeftFinder())

    def _ensure_peft_causal_init_patch() -> None:
        try:
            import peft.peft_model as peft_model
        except Exception:
            return
        if getattr(peft_model, "_lungpathgpt_peft_init_patched", False):
            return
        _orig_causal_init = peft_model.PeftModelForCausalLM.__init__

        def _causal_init(self, *args, **kwargs):  # type: ignore[no-untyped-def]
            model = kwargs.get("model", args[0] if args else None)
            cls = type(model) if model is not None else None
            if cls is not None and (
                cls.__name__ == "MultiModalityCausalLM"
                or str(getattr(cls, "__module__", "")).endswith("modeling_vlm")
            ):
                _apply_multimodality_peft_methods(cls)
            return _orig_causal_init(self, *args, **kwargs)

        peft_model.PeftModelForCausalLM.__init__ = _causal_init  # type: ignore[method-assign]
        peft_model._lungpathgpt_peft_init_patched = True  # type: ignore[attr-defined]

    _ensure_peft_causal_init_patch()

    # peft may not be importable yet; also watch for its first import.
    if not any(getattr(f, "_lungpathgpt_peft_finder", False) for f in sys.meta_path):

        class _PeftInitFinder(importlib.abc.MetaPathFinder):
            _lungpathgpt_peft_finder = True

            def find_spec(self, fullname, path, target=None):  # type: ignore[no-untyped-def]
                if fullname != "peft.peft_model":
                    return None
                for finder in sys.meta_path:
                    if finder is self:
                        continue
                    try:
                        spec = finder.find_spec(fullname, path, target)  # type: ignore[union-attr]
                    except Exception:
                        continue
                    if spec is None or spec.loader is None:
                        continue
                    orig_loader = spec.loader

                    class _Loader:
                        def create_module(self, spec):  # type: ignore[no-untyped-def]
                            create = getattr(orig_loader, "create_module", None)
                            return create(spec) if callable(create) else None

                        def exec_module(self, module):  # type: ignore[no-untyped-def]
                            orig_loader.exec_module(module)
                            _ensure_peft_causal_init_patch()

                    spec.loader = _Loader()  # type: ignore[assignment]
                    return spec
                return None

        sys.meta_path.insert(0, _PeftInitFinder())


_patch_deepseek_vl1_peft_compat()


def _patch_skip_nonfinite_eval_loss() -> None:
    """Replace non-finite eval losses with zeros instead of ``None``.

    Returning ``None`` on only some DDP ranks breaks loss gather and can hang
    near the end of Val (e.g. stuck at 45/48). Zeros keep collective shapes
    aligned; early stopping should still use ``token_acc`` for LLaVA.
    """
    try:
        import inspect

        import torch
        from transformers.trainer import Trainer
    except Exception:
        return

    if getattr(Trainer, "_lungpathgpt_skip_nan_eval_loss", False):
        return

    orig = Trainer.prediction_step

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None, **kwargs):  # type: ignore[no-untyped-def]
        bound = {"model": model, "inputs": inputs, "prediction_loss_only": prediction_loss_only}
        if "ignore_keys" in inspect.signature(orig).parameters:
            bound["ignore_keys"] = ignore_keys
        bound.update(kwargs)
        loss, logits, labels = orig(self, **bound)
        # Only sanitize during eval; training should keep GradScaler behavior.
        if (not model.training) and loss is not None and torch.is_tensor(loss) and (not torch.isfinite(loss).all()):
            loss = torch.zeros((), device=loss.device, dtype=torch.float32)
        return loss, logits, labels

    Trainer.prediction_step = prediction_step  # type: ignore[method-assign]
    Trainer._lungpathgpt_skip_nan_eval_loss = True  # type: ignore[attr-defined]


def _register_awdpo_trainer() -> None:
    """Register the Eq. S14 direct-weighting trainer for ms-swift DPO runs."""
    try:
        import sys
        from pathlib import Path

        root = Path(__file__).resolve().parent
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        from swift.trainers.trainer_factory import TrainerFactory

        # Register by module path only; the trainer is imported lazily by
        # ms-swift so sitecustomize stays lightweight and robust.
        TrainerFactory.TRAINER_MAPPING["dpo"] = "aw_dpo.custom_trainer.AWDPOTrainer"
        print("[sitecustomize] registered AWDPOTrainer for direct Eq. S14 pair weighting", flush=True)
    except Exception as exc:  # pragma: no cover - env dependent
        print(f"[sitecustomize] AWDPOTrainer registration skipped: {exc}", flush=True)


_register_awdpo_trainer()
