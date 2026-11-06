#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""AW-DPO epoch runner: real training loop around the ms-swift DPO binary.

Spec sections 5-11. The trainer is an external `swift rlhf` process which
cannot take per-sample losses, so AW-DPO is realised as an epoch loop with
three mechanisms:

1. pair weighting (spec 5-6): multinomial resampling of the fixed set P with
   probabilities proportional to the normalized pair weights, so the epoch's
   expected objective is sum_n w_n * L_n^seq. Weighted sampling replaces the
   unavailable per-sample loss scaling; epoch size stays |P|.
2. one DPO epoch = one `swift rlhf --num_train_epochs 1` call, standard DPO
   maths untouched, resumed from the previous epoch checkpoint.
3. field losses (spec 7) are detached and never added to training_loss. They
   are accumulated from the ordinary AW-DPO training forward passes by
   `AWDPOTrainer` and exported at epoch end as `aw_field_losses.json`. The
   epoch-end probe is retained only as a fallback if that export is missing.
   If no valid field signal is available, all d_i fall back to 1 and field
   weights stay unchanged (spec section 9).
"""
from __future__ import annotations

import json
import math
import random
import subprocess
from dataclasses import dataclass, field as dc_field
from pathlib import Path

from aw_dpo.weights import (
    compute_pair_weights,
    describe_pair_weights,
    normalize_pair_weights,
)


@dataclass
class EpochPlan:
    epoch: int
    pair_weights: list[float]
    pair_weight_stats: dict
    field_weights: dict[str, float]

    def to_json(self) -> dict:
        return {
            "epoch": self.epoch,
            "field_weights": self.field_weights,
            "pair_weights": self.pair_weights,
            "pair_weight_stats": self.pair_weight_stats,
        }


@dataclass
class ProbeResult:
    mean_losses: dict[str, float] = dc_field(default_factory=dict)
    counts: dict[str, int] = dc_field(default_factory=dict)
    problems: dict[str, int] = dc_field(default_factory=dict)
    status: str = "not_run"
    source: str = "probe"

    @property
    def ok(self) -> bool:
        return self.status == "ok" and any(v > 0 for v in self.counts.values())


def build_epoch_plan(
    epoch: int,
    discrepancy_sets: list[set[str]],
    field_weights: dict[str, float],
) -> EpochPlan:
    """Spec 5: W_n = mean(w_i for i in F_n), normalized over all of P."""
    raw = compute_pair_weights(discrepancy_sets, field_weights)
    norm = normalize_pair_weights(raw)
    return EpochPlan(
        epoch=epoch,
        pair_weights=norm,
        pair_weight_stats=describe_pair_weights(norm),
        field_weights=dict(field_weights),
    )


def resample_by_pair_weight(
    pair_weights: list[float],
    epoch: int,
    seed: int,
) -> list[int]:
    """Indices of one epoch's resampled P, sized |P|, weighted by w_n.

    Deterministic in (seed, epoch) so reruns and resume reproduce the data.
    """
    n = len(pair_weights)
    if n == 0:
        return []
    total = sum(pair_weights)
    if total <= 0:
        raise ValueError("sum of pair weights must be positive")
    probs = [w / total for w in pair_weights]
    rng = random.Random(f"{seed}:{epoch}")
    return rng.choices(range(n), weights=probs, k=n)


def write_epoch_dataset(samples: list[dict], indices: list[int], path: Path, pair_weights: list[float] | None = None) -> None:
    """Write the epoch jsonl (ms-swift reads messages/rejected_response).

    When pair_weights is provided, each emitted sample is annotated with
    ``margin`` carrying its Eq. S14 pair weight. The custom AWDPOTrainer
    converts this field into the per-sample loss multiplier.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for pos, idx in enumerate(indices):
            record = dict(samples[idx])
            if pair_weights is not None:
                record["margin"] = float(pair_weights[idx])
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def swift_dpo_epoch_command(
    pipeline,
    base_config,
    train_dataset: Path,
    val_dataset: Path | None,
    output_dir: Path,
    epoch_plan_path: Path,
):
    """One single-epoch `swift rlhf` command, reusing all standard DPO flags."""
    cfg = base_config.__class__(**{**base_config.__dict__})
    cfg.train_dataset = Path(train_dataset)
    cfg.val_dataset = Path(val_dataset) if val_dataset else Path(train_dataset)
    cfg.output_dir = Path(output_dir)
    cfg.num_train_epochs = 1
    extra = list(base_config.extra_args or [])
    # DPO eval_loss can become NaN when one completion has zero valid tokens
    # after truncation; reward margin remains finite and is valid for model
    # selection (larger is better).
    metric_args = [
        "--metric_for_best_model",
        "eval_rewards/margins",
        "--greater_is_better",
        "true",
    ]
    extra = [x for x in extra if x not in {
        "--metric_for_best_model", "loss", "eval_rewards/margins",
        "--greater_is_better", "true", "false",
    }]
    extra.extend(metric_args)
    cfg.extra_args = extra
    # Path is handed to the (optionally patched) trainer via the environment.
    return pipeline.build_command(cfg), cfg, extra


def run_swift_epoch(
    pipeline,
    command: list[str],
    config,
    log_file: Path,
    env_extra: dict[str, str] | None = None,
) -> int:
    """Run one epoch synchronously, appending output to the launcher log."""
    env = pipeline.build_env(config)
    if env_extra:
        env.update(env_extra)
    log_file.parent.mkdir(parents=True, exist_ok=True)
    with log_file.open("a", encoding="utf-8") as fh:
        fh.write("\n[AW-DPO] $ " + " ".join(command) + "\n")
        fh.flush()
        proc = subprocess.run(
            command,
            cwd=str(pipeline.workspace_root),
            env=env,
            text=True,
            encoding="utf-8",
            errors="replace",
            stdout=fh,
            stderr=subprocess.STDOUT,
        )
    if proc.returncode != 0:
        raise RuntimeError(
            f"swift rlhf DPO epoch failed with return code {proc.returncode}; see {log_file}"
        )
    return proc.returncode


def latest_checkpoint(output_dir: Path) -> Path | None:
    def key(p: Path) -> int:
        tail = p.name.split("-")[-1]
        return int(tail) if tail.isdigit() else -1

    cks = [p for p in Path(output_dir).glob("**/checkpoint-*") if p.is_dir()]
    return max(cks, key=key) if cks else None


def read_inforward_field_losses(output_dir: Path) -> ProbeResult | None:
    """Read detached field losses exported by AWDPOTrainer at train end."""
    path = Path(output_dir) / "aw_field_losses.json"
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        return ProbeResult(status=f"in-forward read failed: {type(exc).__name__}: {exc}")

    raw_losses = payload.get("mean_losses") or {}
    mean_losses: dict[str, float] = {}
    for name, value in raw_losses.items():
        try:
            mean_losses[name] = float(value)
        except (TypeError, ValueError):
            mean_losses[name] = math.nan

    counts = {k: int(v) for k, v in (payload.get("counts") or {}).items()}
    problems = {k: int(v) for k, v in (payload.get("problems") or {}).items()}
    status = str(payload.get("status") or "unknown")
    res = ProbeResult(mean_losses=mean_losses, counts=counts, problems=problems, status=status,
                      source=str(payload.get("source") or "in_forward"))
    return res


# --------------------------------------------------------------------------
# Epoch-end detached field-loss probe (spec section 7)
# --------------------------------------------------------------------------
def _completion_logp_row(logits_row: "object", ids: list[int], prompt_len: int) -> "object":
    """Per-token logp of the completion span from raw logits (no grad)."""
    import torch

    ids_t = torch.tensor(ids, device=logits_row.device)
    logp = torch.log_softmax(logits_row.float(), dim=-1)
    # token j is predicted by row j-1; completion tokens are j >= prompt_len
    rows = logp[prompt_len - 1: -1]
    targets = ids_t[prompt_len:]
    return rows.gather(1, targets.unsqueeze(1)).squeeze(1)


def _field_masks_for_completion(
    full_text: str,
    parsed_fields: dict[str, str],
    field_order: list[str],
    tokenizer,
    prompt_len: int,
) -> dict[str, list[int]]:
    """0/1 masks over the completion logp rows for each field's tokens."""
    enc = tokenizer(full_text, add_special_tokens=False, return_offsets_mapping=True)
    offsets = list(enc["offset_mapping"])
    n_rows = max(len(offsets) - prompt_len, 0)
    masks: dict[str, list[int]] = {}
    for name in field_order:
        mask = [0] * n_rows
        value = (parsed_fields.get(name) or "").strip()
        if value and n_rows:
            prefix = f"{name}: "
            start = full_text.find(prefix + value)
            if start != -1:
                # Eq. S3: exclude the field label and separator; score only the
                # value tokens.
                start = start + len(prefix)
                end = start + len(value)
                for tok_j in range(prompt_len, len(offsets)):
                    tok_s, tok_e = offsets[tok_j]
                    if tok_e <= start or tok_s >= end:
                        continue
                    k = tok_j - prompt_len
                    if 0 <= k < n_rows:
                        mask[k] = 1
        masks[name] = mask
    return masks


def probe_field_losses(
    samples: list[dict],
    field_order: list[str],
    model_path: str,
    policy_adapter: str,
    ref_adapter: str,
    beta: float,
    max_samples: int = 0,
    device: str = "cuda",
    torch_dtype: str = "bfloat16",
    seed: int = 42,
) -> ProbeResult:
    """Detached, unweighted per-field DPO losses for one epoch checkpoint.

    Only i in F_n contributes. Any failure degrades to an empty result so the
    caller keeps d_i = 1 (spec section 9) instead of crashing training.
    """
    res = ProbeResult(problems={"nan_inf": 0, "empty_mask": 0, "unlocatable": 0, "missing_image": 0})
    try:
        import torch  # noqa: F401
        from peft import PeftModel  # noqa: F401
        from transformers import AutoProcessor  # noqa: F401
    except Exception as exc:  # pragma: no cover - env dependent
        res.status = f"probe disabled: {type(exc).__name__}: {exc}"
        return res

    use = list(samples)
    if max_samples and 0 < max_samples < len(use):
        use = random.Random(seed).sample(use, max_samples)
    if not use:
        res.status = "probe skipped: no samples"
        return res

    try:
        processor = AutoProcessor.from_pretrained(model_path)
        tokenizer = processor.tokenizer
        model = _load_two_adapter_model(model_path, policy_adapter, ref_adapter, torch_dtype)
    except Exception as exc:  # pragma: no cover - env dependent
        res.status = f"probe load failed: {type(exc).__name__}: {exc}"
        return res

    sums = {f: 0.0 for f in field_order}
    counts = {f: 0 for f in field_order}
    try:
        model.eval()
        for s in use:
            try:
                one = _field_loss_one(model, processor, tokenizer, s, field_order, beta, device)
            except Exception:
                res.problems["unlocatable"] += 1
                continue
            if one is None:
                res.problems["missing_image"] += 1
                continue
            losses, mask_fail, nan_inf, empty_mask = one
            res.problems["unlocatable"] += mask_fail
            res.problems["nan_inf"] += nan_inf
            res.problems["empty_mask"] += empty_mask
            for f in field_order:
                v = losses.get(f, math.nan)
                if f in s.get("discrepancy_fields", []) and not math.isnan(v):
                    sums[f] += float(v)
                    counts[f] += 1
    finally:
        del model
        try:
            import torch

            torch.cuda.empty_cache()
        except Exception:
            pass

    res.mean_losses = {f: (sums[f] / counts[f] if counts[f] > 0 else math.nan) for f in field_order}
    res.counts = counts
    res.status = "ok"
    return res


def _resolve_model_classes() -> list:
    """Model classes to try, in order, across transformers versions.

    `AutoModelForVision2Seq` was removed in newer transformers releases
    (renamed to AutoModelForImageTextToText); importing it unconditionally
    made the field-loss probe fail on every epoch, which silently disabled
    the adaptive weight update.
    """
    import transformers

    names = [
        "AutoModelForVision2Seq",
        "AutoModelForImageTextToText",
        "LlavaForConditionalGeneration",
        "Qwen2VLForConditionalGeneration",
        "AutoModelForCausalLM",
    ]
    classes = []
    for name in names:
        cls = getattr(transformers, name, None)
        if cls is not None and cls not in classes:
            classes.append(cls)
    if not classes:
        raise RuntimeError("no usable auto model class found in transformers")
    return classes


def _load_two_adapter_model(model_path: str, policy_adapter: str, ref_adapter: str, torch_dtype: str):
    """One base model + two named PEFT adapters (policy/ref) to save VRAM."""
    import torch
    from peft import PeftModel

    dtype = getattr(torch, torch_dtype, torch.bfloat16)
    loaders = _resolve_model_classes()
    last_exc: Exception | None = None
    base = None
    for loader in loaders:
        try:
            base = loader.from_pretrained(model_path, torch_dtype=dtype, device_map="auto")
            break
        except Exception as exc:  # pragma: no cover - env dependent
            last_exc = exc
    if base is None:
        raise RuntimeError(f"cannot load base model: {last_exc}")
    model = PeftModel.from_pretrained(base, policy_adapter, adapter_name="policy")
    model.load_adapter(str(ref_adapter), adapter_name="ref")
    return model


def _field_loss_one(model, processor, tokenizer, sample, field_order, beta, device):
    """(field_losses, mask_failures, nan_inf, empty_mask) for one preference pair."""
    import torch

    from aw_dpo.losses import field_dpo_losses

    images = [p for p in (sample.get("images") or []) if Path(p).exists()]
    if not images:
        return None

    prompt = sample["messages"][0]["content"]
    chosen = sample["messages"][1]["content"]
    rejected = sample["rejected_response"]
    prompt_len = len(tokenizer(prompt, add_special_tokens=False)["input_ids"])

    def logp_rows(text: str, adapter: str):
        full = f"{prompt}\n{text}"
        enc = processor(images=images, text=full, return_tensors="pt")
        enc = {k: (v.to(model.device) if hasattr(v, "to") else v) for k, v in enc.items()}
        model.set_adapter(adapter)
        with torch.no_grad():
            out = model(**enc)
        ids = enc["input_ids"][0].tolist()
        row = _completion_logp_row(out.logits[0], ids, prompt_len)
        return full, row, len(ids)

    def masks_for(full: str, parsed) -> dict[str, list[int]]:
        return _field_masks_for_completion(full, parsed, field_order, tokenizer, prompt_len)

    full_c, pc, _ = logp_rows(chosen, "policy")
    full_r, pr, _ = logp_rows(rejected, "policy")
    _, rc, _ = logp_rows(chosen, "ref")
    _, rr, _ = logp_rows(rejected, "ref")

    masks_c = masks_for(full_c, sample.get("chosen_fields") or {})
    masks_r = masks_for(full_r, sample.get("rejected_fields") or {})

    def pad(row, masks: dict[str, list[int]]):
        n = int(row.shape[0])
        out = {}
        for f in field_order:
            m = torch.zeros(n, dtype=torch.float32, device=row.device)
            for k, flag in enumerate(masks[f][:n]):
                m[k] = float(flag)
            out[f] = m.unsqueeze(0)
        return out

    mask_fail = sum(
        1
        for f in field_order
        if (sample.get("chosen_fields") or {}).get(f, "").strip() and not any(masks_c[f])
    )
    empty_mask = mask_fail

    fld = field_dpo_losses(
        pc.unsqueeze(0), pr.unsqueeze(0), rc.unsqueeze(0), rr.unsqueeze(0),
        pad(pc, masks_c), pad(pr, masks_r),
        [list(sample.get("discrepancy_fields") or [])], beta=beta,
    )
    losses = {f: float(fld[f][0].detach().cpu()) for f in field_order}
    nan_inf = sum(1 for v in losses.values() if math.isnan(v))
    return losses, mask_fail, nan_inf, empty_mask
