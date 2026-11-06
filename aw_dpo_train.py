#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""AW-DPO ms-swift entry: same CLI surface as dpo_train.py plus AW-DPO knobs.

REAL training loop (not a template printer):

  field_weights = normalize_mean_one(priors)
  for t in range(num_train_epochs):
      pair_weights = dataset-normalized mean discrepant-field weight  (spec 5)
      epoch_jsonl = all pairs, each annotated with its pair weight (Eq. S14)
      one `swift rlhf --num_train_epochs 1` run resumed from last checkpoint
      detached field losses accumulated in the ordinary training forward
        passes and exported as aw_field_losses.json (spec 7)
      update field weights: w_raw = clip(w*[1+alpha*(d-1)]), mean-one (spec 8)
      save aw_state/aw_dpo_epoch{N}.json (spec 11)

Resume keeps the checkpoint's dynamic weights; priors are never re-applied.

  --aw_prior_json ........ JSON {field: prior} (default: spec section 4 priors)
  --aw_field_order ....... comma list (default: the five spec fields)
  --aw_alpha ............. epoch update rate, 0 < alpha <= 1 (default 0.5)
  --aw_clip_min/max ...... raw-weight clip (default 0.3 / 1.5)
  --aw_resume_weights .... aw_dpo_epochN.json to resume dynamic weights from
  --aw_probe_max_samples . fallback probe cap if in-forward export is missing
  --aw_probe_device ...... fallback probe device, e.g. cuda / cuda:1
  --aw_weighting ......... direct (default, Eq. S14) or legacy resample
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from dpo_train import DPOTrainConfig, DPOTrainPipeline

from aw_dpo import epoch_runner
from aw_dpo.config import (
    AWDPOConfig,
    DEFAULT_FIELD_ORDER,
    DEFAULT_PRIORS,
    init_field_weights,
)
from aw_dpo.weights import update_field_weights


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="AW-DPO via ms-swift (extends dpo_train.py flags)")
    p.add_argument("--workspace_root", type=str, default=".")
    p.add_argument("--model_path", type=str, required=True)
    p.add_argument("--adapters_path", type=str, required=True)
    p.add_argument("--ref_adapters_path", type=str, default="")
    p.add_argument("--train_dataset", type=str, required=True)
    p.add_argument("--val_dataset", type=str, default="")
    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument("--model_type", type=str, default="llava1_6_mistral_hf")
    p.add_argument("--torch_dtype", type=str, default="bfloat16")
    p.add_argument("--num_train_epochs", type=int, default=3)
    p.add_argument("--learning_rate", type=float, default=1e-5)
    p.add_argument("--lora_rank", type=int, default=8)
    p.add_argument("--lora_alpha", type=int, default=16)
    p.add_argument("--per_device_train_batch_size", type=int, default=1)
    p.add_argument("--per_device_eval_batch_size", type=int, default=1)
    p.add_argument("--gradient_accumulation_steps", type=int, default=8)
    p.add_argument("--eval_steps", type=int, default=10)
    p.add_argument("--save_steps", type=int, default=10)
    p.add_argument("--early_stop_interval", type=int, default=10)
    p.add_argument("--max_length", type=int, default=8192)
    p.add_argument("--warmup_ratio", type=float, default=0.05)
    p.add_argument("--truncation_strategy", type=str, default="right")
    p.add_argument("--dataloader_num_workers", type=int, default=None)
    p.add_argument("--dataset_num_proc", type=int, default=None)
    p.add_argument("--deepspeed", type=str, default="")
    p.add_argument("--cuda_devices", type=str, default="0")
    p.add_argument("--nproc_per_node", type=int, default=1)
    p.add_argument("--beta", type=float, default=0.1)
    p.add_argument("--rpo_alpha", type=float, default=0.0)
    p.add_argument("--loss_type", type=str, default="sigmoid")
    p.add_argument("--seed", type=int, default=42)
    # ---- AW-DPO knobs ----
    p.add_argument("--aw_prior_json", type=str, default="",
                   help="JSON file or inline JSON {field: prior}")
    p.add_argument("--aw_field_order", type=str, default=",".join(DEFAULT_FIELD_ORDER))
    p.add_argument("--aw_alpha", type=float, default=0.5)
    p.add_argument("--aw_clip_min", type=float, default=0.3)
    p.add_argument("--aw_clip_max", type=float, default=1.5)
    p.add_argument("--aw_resume_weights", type=str, default="",
                   help="aw_dpo_epochN.json to resume dynamic weights from")
    p.add_argument("--aw_probe_max_samples", type=int, default=0,
                   help="fallback probe sample count when in-forward field losses are missing; "
                        "0 = all training pairs")
    p.add_argument("--aw_probe_device", type=str, default="cuda")
    p.add_argument("--aw_probe_strict", action="store_true",
                   help="abort if the field-loss probe cannot run (recommended for "
                        "runs intended to demonstrate adaptive weighting)")
    p.add_argument("--aw_weighting", type=str, default="direct",
                   choices=["direct", "resample"],
                   help="direct: Eq. S14 per-pair loss weighting (paper); "
                        "resample: legacy weighted-resampling approximation")
    return p.parse_args()


def load_priors(prior_arg: str, field_order: list[str]) -> dict[str, float]:
    if not prior_arg:
        return {f: float(DEFAULT_PRIORS[f]) for f in field_order}
    p = Path(prior_arg)
    data = json.loads(p.read_text(encoding="utf-8")) if p.exists() else json.loads(prior_arg)
    return {f: float(data[f]) for f in field_order}


def read_samples(path: Path) -> list[dict]:
    out = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def main() -> None:
    args = parse_args()
    workspace_root = Path(args.workspace_root).resolve()
    field_order = [f.strip() for f in str(args.aw_field_order).split(",") if f.strip()]
    priors = load_priors(args.aw_prior_json, field_order)
    cfg = AWDPOConfig(field_order=field_order, priors=priors,
                      alpha=args.aw_alpha, beta=args.beta,
                      clip_min=args.aw_clip_min, clip_max=args.aw_clip_max)

    output_root = Path(args.output_dir).resolve()
    aw_state_dir = output_root / "aw_state"
    aw_state_dir.mkdir(parents=True, exist_ok=True)

    start_epoch = 0
    if args.aw_resume_weights:
        ckpt = json.loads(Path(args.aw_resume_weights).read_text(encoding="utf-8"))
        field_weights = {f: float(ckpt["field_weights"][f]) for f in field_order}
        start_epoch = int(ckpt.get("epoch", 0))
        resume_adapter = ckpt.get("latest_checkpoint") or ckpt.get("policy_adapter")
        print(f"[AW-DPO] resumed dynamic weights from {args.aw_resume_weights} "
              f"(epoch={start_epoch}; priors NOT re-applied)")
    else:
        field_weights = init_field_weights(priors, field_order)
        resume_adapter = None
    print("[AW-DPO] field_order=" + ",".join(field_order), flush=True)
    print("[AW-DPO] weights=" + json.dumps({k: round(v, 4) for k, v in field_weights.items()},
                                           ensure_ascii=False), flush=True)
    print("[AW-DPO] alpha=%s beta=%s clip=[%s,%s] epochs=%d start=%d weighting=%s" % (
        cfg.alpha, cfg.beta, cfg.clip_min, cfg.clip_max,
        args.num_train_epochs, start_epoch, args.aw_weighting), flush=True)

    train_path = Path(args.train_dataset)
    samples = read_samples(train_path)
    if not samples:
        raise ValueError(f"train_dataset is empty: {train_path}")
    disc_sets = [set(s.get("discrepancy_fields") or []) for s in samples]
    if any(not d for d in disc_sets):
        bad = sum(1 for d in disc_sets if not d)
        raise ValueError(f"{bad} samples have empty discrepancy_fields; rebuild the AW-DPO dataset")

    pipeline = DPOTrainPipeline(workspace_root)
    from dpo_train import DPOTrainConfig as _Base

    dl_workers = args.dataloader_num_workers if args.dataloader_num_workers is not None else (0 if sys.platform == "win32" else 4)
    ds_proc = args.dataset_num_proc if args.dataset_num_proc is not None else (1 if sys.platform == "win32" else 4)
    base = _Base(
        model_path=Path(args.model_path),
        train_dataset=train_path,
        val_dataset=Path(args.val_dataset) if args.val_dataset else train_path,
        output_dir=output_root,
        adapters_path=Path(resume_adapter or args.adapters_path),
        ref_adapters_path=Path(args.ref_adapters_path) if args.ref_adapters_path else None,
        model_type=args.model_type,
        torch_dtype=args.torch_dtype,
        num_train_epochs=1,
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
        extra_args=["--metric_for_best_model", "loss", "--greater_is_better", "false"],
    )

    log_file = output_root / "aw_dpo_run.log"
    history_path = aw_state_dir / "aw_dpo_history.json"
    history: list[dict] = []
    end_epoch = start_epoch + int(args.num_train_epochs)
    current_adapter = str(Path(resume_adapter or args.adapters_path).resolve())

    for epoch in range(start_epoch, end_epoch):
        plan = epoch_runner.build_epoch_plan(epoch, disc_sets, field_weights)
        plan_path = aw_state_dir / f"pair_weights_epoch{epoch}.json"
        plan_path.write_text(json.dumps(plan.to_json(), ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[AW-DPO] epoch={epoch} pair_w mean=1.0 "
              f"min={plan.pair_weight_stats['min']:.3f} max={plan.pair_weight_stats['max']:.3f} "
              f"p50={plan.pair_weight_stats.get('p50', float('nan')):.3f}", flush=True)

        indices = list(range(len(samples)))
        epoch_data = aw_state_dir / f"epoch{epoch}_train.jsonl"
        if args.aw_weighting == "resample":
            indices = epoch_runner.resample_by_pair_weight(plan.pair_weights, epoch, args.seed)
            epoch_runner.write_epoch_dataset(samples, indices, epoch_data)
        else:
            epoch_runner.write_epoch_dataset(samples, indices, epoch_data, pair_weights=plan.pair_weights)

        if args.aw_weighting == "sidecar":
            print(f"[AW-DPO] sidecar mode: exported {plan_path} and {epoch_data}; no training launched",
                  flush=True)
            continue

        epoch_out = output_root / f"epoch{epoch}"
        cmd, epoch_cfg, _ = epoch_runner.swift_dpo_epoch_command(
            pipeline, base, epoch_data, args.val_dataset or None, epoch_out, plan_path)
        print(f"[AW-DPO] launching epoch {epoch}: swift rlhf (1 epoch, resume {current_adapter})",
              flush=True)
        epoch_runner.run_swift_epoch(
            pipeline, cmd, epoch_cfg, log_file,
            env_extra={
                "AW_DPO_FIELD_ORDER": ",".join(field_order),
                "AW_DPO_INFORWARD": "1",
            },
        )
        ckpt = epoch_runner.latest_checkpoint(epoch_out)
        if ckpt is None:
            raise RuntimeError(f"no checkpoint found under {epoch_out} after epoch {epoch}")
        policy_adapter = str(ckpt.resolve())
        print(f"[AW-DPO] epoch {epoch} done; policy checkpoint: {policy_adapter}", flush=True)

        inforward = epoch_runner.read_inforward_field_losses(epoch_out)
        if inforward is not None and inforward.ok:
            print(f"[AW-DPO] in-forward field losses: counts={inforward.counts}; "
                  f"problems={inforward.problems}", flush=True)
            probe = inforward
        else:
            reason = inforward.status if inforward is not None else "missing"
            print(f"[AW-DPO] in-forward field losses unavailable ({reason}); "
                  f"falling back to probe over {len(samples)} pairs...", flush=True)
            probe = epoch_runner.probe_field_losses(
                samples, field_order, str(Path(args.model_path).resolve()),
                policy_adapter, str(Path(args.ref_adapters_path or args.adapters_path).resolve()),
                beta=cfg.beta, max_samples=args.aw_probe_max_samples,
                device=args.aw_probe_device, torch_dtype=args.torch_dtype, seed=args.seed)
            print(f"[AW-DPO] probe status: {probe.status}; counts={probe.counts}; "
                  f"problems={probe.problems}", flush=True)

        if probe.ok:
            new_w, raw_w, diff = update_field_weights(
                field_weights, probe.mean_losses, field_order,
                priors=priors,
                alpha=cfg.alpha, clip_min=cfg.clip_min,
                clip_max=cfg.clip_max, eps=cfg.eps)
        else:
            # Spec section 9: no valid field signal -> d_i = 1, raw unchanged.
            print("[AW-DPO] WARNING: field-loss probe failed, so field weights "
                  "CANNOT adapt this epoch (d_i = 1 fallback).", flush=True)
            if args.aw_probe_strict:
                raise RuntimeError(
                    f"AW-DPO probe failed and --aw_probe_strict is set: {probe.status}"
                )
            new_w, raw_w, diff = update_field_weights(
                field_weights, {f: float("nan") for f in field_order}, field_order,
                priors=priors,
                alpha=cfg.alpha, clip_min=cfg.clip_min,
                clip_max=cfg.clip_max, eps=cfg.eps)
            print("[AW-DPO] probe degraded; keeping field weights (d_i=1 fallback)", flush=True)

        log_entry = {
            "epoch": epoch + 1,
            "old_weights": dict(field_weights),
            "raw_weights": raw_w,
            "new_weights": new_w,
            "difficulty": diff,
            "mean_field_losses": probe.mean_losses,
            "valid_counts": probe.counts,
            "probe_status": probe.status,
            "probe_problems": probe.problems,
            "field_loss_source": probe.source,
            "pair_weight_stats": plan.pair_weight_stats,
            "policy_adapter": policy_adapter,
            "latest_checkpoint": policy_adapter,
        }
        history.append(log_entry)
        ckpt_path = aw_state_dir / f"aw_dpo_epoch{epoch + 1}.json"
        ckpt_path.write_text(json.dumps({
            "epoch": epoch + 1,
            "field_weights": new_w,
            "field_order": field_order,
            "priors": priors,
            "alpha": cfg.alpha,
            "beta": cfg.beta,
            "clip_min": cfg.clip_min,
            "clip_max": cfg.clip_max,
            "latest_checkpoint": policy_adapter,
            "policy_adapter": policy_adapter,
            "log": log_entry,
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        history_path.write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
        print("[AW-DPO] epoch=%d new_weights=%s" % (
            epoch + 1, json.dumps({k: round(v, 4) for k, v in new_w.items()},
                                  ensure_ascii=False)), flush=True)

        field_weights = new_w
        current_adapter = policy_adapter
        base.adapters_path = Path(policy_adapter)

    print(json.dumps({"epochs_done": len(history),
                      "final_weights": field_weights,
                      "history": str(history_path)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
