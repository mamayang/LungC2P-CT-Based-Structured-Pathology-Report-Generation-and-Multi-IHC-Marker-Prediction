#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""AW-DPO training loop (spec sections 6-11).

Pure-PyTorch reference implementation of the AW-DPO loop. It does NOT depend
on ms-swift internals: plug in any policy/reference model pair that exposes

    get_completion_logps(model, batch) -> (chosen_logps, rejected_logps,
                                           token_logps_dict, field_masks)

where token_logps_dict holds per-token log-probs for the completion span and
field_masks holds per-field 0/1 masks from aw_dpo.masks.build_field_masks.

Loop (spec section 10):
  field_weights = normalize_mean_one(priors)
  for epoch:
      pair_weights = dataset-normalized mean discrepant-field weight
      for batch:
          sequence_loss = standard DPO, reduction none
          training_loss = (pair_weights * sequence_loss).mean(); step
          field_losses = detached, unweighted field DPO; accumulate
      update field weights from epoch mean field losses; save checkpoint
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import torch

from aw_dpo.config import AWDPOConfig, init_field_weights
from aw_dpo.losses import (
    dpo_sequence_losses,
    field_dpo_losses,
    nanmean_per_field,
    weighted_training_loss,
)
from aw_dpo.weights import (
    compute_pair_weights,
    describe_pair_weights,
    normalize_pair_weights,
    update_field_weights,
)


@dataclass
class AWDPOTrainState:
    field_weights: dict[str, float]
    epoch: int = 0


BatchFn = Callable[[dict], tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
    dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, torch.Tensor],
    dict[str, torch.Tensor], list[list[str]], torch.Tensor,
]]
"""Returns (pol_c, pol_r, ref_c, ref_r, pol_tok, ref_tok, chosen_masks,
rejected_masks, discrepancy_lists, pair_weight_row). pol_tok/ref_tok hold
'chosen'/'rejected' per-token logp tensors of shape [B, L]."""


def run_epoch(
    batches: list[dict],
    batch_fn: BatchFn,
    optimizer: torch.optim.Optimizer,
    field_weights: dict[str, float],
    pair_weight_by_index: list[float],
    config: AWDPOConfig,
    log: dict,
    device: torch.device | None = None,
) -> tuple[dict[str, float], dict[str, int], dict]:
    """One epoch: weighted sequence updates + detached field accumulation."""
    field_order = config.field_order
    loss_sum = {f: 0.0 for f in field_order}
    loss_count = {f: 0 for f in field_order}
    train_loss_total = 0.0
    n_batches = 0
    for batch in batches:
        (pol_c, pol_r, ref_c, ref_r, pol_tok, ref_tok,
         chosen_masks, rejected_masks, discrepancy, pw_row) = batch_fn(batch)
        seq_loss = dpo_sequence_losses(pol_c, pol_r, ref_c, ref_r, beta=config.beta)
        assert pw_row.requires_grad is False, "pair weights must be constants"
        training_loss = weighted_training_loss(seq_loss, pw_row)
        optimizer.zero_grad()
        training_loss.backward()
        optimizer.step()

        with torch.no_grad():
            fld = field_dpo_losses(
                pol_tok["chosen"], pol_tok["rejected"],
                ref_tok["chosen"], ref_tok["rejected"],
                chosen_masks, rejected_masks, discrepancy, beta=config.beta,
            )
            assert training_loss.grad_fn is not None
            for f in field_order:
                vals = fld[f].detach().cpu().tolist()
                for v, disc in zip(vals, discrepancy):
                    if f in disc and v is not None and not math.isnan(v):
                        loss_sum[f] += float(v)
                        loss_count[f] += 1
        train_loss_total += float(training_loss.detach().cpu())
        n_batches += 1
    mean_losses = nanmean_per_field(loss_sum, loss_count, field_order)
    log["train_loss_mean"] = train_loss_total / max(n_batches, 1)
    return mean_losses, loss_count, log


def train_aw_dpo(
    batches_per_epoch: list[list[dict]],
    batch_fn: BatchFn,
    optimizer: torch.optim.Optimizer,
    discrepancy_sets: list[set[str]],
    config: AWDPOConfig,
    output_dir: Path,
    resume_state: AWDPOTrainState | None = None,
    extra: dict | None = None,
) -> AWDPOTrainState:
    """Full AW-DPO loop with checkpointing of dynamic field weights."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    state = resume_state or AWDPOTrainState(field_weights=init_field_weights(config.priors, config.field_order))
    history: list[dict] = []
    for epoch in range(state.epoch, state.epoch + len(batches_per_epoch)):
        raw_pw = compute_pair_weights(discrepancy_sets, state.field_weights)
        norm_pw = normalize_pair_weights(raw_pw)  # dataset-level, mean 1
        pw_stats = describe_pair_weights(norm_pw)
        batches = batches_per_epoch[epoch - state.epoch]
        log: dict = {"epoch": epoch, "pair_weight_stats": pw_stats}
        mean_losses, counts, log = run_epoch(
            batches, batch_fn, optimizer, state.field_weights, norm_pw, config, log
        )
        new_w, raw_w, diff = update_field_weights(
            state.field_weights, mean_losses, config.field_order,
            priors=config.priors,
            alpha=config.alpha, clip_min=config.clip_min,
            clip_max=config.clip_max, eps=config.eps,
        )
        log.update({
            "mean_field_losses": mean_losses,
            "valid_counts": counts,
            "difficulty": diff,
            "old_weights": dict(state.field_weights),
            "raw_weights": raw_w,
            "new_weights": new_w,
        })
        history.append(log)
        state = AWDPOTrainState(field_weights=new_w, epoch=epoch + 1)
        ckpt = {
            "epoch": state.epoch,
            "field_weights": state.field_weights,
            "field_order": config.field_order,
            "priors": config.priors,
            "alpha": config.alpha,
            "beta": config.beta,
            "clip_min": config.clip_min,
            "clip_max": config.clip_max,
            "log": log,
            "extra": extra or {},
        }
        (output_dir / f"aw_dpo_epoch{state.epoch}.json").write_text(
            json.dumps(ckpt, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"[AW-DPO] epoch={state.epoch} " + json.dumps({k: round(v, 4) for k, v in new_w.items()}, ensure_ascii=False), flush=True)
    (output_dir / "aw_dpo_history.json").write_text(
        json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return state


def load_aw_state(path: Path) -> tuple[AWDPOTrainState, dict]:
    """Resume WITHOUT re-applying clinical priors (spec section 11)."""
    ckpt = json.loads(Path(path).read_text(encoding="utf-8"))
    state = AWDPOTrainState(field_weights=dict(ckpt["field_weights"]), epoch=int(ckpt["epoch"]))
    return state, ckpt


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="AW-DPO loop config (see aw_dpo_train_swift for the ms-swift entry)")
    p.add_argument("--alpha", type=float, default=0.5)
    p.add_argument("--beta", type=float, default=0.1)
    p.add_argument("--clip_min", type=float, default=0.3)
    p.add_argument("--clip_max", type=float, default=1.5)
    p.add_argument("--output_dir", type=str, default="Result/aw_dpo")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    cfg = AWDPOConfig(alpha=args.alpha, beta=args.beta, clip_min=args.clip_min, clip_max=args.clip_max)
    print(json.dumps({"field_weights_init": init_field_weights(cfg.priors, cfg.field_order)}, ensure_ascii=False, indent=2))
