"""AW-DPO losses: pair-weighted sequence DPO + detached field DPO (spec 6-7).

Sequence side reuses the standard DPO math exactly (no reimplementation of
the working loss); the only addition is the per-sample pair-weight scaling.
Field side computes mean-logp DPO losses per field over field token masks,
detached, unweighted, and never added to the training loss.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def dpo_sequence_losses(
    policy_chosen_logps: torch.Tensor,
    policy_rejected_logps: torch.Tensor,
    ref_chosen_logps: torch.Tensor,
    ref_rejected_logps: torch.Tensor,
    beta: float = 0.1,
) -> torch.Tensor:
    """Standard sigmoid DPO loss per sample, reduction='none'.

    L = -log sigmoid(beta * ((pi_c - ref_c) - (pi_r - ref_r)))
    """
    logits = beta * (
        (policy_chosen_logps - ref_chosen_logps)
        - (policy_rejected_logps - ref_rejected_logps)
    )
    return F.logsigmoid(logits).neg()


def weighted_training_loss(
    sequence_losses: torch.Tensor,
    pair_weights: torch.Tensor,
) -> torch.Tensor:
    """training_loss = (batch_pair_weights * sequence_loss).mean().

    Pair weights are epoch-fixed constants; the caller must pass detached
    weights (no grad_fn) and broadcast over the batch dim.
    """
    if sequence_losses.shape != pair_weights.shape:
        raise ValueError(
            f"shape mismatch: losses {tuple(sequence_losses.shape)} vs "
            f"pair_weights {tuple(pair_weights.shape)}"
        )
    return (pair_weights.to(sequence_losses.dtype) * sequence_losses).mean()


def mean_logp_over_mask(
    token_logps: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Mean log-prob over valid field tokens; NaN if the mask is empty.

    Spec section 7 recommends mean (not sum) to reduce field-length bias.
    token_logps: [B, L], mask: [B, L] with 0/1 entries.
    """
    denom = mask.sum(dim=1).clamp_min(1)
    summed = (token_logps * mask).sum(dim=1)
    mean = summed / denom
    empty = mask.sum(dim=1) == 0
    return torch.where(empty, torch.nan, mean)


def field_dpo_losses(
    policy_chosen: torch.Tensor,
    policy_rejected: torch.Tensor,
    ref_chosen: torch.Tensor,
    ref_rejected: torch.Tensor,
    chosen_masks: dict[str, torch.Tensor],
    rejected_masks: dict[str, torch.Tensor],
    discrepancy: list[list[str]],
    beta: float = 0.1,
) -> dict[str, torch.Tensor]:
    """Per-field DPO losses, detached, unweighted (spec section 7).

    Only i in F_n contributes for sample n. Returns {field: [B] tensor}
    with NaN for samples where the field is not discrepant or has an empty
    mask. The caller detaches/accumulates; these tensors carry grad only if
    the inputs do, so accumulate under torch.no_grad() or .detach().
    """
    out: dict[str, torch.Tensor] = {}
    fields = list(chosen_masks.keys())
    for f in fields:
        pc = mean_logp_over_mask(policy_chosen, chosen_masks[f])
        pr = mean_logp_over_mask(policy_rejected, rejected_masks[f])
        rc = mean_logp_over_mask(ref_chosen, chosen_masks[f])
        rr = mean_logp_over_mask(ref_rejected, rejected_masks[f])
        ell = F.logsigmoid(beta * ((pc - rc) - (pr - rr))).neg()
        valid = torch.tensor(
            [f in disc for disc in discrepancy], device=ell.device, dtype=torch.bool
        )
        has_tokens = (chosen_masks[f].sum(dim=1) > 0) & (rejected_masks[f].sum(dim=1) > 0)
        keep = valid & has_tokens & torch.isfinite(ell)
        out[f] = torch.where(keep, ell, torch.nan)
    return out


def nanmean_per_field(
    loss_sum: dict[str, float], loss_count: dict[str, int], field_order: list[str]
) -> dict[str, float]:
    """Safe mean over accumulated detached losses; NaN when count is 0."""
    out: dict[str, float] = {}
    for f in field_order:
        c = loss_count.get(f, 0)
        out[f] = loss_sum.get(f, 0.0) / c if c > 0 else math.nan
    return out
