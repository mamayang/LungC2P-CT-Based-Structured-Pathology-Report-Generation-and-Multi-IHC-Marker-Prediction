"""In-trainer hook sketch for ms-swift DPOTrainer (spec 6-7, do not rewrite std DPO).

Wire this into the installed swift DPOTrainer subclass:

    class AWDPOTrainer(DPOTrainer):
        def compute_loss(self, model, inputs, ...):
            seq_loss, tok = super().compute_sequence_dpo_loss(..., reduction="none")
            w = inputs["aw_pair_weight"].detach()          # epoch-fixed constant
            training_loss = (w * seq_loss).mean()           # only weighted term
            with torch.no_grad():
                fld = aw_field_losses(tok, inputs["aw_chosen_masks"],
                                      inputs["aw_rejected_masks"],
                                      inputs["aw_discrepancy"],
                                      beta=self.beta)       # detached, unweighted
                self._aw_accumulate(fld)                    # epoch sums/counts
            return training_loss

Rules enforced here:
- pair weights scale ONLY the sequence-level loss (batch broadcast);
- field losses are detached, unweighted, never added to training_loss;
- only i in F_n is accumulated; empty masks / NaN / Inf are counted, not learned.
"""
from __future__ import annotations

import math

import torch

from aw_dpo.losses import field_dpo_losses, weighted_training_loss


def scale_sequence_loss(sequence_losses: torch.Tensor, pair_weights: torch.Tensor) -> torch.Tensor:
    if pair_weights.requires_grad:
        raise ValueError("pair weights must be epoch-fixed constants (requires_grad=False)")
    return weighted_training_loss(sequence_losses.detach(), pair_weights.detach())


@torch.no_grad()
def detached_field_report(
    policy_chosen_tok: torch.Tensor,
    policy_rejected_tok: torch.Tensor,
    ref_chosen_tok: torch.Tensor,
    ref_rejected_tok: torch.Tensor,
    chosen_masks: dict[str, torch.Tensor],
    rejected_masks: dict[str, torch.Tensor],
    discrepancy: list[list[str]],
    beta: float,
) -> tuple[dict[str, float], dict[str, int], dict[str, int]]:
    """Return (sums, counts, problems) for one batch, all detached."""
    fld = field_dpo_losses(
        policy_chosen_tok, policy_rejected_tok,
        ref_chosen_tok, ref_rejected_tok,
        chosen_masks, rejected_masks, discrepancy, beta=beta,
    )
    sums: dict[str, float] = {}
    counts: dict[str, int] = {}
    problems: dict[str, int] = {"nan_inf": 0, "empty_mask": 0, "unlocatable": 0}
    for f, vals in fld.items():
        v = vals.detach().cpu()
        finite = torch.isfinite(v)
        problems["nan_inf"] += int((~finite).sum())
        for i, disc in enumerate(discrepancy):
            if f not in disc:
                continue
            if not bool((chosen_masks[f][i].sum() > 0) and (rejected_masks[f][i].sum() > 0)):
                problems["empty_mask"] += 1
                continue
            if bool(finite[i]):
                sums[f] = sums.get(f, 0.0) + float(v[i])
                counts[f] = counts.get(f, 0) + 1
            else:
                problems["unlocatable"] += 1
    return sums, counts, problems


class EpochAccumulator:
    """Distributed-safe epoch accumulator (call all_reduce_sums before mean)."""

    def __init__(self, field_order: list[str]):
        self.field_order = list(field_order)
        self.sums = {f: 0.0 for f in field_order}
        self.counts = {f: 0 for f in field_order}
        self.problems = {"nan_inf": 0, "empty_mask": 0, "unlocatable": 0}

    def add_batch(self, sums: dict[str, float], counts: dict[str, int], problems: dict[str, int]) -> None:
        for f in self.field_order:
            self.sums[f] += float(sums.get(f, 0.0))
            self.counts[f] += int(counts.get(f, 0))
        for k in self.problems:
            self.problems[k] += int(problems.get(k, 0))

    def all_reduce_sums(self) -> None:
        """Sum sums/counts across ranks (spec section 9); no-op on single rank."""
        try:
            import torch.distributed as dist

            if not (dist.is_available() and dist.is_initialized()):
                return
            for f in self.field_order:
                t = torch.tensor([self.sums[f], float(self.counts[f])], dtype=torch.float64)
                dist.all_reduce(t, op=dist.ReduceOp.SUM)
                self.sums[f] = float(t[0])
                self.counts[f] = int(t[1])
        except Exception:
            return

    def mean_losses(self) -> dict[str, float]:
        out: dict[str, float] = {}
        for f in self.field_order:
            out[f] = self.sums[f] / self.counts[f] if self.counts[f] > 0 else math.nan
        return out
