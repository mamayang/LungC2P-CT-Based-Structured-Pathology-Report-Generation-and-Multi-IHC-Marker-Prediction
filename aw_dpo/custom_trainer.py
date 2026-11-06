"""AW-DPO custom trainer for ms-swift.

Implements two manuscript requirements in a single training forward pass:

1. Eq. S14 pair weighting: each preference pair's DPO loss is multiplied by its
   epoch-fixed pair weight before the batch mean.  The weight is carried in the
   dataset's ``margin`` field (TRL's per-example preference-weight channel).
2. Field-level losses are accumulated from the *ordinary training forward
   passes* (Supplementary Eq. S5-S7), detached and unweighted, and never added
   to the training loss.  No extra probe forward and no monitoring subset.

At the end of ``train()`` the accumulated per-field mean losses are written to
``<output_dir>/aw_field_losses.json`` so the epoch runner can update field
weights at the epoch boundary.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import torch
import torch.nn.functional as F

from swift.rlhf_trainers import DPOTrainer

from aw_dpo.fields import discrepancy_fields
from aw_dpo.inforward import DEFAULT_FIELD_ORDER, build_completion_field_masks


def _field_order_from_env() -> list[str]:
    raw = os.environ.get("AW_DPO_FIELD_ORDER", "").strip()
    if not raw:
        return list(DEFAULT_FIELD_ORDER)
    return [part.strip() for part in raw.split(",") if part.strip()]


def _enabled_from_env(name: str, default: bool = True) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() not in {"0", "false", "off", "no"}


class AWDPOTrainer(DPOTrainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._aw_enabled = _enabled_from_env("AW_DPO_INFORWARD", True)
        self._aw_field_order = _field_order_from_env()
        self._aw_in_ref = False
        self._aw_policy_tokens = None
        self._aw_ref_tokens = None
        self._aw_last_labels = None
        self._aw_last_loss_mask = None
        self._aw_sums = {f: 0.0 for f in self._aw_field_order}
        self._aw_counts = {f: 0 for f in self._aw_field_order}
        self._aw_problems = {"nan_inf": 0, "empty_mask": 0, "unlocatable": 0, "retokenize_mismatch": 0}
        self._aw_pairs_seen = 0

    # -- capture per-token log-probs from the standard DPO forwards ----------
    def get_per_token_logps(self, logits, labels, label_pad_token_id=-100, reduction="mean"):
        per_token_logps, mean_logits, loss_mask = super().get_per_token_logps(
            logits, labels, label_pad_token_id=label_pad_token_id, reduction=reduction
        )
        if self._aw_enabled:
            try:
                stash = (per_token_logps.detach(), labels.detach(), loss_mask.detach())
                if self._aw_in_ref:
                    self._aw_ref_tokens = stash
                else:
                    self._aw_policy_tokens = stash
            except Exception:
                pass
        return per_token_logps, mean_logits, loss_mask

    def compute_ref_log_probs(self, batch):
        self._aw_in_ref = True
        try:
            return super().compute_ref_log_probs(batch)
        finally:
            self._aw_in_ref = False

    # -- weighted sequence loss + in-forward field accumulation -------------
    def get_batch_loss_metrics(self, model, batch, train_eval="train"):
        # Non-AW batches (standard DPO baseline, validation) use the stock path.
        if "margin" not in batch:
            return super().get_batch_loss_metrics(model, batch, train_eval)

        if getattr(self.args, "use_liger_loss", False):
            raise RuntimeError("AW-DPO requires use_liger_loss=False")

        metrics = {}

        self._aw_policy_tokens = None
        self._aw_ref_tokens = None

        model_output = self.concatenated_forward(model, batch)

        if "ref_chosen_logps" in batch and "ref_rejected_logps" in batch:
            ref_chosen_logps = batch["ref_chosen_logps"]
            ref_rejected_logps = batch["ref_rejected_logps"]
            self._aw_ref_tokens = None
        else:
            ref_chosen_logps, ref_rejected_logps = self.compute_ref_log_probs(batch)

        losses, chosen_rewards, rejected_rewards = self.dpo_loss(
            model_output["chosen_logps"],
            model_output["rejected_logps"],
            ref_chosen_logps,
            ref_rejected_logps,
            "sigmoid",
            model_output,
        )

        pair_weight = batch["margin"]
        if not torch.is_tensor(pair_weight):
            pair_weight = torch.tensor(pair_weight, device=losses.device, dtype=losses.dtype)
        else:
            pair_weight = pair_weight.to(device=losses.device, dtype=losses.dtype)
        pair_weight = pair_weight.view(-1)
        if pair_weight.numel() != losses.numel():
            raise ValueError(
                f"pair weight count {pair_weight.numel()} != DPO pairs {losses.numel()}"
            )
        losses = losses * pair_weight

        if getattr(self.args, "rpo_alpha", None) is not None:
            losses = losses + self.args.rpo_alpha * model_output["nll_loss"]

        if getattr(self, "aux_loss_enabled", False):
            losses = losses + self.aux_loss_coef * model_output["aux_loss"]

        if train_eval == "train" and model.training and self._aw_enabled and "margin" in batch:
            self._aw_accumulate_field_losses()

        reward_accuracies = (chosen_rewards > rejected_rewards).float()

        prefix = "eval_" if train_eval == "eval" else ""
        metrics[f"{prefix}rewards/chosen"] = self.accelerator.gather_for_metrics(chosen_rewards).mean().item()
        metrics[f"{prefix}rewards/rejected"] = self.accelerator.gather_for_metrics(rejected_rewards).mean().item()
        metrics[f"{prefix}rewards/accuracies"] = self.accelerator.gather_for_metrics(reward_accuracies).mean().item()
        metrics[f"{prefix}rewards/margins"] = (
            self.accelerator.gather_for_metrics(chosen_rewards - rejected_rewards).mean().item()
        )
        metrics[f"{prefix}logps/chosen"] = (
            self.accelerator.gather_for_metrics(model_output["chosen_logps"]).detach().mean().item()
        )
        metrics[f"{prefix}logps/rejected"] = (
            self.accelerator.gather_for_metrics(model_output["rejected_logps"]).detach().mean().item()
        )
        metrics[f"{prefix}logits/chosen"] = (
            self.accelerator.gather_for_metrics(model_output["mean_chosen_logits"]).detach().mean().item()
        )
        metrics[f"{prefix}logits/rejected"] = (
            self.accelerator.gather_for_metrics(model_output["mean_rejected_logits"]).detach().mean().item()
        )
        if getattr(self.args, "rpo_alpha", None) is not None:
            metrics[f"{prefix}nll_loss"] = (
                self.accelerator.gather_for_metrics(model_output["nll_loss"]).detach().mean().item()
            )
        if getattr(self, "aux_loss_enabled", False):
            metrics[f"{prefix}aux_loss"] = (
                self.accelerator.gather_for_metrics(model_output["aux_loss"]).detach().mean().item()
            )

        return losses.mean(), metrics

    # -- field-level DPO losses from the same forward tensors ---------------
    @torch.no_grad()
    def _aw_accumulate_field_losses(self) -> None:
        if self._aw_policy_tokens is None or self._aw_ref_tokens is None:
            return

        pol, labels, loss_mask = self._aw_policy_tokens
        ref = self._aw_ref_tokens[0]
        if pol.shape != ref.shape or pol.dim() != 2:
            return
        if pol.shape[0] % 2 != 0:
            return

        n_pairs = pol.shape[0] // 2
        if n_pairs <= 0:
            return

        beta = float(getattr(self, "beta", 0.1) or 0.1)
        device = pol.device

        for n in range(n_pairs):
            c_row = n
            r_row = n + n_pairs
            try:
                c_ids = labels[c_row][loss_mask[c_row]].tolist()
                r_ids = labels[r_row][loss_mask[r_row]].tolist()
                c_masks, c_parsed = build_completion_field_masks(c_ids, self.tokenizer, self._aw_field_order)
                r_masks, r_parsed = build_completion_field_masks(r_ids, self.tokenizer, self._aw_field_order)
            except ValueError as exc:
                if "re-tokenization" in str(exc):
                    self._aw_problems["retokenize_mismatch"] += 1
                else:
                    self._aw_problems["unlocatable"] += 1
                continue
            except Exception:
                self._aw_problems["unlocatable"] += 1
                continue

            self._aw_pairs_seen += 1
            disc = discrepancy_fields(c_parsed, r_parsed, self._aw_field_order)

            for name in self._aw_field_order:
                if name not in disc:
                    continue
                full_c = self._aw_expand_mask(c_masks[name], loss_mask[c_row], device)
                full_r = self._aw_expand_mask(r_masks[name], loss_mask[r_row], device)
                if full_c is None or full_r is None:
                    self._aw_problems["empty_mask"] += 1
                    continue

                s_pol_c = pol[c_row][full_c].float().mean()
                s_pol_r = pol[r_row][full_r].float().mean()
                s_ref_c = ref[c_row][full_c].float().mean()
                s_ref_r = ref[r_row][full_r].float().mean()

                margin = (s_pol_c - s_ref_c) - (s_pol_r - s_ref_r)
                ell = -F.logsigmoid(beta * margin)
                if not torch.isfinite(ell):
                    self._aw_problems["nan_inf"] += 1
                    continue
                self._aw_sums[name] += float(ell.detach().cpu())
                self._aw_counts[name] += 1

    @staticmethod
    def _aw_expand_mask(comp_mask: list[int], loss_mask_row: torch.Tensor, device):
        idxs = torch.nonzero(loss_mask_row, as_tuple=False).squeeze(1)
        if idxs.numel() == 0:
            return None
        full = torch.zeros(loss_mask_row.shape[0], dtype=torch.bool, device=device)
        for k, flag in enumerate(comp_mask):
            if not flag:
                continue
            if k >= idxs.numel():
                break
            full[idxs[k]] = True
        if not bool(full.any()):
            return None
        return full

    # -- persist field losses for the epoch runner --------------------------
    def train(self, *args, **kwargs):
        result = super().train(*args, **kwargs)
        try:
            self._aw_reduce_and_dump()
        except Exception as exc:  # pragma: no cover - defensive
            print(f"[AWDPOTrainer] failed to dump field losses: {exc}", flush=True)
        return result

    def _aw_reduce_and_dump(self) -> None:
        if not self._aw_enabled:
            status = "disabled"
        elif self._aw_pairs_seen == 0:
            status = "no_data"
        else:
            status = "ok"

        if status == "ok":
            self._aw_all_reduce()

        mean_losses = {}
        for name in self._aw_field_order:
            count = self._aw_counts[name]
            mean_losses[name] = (self._aw_sums[name] / count) if count > 0 else math.nan

        payload = {
            "status": status,
            "source": "in_forward",
            "mean_losses": mean_losses,
            "counts": dict(self._aw_counts),
            "pairs_seen": int(self._aw_pairs_seen),
            "problems": dict(self._aw_problems),
            "field_order": list(self._aw_field_order),
        }

        try:
            is_main = self.accelerator.is_main_process
        except Exception:
            is_main = True
        if not is_main:
            return

        out_dir = Path(getattr(self.args, "output_dir", "."))
        out_dir.mkdir(parents=True, exist_ok=True)
        target = out_dir / "aw_field_losses.json"
        target.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[AWDPOTrainer] wrote field losses: {target} status={status}", flush=True)

    def _aw_all_reduce(self) -> None:
        try:
            import torch.distributed as dist
        except Exception:
            return
        if not (dist.is_available() and dist.is_initialized()):
            return
        backend = ""
        try:
            backend = str(dist.get_backend()).lower()
        except Exception:
            pass
        if "nccl" in backend:
            device = torch.device("cuda", torch.cuda.current_device())
        else:
            device = torch.device("cpu")
        for name in self._aw_field_order:
            tensor = torch.tensor(
                [self._aw_sums[name], float(self._aw_counts[name])],
                dtype=torch.float64,
                device=device,
            )
            dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
            self._aw_sums[name] = float(tensor[0].item())
            self._aw_counts[name] = int(tensor[1].item())
