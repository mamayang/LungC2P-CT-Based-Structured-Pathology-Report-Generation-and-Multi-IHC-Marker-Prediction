"""Pair weights and epoch-level field weight update (spec sections 5, 8)."""
from __future__ import annotations

import math


def compute_pair_weights(
    discrepancy_sets: list[set[str]],
    field_weights: dict[str, float],
) -> list[float]:
    """Raw pair weights W_n^(t) = mean of current weights over F_n."""
    out: list[float] = []
    for disc in discrepancy_sets:
        if not disc:
            raise ValueError("discrepancy set must be non-empty (drop empty pairs first)")
        out.append(sum(field_weights[f] for f in disc) / len(disc))
    return out


def normalize_pair_weights(weights: list[float]) -> list[float]:
    """Dataset-level normalization: mean of normalized pair weights is 1.

    Per spec this must be over the full training set P, never per mini-batch.
    """
    if not weights:
        return []
    mean = sum(weights) / len(weights)
    if mean == 0:
        raise ValueError("mean pair weight is zero")
    return [w / mean for w in weights]


def relative_difficulty(
    mean_field_losses: dict[str, float],
    field_order: list[str],
    eps: float = 1e-8,
) -> dict[str, float]:
    """d_i^(t) = L_i^(t) / mean_j L_j^(t) (+ eps in the denominator)."""
    denom = sum(mean_field_losses[f] for f in field_order) / len(field_order) + eps
    return {f: mean_field_losses[f] / denom for f in field_order}


def update_field_weights(
    field_weights: dict[str, float],
    mean_field_losses: dict[str, float],
    field_order: list[str],
    priors: dict[str, float] | None = None,
    alpha: float = 0.5,
    clip_min: float = 0.3,
    clip_max: float = 1.5,
    eps: float = 1e-8,
) -> tuple[dict[str, float], dict[str, float], dict[str, float]]:
    """Recursive adaptive update (revised Eq. S9) then mean-one normalisation.

    w_i^(t+1) = clip( w_i^(t) * [1 + alpha * (d_i^(t) - 1)], clip_min, clip_max )
    followed by Eq. S10.

    The clinical prior p_i only seeds epoch 1 (Eq. S6). From epoch 2 onward the
    weight carries its own history, so a field that stays harder than average
    keeps gaining emphasis until the clip bound is reached, while a persistently
    easy field is progressively down-weighted. Clipping to [clip_min, clip_max]
    prevents unbounded amplification of noisy or sparse fields.

    `priors` is only a fallback for a field that has no previous weight.
    Fields with no valid samples in the epoch must pass mean_field_losses with
    a NaN/absent value; they are treated as d_i = 1 (weight carried over).
    """
    anchor: dict[str, float] = {}
    for f in field_order:
        if f in field_weights and field_weights[f] is not None:
            anchor[f] = float(field_weights[f])
        elif priors is not None and f in priors:
            anchor[f] = float(priors[f])
        else:
            raise KeyError(f"no current weight or prior for field {f!r}")
    resolved: dict[str, float] = {}
    for f in field_order:
        v = mean_field_losses.get(f, float("nan"))
        if v is None or (isinstance(v, float) and math.isnan(v)):
            resolved[f] = float("nan")
        else:
            resolved[f] = float(v)
    denom_terms = [resolved[f] for f in field_order if not math.isnan(resolved[f])]
    if denom_terms:
        denom = sum(denom_terms) / len(denom_terms) + eps
    else:
        denom = eps  # all fields empty: every d_i = 1, weights pass through
    difficulties: dict[str, float] = {}
    for f in field_order:
        if math.isnan(resolved[f]):
            difficulties[f] = 1.0
        else:
            difficulties[f] = resolved[f] / denom
    raw: dict[str, float] = {}
    for f in field_order:
        factor = 1.0 + alpha * (difficulties[f] - 1.0)
        if factor <= 0:
            raise ValueError(f"non-positive update factor for {f!r}: {factor}")
        w_raw = anchor[f] * factor
        raw[f] = min(clip_max, max(clip_min, w_raw))
    mean_raw = sum(raw.values()) / len(raw)
    new = {f: v / mean_raw for f, v in raw.items()}
    return new, raw, difficulties


def describe_pair_weights(weights: list[float]) -> dict[str, float]:
    """Min/max/mean/std + quantiles for the epoch log (spec section 11)."""
    import statistics

    if not weights:
        return {}
    s = sorted(weights)
    out = {
        "min": s[0],
        "max": s[-1],
        "mean": sum(s) / len(s),
        "std": statistics.pstdev(s) if len(s) > 1 else 0.0,
    }
    for q in (0.05, 0.25, 0.5, 0.75, 0.95):
        idx = min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))
        out[f"p{int(q * 100)}"] = s[idx]
    return out
