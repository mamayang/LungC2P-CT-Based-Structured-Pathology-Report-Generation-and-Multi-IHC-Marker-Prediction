"""AW-DPO config: field order, clinical priors, weight helpers.

Spec sections 3-4, 8. The field list must come from configuration, never be
hard-coded inside the trainer.
"""
from __future__ import annotations

from dataclasses import dataclass, field


# Supplementary Appendix S2 / Table S5: exactly five optimised fields, in the
# same order as the structured report format. Location and Tumor size are
# excluded because they are populated after generation from mask measurements.
DEFAULT_FIELD_ORDER = [
    "Cancer type",
    "Differentiation",
    "Growth patterns",
    "Invasion",
    "Immunohistochemistry",
]

# Clinical priors p_i, values must match Supplementary Table S5 verbatim.
DEFAULT_PRIORS = {
    "Cancer type": 1.0,
    "Invasion": 0.8,
    "Differentiation": 0.6,
    "Growth patterns": 0.6,
    "Immunohistochemistry": 0.5,
}

CLIP_MIN = 0.3
CLIP_MAX = 1.5
EPS = 1e-8


def normalize_mean_one(weights: dict[str, float]) -> dict[str, float]:
    """Normalize weights so their mean is exactly 1 (spec section 4)."""
    if not weights:
        raise ValueError("weights must be non-empty")
    mean = sum(weights.values()) / len(weights)
    if mean == 0:
        raise ValueError("mean of weights is zero; cannot normalize")
    return {k: v / mean for k, v in weights.items()}


def init_field_weights(
    priors: dict[str, float] | None = None,
    field_order: list[str] | None = None,
) -> dict[str, float]:
    """w_i^(1) = p_i normalized to mean 1, preserving the prior order."""
    order = field_order or DEFAULT_FIELD_ORDER
    src = priors or DEFAULT_PRIORS
    weights = {}
    for name in order:
        if name not in src:
            raise KeyError(f"prior missing for field {name!r}")
        weights[name] = float(src[name])
    return normalize_mean_one(weights)


@dataclass
class AWDPOConfig:
    field_order: list[str] = field(default_factory=lambda: list(DEFAULT_FIELD_ORDER))
    priors: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_PRIORS))
    alpha: float = 0.5
    clip_min: float = CLIP_MIN
    clip_max: float = CLIP_MAX
    eps: float = EPS
    beta: float = 0.1

    def __post_init__(self) -> None:
        if set(self.priors) != set(self.field_order):
            raise ValueError("priors keys must match field_order exactly")
        if not (0 < self.alpha <= 1):
            raise ValueError("alpha must satisfy 0 < alpha <= 1")
        if self.clip_min >= self.clip_max:
            raise ValueError("clip_min must be < clip_max")
