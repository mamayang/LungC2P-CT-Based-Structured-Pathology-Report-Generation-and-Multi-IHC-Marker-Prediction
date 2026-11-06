"""AW-DPO package: field-adaptive preference optimization.

Spec: F:/Polyu/Article/CT2WSI/Manuscript/AW_DPO_implementation_specification.pdf
Extension of the existing standard DPO pipeline (dpo_train.py /
dpo_dataset_builder.py). No working standard-DPO logic is rewritten here;
this package only adds field weights, pair weights, field-level losses and
the epoch-level update rule.
"""
from .config import (
    DEFAULT_FIELD_ORDER,
    DEFAULT_PRIORS,
    CLIP_MIN,
    CLIP_MAX,
    EPS,
    AWDPOConfig,
    init_field_weights,
    normalize_mean_one,
)

__all__ = [
    "DEFAULT_FIELD_ORDER",
    "DEFAULT_PRIORS",
    "CLIP_MIN",
    "CLIP_MAX",
    "EPS",
    "AWDPOConfig",
    "init_field_weights",
    "normalize_mean_one",
]
