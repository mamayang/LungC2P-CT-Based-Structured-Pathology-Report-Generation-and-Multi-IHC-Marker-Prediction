"""In-forward field-mask construction for the manuscript AW-DPO objective.

The manuscript obtains detached field-level DPO losses from the ordinary
training forward passes.  To do that without a separate probe we reconstruct
the field value-token masks from the completion token ids that the trainer
already has in ``labels``.

Layout assumed (fixed report format produced by ``dpo_dataset_builder``)::

    Fields:
    Cancer type: ...
    Differentiation: ...
    Growth patterns: ...
    Invasion: ...
    Immunohistochemistry: ...

Field labels and separators are excluded; only the value tokens are scored
(Supplementary Eq. S3).
"""
from __future__ import annotations

import re

DEFAULT_FIELD_ORDER = [
    "Cancer type",
    "Differentiation",
    "Growth patterns",
    "Invasion",
    "Immunohistochemistry",
]


def parse_field_spans(text: str, field_order: list[str]) -> tuple[dict[str, str], dict[str, tuple[int, int]]]:
    """Parse ``Field: value`` lines and return values plus character spans."""
    parsed: dict[str, str] = {}
    spans: dict[str, tuple[int, int]] = {}
    for name in field_order:
        pattern = re.compile(rf"^{re.escape(name)}\s*:\s*(.*)$", re.MULTILINE)
        match = pattern.search(text)
        if match is None:
            parsed[name] = ""
            continue
        value = match.group(1)
        # Trim trailing whitespace but keep the span inside the source text.
        trimmed = value.rstrip()
        start = match.start(1)
        parsed[name] = trimmed.strip()
        if trimmed:
            spans[name] = (start, start + len(trimmed))
    return parsed, spans


def build_completion_field_masks(
    ids: list[int],
    tokenizer,
    field_order: list[str] | None = None,
) -> tuple[dict[str, list[int]], dict[str, str]]:
    """Return per-field 0/1 masks over ``ids`` plus the parsed field values.

    The decoded completion is re-tokenized to obtain character offsets.  When
    re-tokenization does not reproduce ``ids`` exactly the alignment is treated
    as unreliable and ``ValueError`` is raised so the caller can skip this pair
    (instead of silently scoring the wrong tokens).
    """
    field_order = field_order or DEFAULT_FIELD_ORDER
    if not ids:
        raise ValueError("empty completion token ids")

    candidates = [list(ids)]
    if len(ids) > 1:
        # A trailing EOS/special token usually does not round-trip through
        # decode -> encode; drop it before giving up on the alignment.
        candidates.append(list(ids[:-1]))

    text = None
    enc = None
    rt_ids = None
    used_ids: list[int] = []
    for candidate in candidates:
        cand_text = tokenizer.decode(candidate, skip_special_tokens=False)
        cand_enc = tokenizer(cand_text, add_special_tokens=False, return_offsets_mapping=True)
        cand_rt = list(cand_enc["input_ids"])
        if cand_rt == list(candidate):
            text = cand_text
            enc = cand_enc
            rt_ids = cand_rt
            used_ids = candidate
            break
    if text is None or enc is None or rt_ids is None:
        raise ValueError("completion re-tokenization mismatch")

    offsets = list(enc["offset_mapping"])
    parsed, spans = parse_field_spans(text, field_order)

    masks: dict[str, list[int]] = {}
    for name in field_order:
        mask = [0] * len(used_ids)
        span = spans.get(name)
        if span is not None:
            start, end = span
            for k, (tok_s, tok_e) in enumerate(offsets):
                if tok_e <= start or tok_s >= end:
                    continue
                mask[k] = 1
        masks[name] = mask
    return masks, parsed
