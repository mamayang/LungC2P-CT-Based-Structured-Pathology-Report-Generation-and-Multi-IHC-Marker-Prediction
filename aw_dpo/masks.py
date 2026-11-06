"""Field-mask construction: chosen/rejected field token positions.

Spec section 2/7: each sample keeps per-field token masks over the completion
tokens only (prompt and padding excluded). These masks select the tokens used
for the detached field-level DPO losses.
"""
from __future__ import annotations


def build_field_masks(
    full_text: str,
    parsed_fields: dict[str, str],
    field_order: list[str],
    tokenizer,
    completion_offset: int,
) -> dict[str, list[int]]:
    """Map field names to 0/1 masks aligned to the completion token span.

    Strategy: locate each ``"Field: value"`` line inside the full assembled
    text with plain string search and convert the character span to token
    indices via ``tokenizer(text, return_offsets_mapping=True)``.

    Args:
        full_text: the exact assembled chosen/rejected string.
        parsed_fields: {field_name: field_text} used to build full_text.
        field_order: canonical field order (subset may be present).
        tokenizer: HF tokenizer with ``return_offsets_mapping`` support.
        completion_offset: number of prompt tokens preceding the completion,
            i.e. field token index 0 == full-sequence index completion_offset.

    Returns:
        {field_name: [0/1 ...]} with length == number of completion tokens.
        Missing/unlocatable fields get an all-zero mask and are counted by the
        caller (spec section 11 requires logging mask build failures).
    """
    enc = tokenizer(full_text, add_special_tokens=False, return_offsets_mapping=True)
    offsets = list(enc["offset_mapping"])
    n_completion = len(offsets) - completion_offset
    if n_completion < 0:
        raise ValueError("completion_offset exceeds total token count")
    masks: dict[str, list[int]] = {}
    for name in field_order:
        mask = [0] * n_completion
        value = (parsed_fields.get(name) or "").strip()
        if value:
            prefix = f"{name}: "
            start_char = full_text.find(prefix + value)
            if start_char != -1:
                # Eq. S3: the field label and its separator are excluded, only
                # the value tokens are scored.
                start_char += len(prefix)
                end_char = start_char + len(value)
                for tok_idx in range(completion_offset, len(offsets)):
                    tok_s, tok_e = offsets[tok_idx]
                    if tok_e <= start_char or tok_s >= end_char:
                        continue
                    mask[tok_idx - completion_offset] = 1
        masks[name] = mask
    return masks


def count_mask_failures(
    parsed_fields: dict[str, str],
    masks: dict[str, list[int]],
    field_order: list[str],
) -> int:
    """Number of non-empty fields whose mask selects zero tokens."""
    n = 0
    for name in field_order:
        if (parsed_fields.get(name) or "").strip() and not any(masks.get(name, [])):
            n += 1
    return n
