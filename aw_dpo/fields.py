"""Field normalization and discrepancy detection (spec section 3)."""
from __future__ import annotations

import re


_WS_RE = re.compile(r"\s+")
_PUNCT_MAP = {
    "，": ",",
    "；": ";",
    "：": ":",
    "（": "(",
    "）": ")",
    "＋": "+",
    "－": "-",
    "％": "%",
    "。": ".",
}

# Canonical labels per spec: categorical fields map to labels; free text is
# NOT auto-equated without rules/confirmation.
CANCER_TYPE_LABELS = [
    "adenocarcinoma",
    "squamous cell carcinoma",
    "small cell carcinoma",
    "non-small cell carcinoma",
    "neuroendocrine carcinoma",
    "carcinoma",
]

DIFFERENTIATION_LABELS = [
    "well differentiated",
    "moderately differentiated",
    "poorly differentiated",
    "moderately to poorly differentiated",
    "well to moderately differentiated",
    "undifferentiated",
]

_NONE_TOKENS = {"", "none", "nan", "n/a", "null", "not mentioned", "not reported"}


def normalize_value(text: str | None) -> str:
    if text is None:
        return ""
    s = str(text)
    for src, dst in _PUNCT_MAP.items():
        s = s.replace(src, dst)
    s = s.strip().lower()
    s = _WS_RE.sub(" ", s)
    s = re.sub(r"\s*([,;:.()])\s*", r"\1", s)
    s = _WS_RE.sub(" ", s).strip()
    return s


_IHC_ORDER = ["ttf-1", "napsin a", "cd56", "syn", "cga", "p63", "p40", "ck5/6", "ki-67"]


def _ihc_polarity(rest: str) -> str:
    low = rest.lower()
    if "partial" in low:
        return "partial+"
    if "+" in rest:
        return "+"
    if "-" in rest or "−" in rest:
        return "-"
    return "?"


def canonical_ihc(text: str) -> str:
    """Order-insensitive IHC canonical form: marker -> polarity (+ Ki-67 %)."""
    norm = normalize_value(text)
    if norm in _NONE_TOKENS:
        return ""
    found: dict[str, str] = {}
    for chunk in re.split(r"[,;]", norm):
        chunk = chunk.strip()
        if not chunk:
            continue
        name = None
        for marker in _IHC_ORDER:
            if chunk.startswith(marker):
                name = marker
                break
        if name is None:
            continue
        rest = chunk[len(name):]
        pol = _ihc_polarity(rest)
        pct = ""
        mp = re.search(r"(\d+(?:\.\d+)?)\s*%", rest)
        if mp:
            pct = f"{float(mp.group(1)):g}%"
        found[name] = f"{pol}{('@' + pct) if pct else ''}"
    if not found:
        return norm
    return ";".join(f"{m}{found[m]}" for m in _IHC_ORDER if m in found)


def canonical_multilabel(text: str) -> str:
    """Order- and delimiter-insensitive multi-label canonical form."""
    norm = normalize_value(text)
    if norm in _NONE_TOKENS:
        return ""
    parts = {p.strip() for p in re.split(r"[,;/]", norm) if p.strip()}
    return ";".join(sorted(parts))


def canonical_label(field_name: str, value: str) -> str:
    norm = normalize_value(value)
    if norm in _NONE_TOKENS:
        return ""
    fname = (field_name or "").strip().lower()
    if fname == "cancer type":
        for label in CANCER_TYPE_LABELS:
            if label in norm:
                return label
        return norm
    if fname == "differentiation":
        for label in DIFFERENTIATION_LABELS:
            if label in norm:
                return label
        return norm
    if fname == "immunohistochemistry":
        return canonical_ihc(value)
    if fname in ("growth patterns", "invasion", "margin"):
        return canonical_multilabel(value)
    return norm


def _has_value(fields: dict[str, str], name: str) -> bool:
    return name in fields and str(fields.get(name, "")).strip() != ""


def discrepancy_fields(
    chosen_fields: dict[str, str],
    rejected_fields: dict[str, str],
    field_order: list[str],
) -> set[str]:
    """F_n = {i in J: z_ni^+ != z_ni^-} with the none/absent rule of S2.

    - An explicit "none" is a valid target value, not a missing field.
    - A field present (even as "none") on one side and absent/unparsable on
      the other is a discrepancy, as specified in Supplementary Appendix S2.
    """
    out: set[str] = set()
    for name in field_order:
        c_present = _has_value(chosen_fields, name)
        r_present = _has_value(rejected_fields, name)
        if not c_present and not r_present:
            continue  # both sides silent: no learning signal
        if c_present != r_present:
            out.add(name)
            continue
        if canonical_label(name, chosen_fields.get(name, "")) != canonical_label(
            name, rejected_fields.get(name, "")
        ):
            out.add(name)
    return out
