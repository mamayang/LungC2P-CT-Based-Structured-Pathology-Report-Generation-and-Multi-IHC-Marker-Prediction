from __future__ import annotations

import json
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any


def ensure_dir(path: str | Path) -> Path:
    p = Path(path).expanduser().resolve()
    p.mkdir(parents=True, exist_ok=True)
    return p


def dump_json(path: str | Path, data: Any) -> None:
    def default(obj: Any):
        if is_dataclass(obj):
            return asdict(obj)
        raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")

    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2, default=default), encoding="utf-8")
