from __future__ import annotations

from pathlib import Path

try:
    from .utils import dump_json, ensure_dir
except ImportError:  # pragma: no cover - allows running as a plain script
    from utils.utils import dump_json, ensure_dir


class PipelineManager:
    def __init__(self, workspace_root: str | Path):
        self.workspace_root = Path(workspace_root).resolve()
        self.agent_root = ensure_dir(self.workspace_root / "Result" / "Train_pipeline")
        self.requests_dir = ensure_dir(self.agent_root / "requests")
        self.outputs_dir = ensure_dir(self.agent_root / "outputs")

    def make_request_id(self, mode: str) -> str:
        from datetime import datetime

        return f"{mode}_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"

    def save_request(self, request_id: str, payload: dict) -> Path:
        out = self.requests_dir / f"{request_id}.json"
        dump_json(out, payload)
        return out

    def save_result(self, request_id: str, payload: dict) -> Path:
        out = self.outputs_dir / f"{request_id}.json"
        dump_json(out, payload)
        return out
