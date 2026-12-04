"""Convenience entry points used by :mod:`cli` and package users."""

from __future__ import annotations

from pathlib import Path
from typing import Any

try:  # package import
    from .core import AgentRequest, AgentResponse, LungPathGPT
except ImportError:  # pragma: no cover - plain-script import
    from core import AgentRequest, AgentResponse, LungPathGPT


def _workspace_root(workspace_root: str | Path | None) -> Path:
    if workspace_root:
        return Path(workspace_root).resolve()
    return Path(__file__).resolve().parent


def run_train(
    *,
    mode: str = "train",
    dataset_root: str,
    workspace_root: str | Path | None = None,
    **kwargs: Any,
) -> AgentResponse:
    """Build an :class:`AgentRequest` and run the train/eval pipeline."""
    request = AgentRequest(dataset_root=dataset_root, mode=mode, **kwargs)
    return LungPathGPT(_workspace_root(workspace_root)).run(request)


def run_agent(
    instruction: str,
    dataset_root: str,
    *,
    workspace_root: str | Path | None = None,
    mode: str = "train",
    **kwargs: Any,
) -> AgentResponse:
    """Run the pipeline with an explicit instruction."""
    request = AgentRequest(
        dataset_root=dataset_root,
        mode=mode,
        instruction=instruction,
        **kwargs,
    )
    return LungPathGPT(_workspace_root(workspace_root)).run(request)
