"""LungPathGPT standalone training package."""

try:
    from .core import AgentRequest, AgentResponse, LungPathGPT
    from .main import run_agent, run_train
except ImportError:  # pragma: no cover - allows running as a plain script
    from core import AgentRequest, AgentResponse, LungPathGPT
    from main import run_agent, run_train

__all__ = ["AgentRequest", "AgentResponse", "LungPathGPT", "run_agent", "run_train"]
