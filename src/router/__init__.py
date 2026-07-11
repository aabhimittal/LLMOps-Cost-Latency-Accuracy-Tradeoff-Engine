"""LLMOps Cost–Latency–Accuracy Tradeoff Engine.

A real-time LLM router that dynamically selects the model, prompt complexity
tier, and retrieval depth for each request so that Service Level Objectives
(SLOs) are met at the lowest possible cost.
"""

from .catalog import ModelCatalog
from .engine import RoutingEngine
from .schemas import (
    SLO,
    ModelSpec,
    RoutingDecision,
    RoutingRequest,
)

__all__ = [
    "ModelSpec",
    "RoutingRequest",
    "RoutingDecision",
    "SLO",
    "RoutingEngine",
    "ModelCatalog",
]

__version__ = "0.1.0"
