"""LLMOps Cost–Latency–Accuracy Tradeoff Engine.

A real-time LLM router that dynamically selects the model, prompt complexity
tier, and retrieval depth for each request so that Service Level Objectives
(SLOs) are met at the lowest possible cost.
"""

from .budget import BudgetGovernor, BudgetPressure
from .calibration import LatencyCalibrator
from .catalog import ModelCatalog
from .engine import RoutingEngine
from .health import CircuitBreaker, CircuitState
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
    "CircuitBreaker",
    "CircuitState",
    "BudgetGovernor",
    "BudgetPressure",
    "LatencyCalibrator",
]

__version__ = "0.1.0"
