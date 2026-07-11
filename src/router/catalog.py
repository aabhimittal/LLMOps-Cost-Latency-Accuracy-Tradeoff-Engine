"""Model catalog: the set of servable models the router can choose from.

The catalog is loaded from YAML so that the serving fleet can be reconfigured
(new model, price change, capacity drain) without a code deploy — in Kubernetes
this file is mounted from a ConfigMap.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import yaml

from .schemas import ComplexityTier, ModelSpec

_DEFAULT_CATALOG_ENV = "ROUTER_CATALOG_PATH"


class ModelCatalog:
    """An in-memory, queryable collection of :class:`ModelSpec`."""

    def __init__(self, models: Iterable[ModelSpec]):
        self._models: list[ModelSpec] = list(models)
        if not self._models:
            raise ValueError("catalog must contain at least one model")
        names = [m.name for m in self._models]
        if len(names) != len(set(names)):
            raise ValueError("duplicate model names in catalog")

    def __len__(self) -> int:
        return len(self._models)

    def __iter__(self):
        return iter(self._models)

    @property
    def models(self) -> list[ModelSpec]:
        return list(self._models)

    def enabled(self) -> list[ModelSpec]:
        return [m for m in self._models if m.enabled]

    def get(self, name: str) -> ModelSpec:
        for m in self._models:
            if m.name == name:
                return m
        raise KeyError(name)

    def eligible_for_tier(self, tier: ComplexityTier) -> list[ModelSpec]:
        """Models whose [min_tier, max_tier] band covers the requested tier."""
        order = list(ComplexityTier)
        idx = order.index(tier)
        out = []
        for m in self.enabled():
            if order.index(m.min_tier) <= idx <= order.index(m.max_tier):
                out.append(m)
        return out

    # ------------------------------------------------------------------ #
    # Loading
    # ------------------------------------------------------------------ #
    @classmethod
    def from_yaml(cls, path: str | Path) -> ModelCatalog:
        path = Path(path)
        data = yaml.safe_load(path.read_text())
        if not isinstance(data, dict) or "models" not in data:
            raise ValueError(f"{path}: expected a top-level 'models' list")
        specs = [ModelSpec(**entry) for entry in data["models"]]
        return cls(specs)

    @classmethod
    def default(cls) -> ModelCatalog:
        """Load the packaged default catalog (``config/models.yaml``)."""
        import os

        env_path = os.environ.get(_DEFAULT_CATALOG_ENV)
        if env_path:
            return cls.from_yaml(env_path)
        default_path = (
            Path(__file__).resolve().parents[2] / "config" / "models.yaml"
        )
        return cls.from_yaml(default_path)
