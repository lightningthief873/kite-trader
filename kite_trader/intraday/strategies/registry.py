"""Strategy name -> class registry (same plugin model as the scanner registry).

A new strategy is a new module in ``kite_trader.intraday.strategies`` decorated with
``@register_strategy`` plus a ``strategies.<name>`` block in settings.yaml.
"""

from __future__ import annotations

import importlib
import pkgutil
from collections.abc import Iterable

from kite_trader.config import ConfigError, Settings
from kite_trader.intraday.risk.position_sizer import PositionSizer
from kite_trader.intraday.strategies.base import Strategy

_REGISTRY: dict[str, type[Strategy]] = {}
_CORE = {"base", "registry"}


def register_strategy[S: type[Strategy]](cls: S) -> S:
    name = getattr(cls, "name", "")
    if not name:
        raise TypeError(f"{cls.__name__} must define a class attribute 'name'")
    existing = _REGISTRY.get(name)
    if existing is not None and existing is not cls:
        raise ValueError(f"strategy '{name}' already registered by {existing.__qualname__}")
    _REGISTRY[name] = cls
    return cls


def discover(extra_modules: Iterable[str] = ()) -> dict[str, type[Strategy]]:
    package = importlib.import_module("kite_trader.intraday.strategies")
    for mod in pkgutil.iter_modules(package.__path__):
        if mod.name not in _CORE:
            importlib.import_module(f"kite_trader.intraday.strategies.{mod.name}")
    for dotted in extra_modules:
        importlib.import_module(dotted)
    return dict(_REGISTRY)


def build_strategies(
    settings: Settings, sizer: PositionSizer, names: Iterable[str] | None = None
) -> list[Strategy]:
    registry = discover(settings.scan.extra_modules)
    wanted = (
        list(names)
        if names is not None
        else [n for n, cfg in settings.strategies.items() if cfg.enabled]
    )
    out: list[Strategy] = []
    for name in wanted:
        cls = registry.get(name)
        if cls is None:
            raise ConfigError(f"no strategy registered for '{name}' ({sorted(registry)})")
        try:
            out.append(cls(settings, settings.strategies.get(name), sizer))
        except ValueError as exc:
            raise ConfigError(f"invalid strategies.{name}.params:\n{exc}") from exc
    return out
