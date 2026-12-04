"""Strategy name -> scanner class registry, plugin style.

A scanner registers itself with ``@register_scanner``. ``discover()`` imports every
module in the ``kite_trader.scanners`` package plus any ``scan.extra_modules``, so a new
scanner is just a new file (and a ``strategies.<name>`` block in settings.yaml); nothing
in the core needs editing.
"""

from __future__ import annotations

import importlib
import logging
import pkgutil
from collections.abc import Iterable

from kite_trader.config import ConfigError, Settings
from kite_trader.scanners.base import Scanner

log = logging.getLogger(__name__)

_REGISTRY: dict[str, type[Scanner]] = {}
_CORE = {"base", "registry", "report"}


def register_scanner[S: type[Scanner]](cls: S) -> S:
    name = getattr(cls, "name", "")
    if not name:
        raise TypeError(f"{cls.__name__} must define a class attribute 'name'")
    existing = _REGISTRY.get(name)
    if existing is not None and existing is not cls:
        raise ValueError(f"scanner '{name}' already registered by {existing.__qualname__}")
    _REGISTRY[name] = cls
    return cls


def discover(extra_modules: Iterable[str] = ()) -> dict[str, type[Scanner]]:
    package = importlib.import_module("kite_trader.scanners")
    for mod in pkgutil.iter_modules(package.__path__):
        if mod.name not in _CORE:
            importlib.import_module(f"kite_trader.scanners.{mod.name}")
    for dotted in extra_modules:
        importlib.import_module(dotted)
    return dict(_REGISTRY)


def get_scanner_class(name: str) -> type[Scanner]:
    if name not in _REGISTRY:
        discover()
    try:
        return _REGISTRY[name]
    except KeyError:
        raise KeyError(f"no scanner registered for '{name}'; have {sorted(_REGISTRY)}") from None


def build_scanners(settings: Settings, names: Iterable[str] | None = None) -> list[Scanner]:
    """Instantiate scanners for the given strategy names, or for every enabled strategy
    that has a ``scanner:`` block."""
    registry = discover(settings.scan.extra_modules)
    if names is None:
        wanted = [n for n, cfg in settings.strategies.items() if cfg.enabled and cfg.scanner]
    else:
        wanted = list(names)
    scanners: list[Scanner] = []
    for name in wanted:
        cls = registry.get(name)
        if cls is None:
            raise ConfigError(f"strategy '{name}' has no registered scanner ({sorted(registry)})")
        try:
            scanners.append(cls(settings, settings.strategies.get(name)))
        except ValueError as exc:  # pydantic validation of the scanner block
            raise ConfigError(f"invalid strategies.{name}.scanner settings:\n{exc}") from exc
    return scanners
