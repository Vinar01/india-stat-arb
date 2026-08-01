"""Configuration loading and path resolution."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "default.yaml"


@dataclass(frozen=True)
class Config:
    data: dict[str, Any]

    def __getitem__(self, key: str) -> Any:
        return self.data[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self.data.get(key, default)

    def path(self, key: str) -> Path:
        p = PROJECT_ROOT / self.data["paths"][key]
        p.mkdir(parents=True, exist_ok=True)
        return p


@lru_cache(maxsize=8)
def load_config(path: str | Path = DEFAULT_CONFIG_PATH) -> Config:
    with open(path) as f:
        data = yaml.safe_load(f)
    _reject_stringified_numbers(data)
    return Config(data)


def _reject_stringified_numbers(node: Any, trail: str = "") -> None:
    """Fail loudly on YAML 1.1's unsigned-exponent trap.

    `1.0e8` parses as the *string* "1.0e8", which then silently poisons arithmetic
    and comparisons far from the config file. Catch it at load time instead.
    """
    if isinstance(node, dict):
        for key, value in node.items():
            _reject_stringified_numbers(value, f"{trail}.{key}" if trail else str(key))
    elif isinstance(node, list):
        for i, value in enumerate(node):
            _reject_stringified_numbers(value, f"{trail}[{i}]")
    elif isinstance(node, str):
        try:
            float(node)
        except ValueError:
            return
        raise ValueError(
            f"Config key '{trail}' is the string {node!r} but looks numeric. "
            f"Write it in full (e.g. 100000000.0) or with a signed exponent (1.0e+8)."
        )
