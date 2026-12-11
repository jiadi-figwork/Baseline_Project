from __future__ import annotations

from pathlib import Path
from typing import Any
import yaml


REQUIRED_TOP_LEVEL_KEYS = {"backtest", "strategy", "paper_trading"}


class ConfigError(ValueError):
    pass



def load_config(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    if not path.exists():
        raise ConfigError(f"Config file not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if not isinstance(cfg, dict):
        raise ConfigError("Config must be a YAML object")

    missing = REQUIRED_TOP_LEVEL_KEYS - set(cfg.keys())
    if missing:
        raise ConfigError(f"Missing config sections: {sorted(missing)}")

    return cfg
