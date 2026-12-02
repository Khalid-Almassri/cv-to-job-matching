"""Shared helpers: configuration loading, logging, seeding and I/O.

Every CLI entry point in the project calls :func:`setup` once, which
loads ``config/config.yaml``, configures logging (console + file) and
fixes all random seeds so that runs are reproducible.
"""

from __future__ import annotations

import json
import logging
import os
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG: Path = PROJECT_ROOT / "config" / "config.yaml"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load the YAML configuration file.

    Args:
        path: Optional path to a config file. Defaults to ``config/config.yaml``.

    Returns:
        The parsed configuration as a nested dictionary.
    """
    cfg_path = Path(path) if path else DEFAULT_CONFIG
    with open(cfg_path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def resolve(path: str | Path) -> Path:
    """Resolve a (possibly relative) path against the project root."""
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def set_seed(seed: int = 42) -> None:
    """Fix Python, NumPy and (if available) PyTorch random seeds."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:  # torch is optional for data prep
        pass


def get_logger(name: str, cfg: dict[str, Any] | None = None) -> logging.Logger:
    """Create a logger writing to stdout and ``logs/<name>.log``.

    Args:
        name: Logger / log-file name (usually the script name).
        cfg: Loaded configuration (uses ``project.log_dir`` / ``project.log_level``).
    """
    cfg = cfg or {}
    level = getattr(logging, cfg.get("project", {}).get("log_level", "INFO"))
    log_dir = resolve(cfg.get("project", {}).get("log_dir", "logs"))
    log_dir.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(level)
    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s", "%H:%M:%S")
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    fh = logging.FileHandler(log_dir / f"{name}.log", encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(sh)
    logger.addHandler(fh)
    logger.propagate = False
    return logger


def setup(name: str, config_path: str | Path | None = None) -> tuple[dict[str, Any], logging.Logger]:
    """Load config, seed everything, and return ``(cfg, logger)``."""
    # Windows consoles default to cp1252; resumes contain non-Latin glyphs.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
        except (AttributeError, ValueError):
            pass
    cfg = load_config(config_path)
    set_seed(int(cfg["project"]["seed"]))
    logger = get_logger(name, cfg)
    logger.info("Config loaded from %s (seed=%s)", config_path or DEFAULT_CONFIG, cfg["project"]["seed"])
    return cfg, logger


def save_df(df: pd.DataFrame, path: str | Path, logger: logging.Logger | None = None) -> Path:
    """Save a DataFrame as parquet or CSV depending on the file extension."""
    out = resolve(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.suffix == ".parquet":
        df.to_parquet(out, index=False)
    else:
        df.to_csv(out, index=False, encoding="utf-8")
    if logger:
        logger.info("Saved %d rows -> %s", len(df), out.relative_to(PROJECT_ROOT) if out.is_relative_to(PROJECT_ROOT) else out)
    return out


def load_df(path: str | Path) -> pd.DataFrame:
    """Load a parquet or CSV DataFrame."""
    p = resolve(path)
    return pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)


def save_json(obj: Any, path: str | Path) -> Path:
    """Write an object as pretty-printed UTF-8 JSON."""
    out = resolve(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, ensure_ascii=False, default=str)
    return out
