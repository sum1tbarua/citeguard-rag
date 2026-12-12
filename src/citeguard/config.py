"""Load the single config and apply ablation overrides."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "configs"
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
CACHE_DIR = ROOT / "cache"


def deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(overrides: dict | None = None) -> dict:
    cfg = yaml.safe_load((CONFIG_DIR / "default.yaml").read_text())
    return deep_merge(cfg, overrides or {})


def load_ablations() -> dict:
    return yaml.safe_load((CONFIG_DIR / "ablations.yaml").read_text())


def fingerprint(cfg: dict) -> str:
    """Short hash of a config, written beside every result so runs can be told apart."""
    return hashlib.sha1(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:10]
