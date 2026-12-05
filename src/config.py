from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Dict, List

import yaml


def load_config(path: str | Path) -> Dict[str, Any]:
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def deep_update(base: Dict[str, Any], updates: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in updates.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = v
    return out


def mettype_list(cfg: Dict[str, Any]) -> List[str]:
    mts = list(cfg.get("mettypes", []))
    known = cfg["metallurgical_models"]["flotation"]["constants_by_mettype"]
    missing = [m for m in mts if m not in known]
    if missing:
        raise KeyError(f"MetTypes without flotation constants: {missing}")
    return mts
