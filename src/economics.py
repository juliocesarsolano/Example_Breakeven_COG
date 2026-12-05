from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict

from .costs import total_cost_components_usd_per_t
from .recovery import RecoveryOutputs, au_recovery


@dataclass(frozen=True)
class BlockInputs:
    au_gt: float
    ag_gt: float = 0.0
    cu_pct: float = 0.0
    s_total_pct: float = 0.0
    s2_pct: float = 0.0
    dilution_pct: float = 0.0


@dataclass(frozen=True)
class BlockOutputs:
    au_gt_diluted: float
    recovery: RecoveryOutputs
    flo_fraction: float
    au_recovery_fraction: float
    revenue_usd_per_t: float
    total_cost_usd_per_t: float
    block_value_usd_per_t: float
    cost_breakdown: Dict[str, float]
    route_used: str


def dilute(grade: float, dilution_pct: float) -> float:
    return float(grade) / (1.0 + float(dilution_pct) / 100.0)


def route_label(flo_fraction: float) -> str:
    f = float(flo_fraction)
    if f >= 1.0:
        return "FLO 100%"
    if f <= 0.0:
        return "POX 100%"
    return f"COMBINED (FLO {f:.2%} / POX {1.0 - f:.2%})"


def revenue_au_usd_per_t(cfg: Dict[str, Any], au_gt: float, recovery: float, au_price: float) -> float:
    """Net revenue: (price - selling cost) less royalty on that net, per recovered oz."""
    e = cfg["economic_parameters"]
    sell = float(e["selling_cost_usd_per_oz"])
    ryt = float(e["royalty_fraction"])
    g_oz = float(e["unit_conversions"]["g_per_oz"])
    net = (float(au_price) - sell) * (1.0 - ryt)
    return float(au_gt) / g_oz * float(recovery) * net


def compute_block_value(
    cfg: Dict[str, Any],
    mettype: str,
    block: BlockInputs,
    au_price: float,
    method: str = "ltp2026",
    flo_fraction: float = 1.0,
    direct_pox_grade_basis: str | None = None,
) -> BlockOutputs:
    """Block value for a feed split: flo_fraction to flotation, the rest direct to POX.

    flo_fraction = 1 -> FLO route, 0 -> POX route; in between, recoveries and
    costs are blended linearly.
    """
    f = float(flo_fraction)
    if not 0.0 <= f <= 1.0:
        raise ValueError("flo_fraction must be between 0 and 1")

    au_dil = dilute(block.au_gt, block.dilution_pct)
    rec = au_recovery(cfg, method, mettype, au_dil, block.s_total_pct, block.s2_pct, direct_pox_grade_basis)
    au_rec = f * rec.aurec_flo_fraction + (1.0 - f) * rec.aurec_pox_fraction

    c_flo = total_cost_components_usd_per_t(cfg, "FLO", block.s_total_pct)
    c_pox = total_cost_components_usd_per_t(cfg, "POX", block.s_total_pct)
    costs = {k: f * c_flo[k] + (1.0 - f) * c_pox[k] for k in c_flo}

    rev = revenue_au_usd_per_t(cfg, au_dil, au_rec, au_price)
    total = costs["TotalCost"]
    return BlockOutputs(
        au_gt_diluted=au_dil,
        recovery=rec,
        flo_fraction=f,
        au_recovery_fraction=au_rec,
        revenue_usd_per_t=rev,
        total_cost_usd_per_t=total,
        block_value_usd_per_t=rev + total,
        cost_breakdown=costs,
        route_used=route_label(f),
    )
