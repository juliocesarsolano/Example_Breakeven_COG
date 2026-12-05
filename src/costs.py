"""Ore cost stack (USD/t ore).

Sign convention: costs are negative, credits positive, and
Block Value = Revenue + TotalCost.
"""
from __future__ import annotations

from typing import Any, Dict

ROUTES = ("FLO", "POX")


def process_variable_cost_usd_per_t(cfg: Dict[str, Any], route: str, total_s_pct: float) -> float:
    route = route.upper().strip()
    if route not in ROUTES:
        raise ValueError("route must be 'FLO' or 'POX'")
    c = {k: float(v) for k, v in cfg["cost_parameters"]["process_variable"][route].items()}
    P = float(cfg["economic_parameters"]["power_usd_per_kwh"])
    s = float(total_s_pct) / 100.0
    pc1 = c["C"] * s**4 + c["D"] * s**3 + c["E"] * s**2 + c["F"] * s + c["G"]
    pc2 = c["K"] * s**3 + c["L"] * s**2 + c["M"] * s + c["N"]
    return pc1 + pc2 * P


def fixed_costs_usd_per_t(cfg: Dict[str, Any]) -> Dict[str, float]:
    """Annual fixed costs spread on the nominal throughput (tonnes-processed basis)."""
    a = cfg["cost_parameters"]["annual_fixed"]
    tmill = float(cfg["processing"]["throughput_mtpa"])
    P = float(cfg["economic_parameters"]["power_usd_per_kwh"])
    process_and_power = float(a["process_musd_per_year"]) + float(a["power_mwh_per_year"]) * P / 1000.0
    return {
        "ProcessFixed": process_and_power / tmill,
        "GandA": float(a["g_and_a_musd_per_year"]) / tmill,
        "CSR": float(a["csr_musd_per_year"]) / tmill,
    }


def total_cost_components_usd_per_t(cfg: Dict[str, Any], route: str, total_s_pct: float) -> Dict[str, float]:
    c = cfg["cost_parameters"]
    fx = fixed_costs_usd_per_t(cfg)

    comp = {
        # Ore mined instead of waste: ore cost - waste cost (rock sustaining cancels)
        "IncrementalMining": -(float(c["mining"]["ore_mining_usd_per_t"]) - float(c["mining"]["waste_mining_usd_per_t"])),
        "Rehandle": -float(c["rehandle_usd_per_t"]),
        "IncrementalTSF": -(float(c["tsf"]["ore_usd_per_t"]) - float(c["tsf"]["waste_usd_per_t"])),
        "ProcessVariable": -process_variable_cost_usd_per_t(cfg, route, total_s_pct),
        "ProcessFixed": -fx["ProcessFixed"],
        "Limestone": -float(c["limestone_usd_per_t"]),
        "OtherProcessAllocation": -float(c["other_allocation_usd_per_t"]),
        "GandA": -fx["GandA"],
        "CSR": -fx["CSR"],
        "Closure": -float(c["closure_usd_per_t"]),
        "Sustaining": -float(c["ore_sustaining_usd_per_t"]),
    }
    comp["TotalCost"] = sum(comp.values())
    return comp
