"""Au recovery models.

Two models share the same flotation and POX curves:

- ``ltp2026``: flotation recovery formula reduced by a fixed number of points; for
  in-situ ore below the medium-grade limit, recoveries come from a table by Au/S bin.
- ``continuous``: flotation recovery formula over the full grade range.

Route recoveries (fractions):
- FLO (concentrate to POX):  recF * POX(conc grade) + (1 - recF) * tails_recovery
- direct POX:                POX(head grade)
- blend:                     f * FLO + (1 - f) * POX
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict


@dataclass(frozen=True)
class RecoveryOutputs:
    method: str
    source: str                    # "formula", "table L1", ... (auditable)
    mass_pull_pct: float
    flot_recovery_fraction: float  # Au to concentrate
    au_concentrate_gt: float
    pox_on_conc_fraction: float    # POX recovery applied to concentrate
    pox_direct_fraction: float     # POX recovery applied to direct-POX feed
    aurec_flo_fraction: float      # overall recovery of the flotation route
    aurec_pox_fraction: float      # overall recovery of the direct-POX route


def pox_curve_fraction(cfg: Dict[str, Any], grade_gt: float) -> float:
    p = cfg["metallurgical_models"]["pox"]
    g = float(grade_gt)
    if g <= 0:
        return 0.0
    if g <= float(p["grade_limit_gt"]):
        return (float(p["intercept_pct"]) + float(p["slope_pct_per_gt"]) * g) / 100.0
    return float(p["max_pct"]) / 100.0


def recovery_bin(cfg: Dict[str, Any], au_gt: float, s_total_pct: float) -> str | None:
    """Recovery bin for in-situ ore, or None when the formula applies."""
    t = cfg["metallurgical_models"]["recovery_table"]
    au, s = float(au_gt), float(s_total_pct)
    if 0 < au < float(t["au_low_max_gt"]):
        if s < float(t["s_bin_1_max_pct"]):
            return "L1"
        if s < float(t["s_bin_2_max_pct"]):
            return "L2"
        return "L3"
    if float(t["au_low_max_gt"]) <= au < float(t["au_medium_max_gt"]):
        return "MG"
    return None


def _clip01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


def au_recovery(
    cfg: Dict[str, Any],
    method: str,
    mettype: str,
    au_gt: float,
    s_total_pct: float,
    s2_pct: float,
    direct_pox_grade_basis: str | None = None,
) -> RecoveryOutputs:
    mm = cfg["metallurgical_models"]
    if method not in mm["methods"]:
        raise KeyError(f"Unknown recovery method '{method}'. Available: {list(mm['methods'])}")
    mcfg = mm["methods"][method]
    basis = (direct_pox_grade_basis or mcfg.get("direct_pox_grade_basis", "head")).lower()

    au, s2 = float(au_gt), float(s2_pct)
    fl = mm["flotation"]
    mp = float(fl["mass_pull"]["slope"]) * s2 + float(fl["mass_pull"]["intercept"])
    trec = float(fl["tails_recovery_fraction"])

    if au <= 0 or mp <= 0:
        return RecoveryOutputs(method, "zero grade", mp, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    # --- Formula (both methods)
    k = fl["constants_by_mettype"][mettype]
    recF_pct = (
        s2 * float(k["Fa"]) + (s2 / au) * float(k["Fb"]) + float(k["Fc"]) / au + float(k["Fd"])
        - float(mcfg.get("flotation_reduction_pts", 0.0))
    )
    flot_rec = _clip01(recF_pct / 100.0)
    auconc = au * flot_rec / (mp / 100.0)
    pox_conc = pox_curve_fraction(cfg, auconc)
    pox_direct = pox_curve_fraction(cfg, au if basis == "head" else auconc)
    source = "formula"

    # --- Binned recoveries below the medium-grade limit
    if mcfg.get("use_recovery_table", False):
        b = recovery_bin(cfg, au, s_total_pct)
        if b is not None:
            t = mm["recovery_table"]
            flot, pox = t[b][mettype]
            flot_rec = _clip01(float(flot) - float(t["flotation_scale_factor"]))
            pox_conc = pox_direct = float(pox)
            auconc = au * flot_rec / (mp / 100.0)
            source = f"table {b}"

    aurec_flo = _clip01(flot_rec * pox_conc + (1.0 - flot_rec) * trec)
    aurec_pox = _clip01(pox_direct)
    return RecoveryOutputs(method, source, mp, flot_rec, auconc, pox_conc, pox_direct, aurec_flo, aurec_pox)
