from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Dict, Optional

from .economics import BlockInputs, BlockOutputs, compute_block_value
from .solver import SolveResult, find_first_bracket, solve_bisection, solve_brent


@dataclass(frozen=True)
class CutoffResult:
    au_cutoff_gt: Optional[float]
    solve: Optional[SolveResult]
    at_solution: Optional[BlockOutputs]
    at_bin_boundary: bool          # BV jumps across zero (recovery-bin step), |BV| > tol
    message: str = ""


def solve_cutoff(
    cfg: Dict[str, Any],
    mettype: str,
    block: BlockInputs,
    au_price: float,
    method: str,
    flo_fraction: float,
    direct_pox_grade_basis: str | None = None,
    solver: str = "brent",
    x_low: float = 0.0,
    x_high: float = 10.0,
    tol_f: float = 1e-6,
    max_iter: int = 200,
    record_history: bool = False,
) -> CutoffResult:
    def bv(au: float) -> float:
        return compute_block_value(
            cfg, mettype, replace(block, au_gt=float(au)), au_price, method, flo_fraction, direct_pox_grade_basis
        ).block_value_usd_per_t

    br = find_first_bracket(bv, max(1e-6, x_low), x_high)
    if br is None:
        return CutoffResult(None, None, None, False, "No sign change of BV found up to 100 g/t.")

    a, b = br
    fn = solve_bisection if solver == "bisection" else solve_brent
    res = fn(bv, a, b, tol_f=tol_f, max_iter=max_iter, record_history=record_history) if a != b else SolveResult(a, 0.0, 0, (a, b))
    out = compute_block_value(
        cfg, mettype, replace(block, au_gt=res.root), au_price, method, flo_fraction, direct_pox_grade_basis
    )
    jump = abs(res.f_root) > max(tol_f, 1e-3)
    msg = "Cut-off falls on a recovery-bin boundary (BV is discontinuous there)." if jump else ""
    return CutoffResult(res.root, res, out, jump, msg)
