from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple


@dataclass(frozen=True)
class IterationPoint:
    iteration: int
    x: float
    fx: float


@dataclass(frozen=True)
class SolveResult:
    root: float
    f_root: float
    iterations: int
    bracket: Tuple[float, float]
    history: Tuple[IterationPoint, ...] = ()


def find_first_bracket(
    f: Callable[[float], float], x_low: float, x_high: float, step: float = 0.01, max_high: float = 100.0
) -> Optional[Tuple[float, float]]:
    """Scan upward from x_low and return the first interval with a sign change.

    Scanning (rather than only checking the end points) finds the lowest root even
    when BV(Au) is discontinuous (recovery bins), and extends x_high if needed.
    """
    a = float(x_low)
    fa = f(a)
    hi = max(float(x_high), a + step)
    while True:
        x = a
        while x < hi:
            b = min(x + step, hi)
            fb = f(b)
            if fa == 0.0:
                return (x, x)
            if fa * fb <= 0:
                return (x, b)
            x, fa = b, fb
        if hi >= max_high:
            return None
        a, hi = hi, min(hi * 2.0, max_high)


def solve_bisection(
    f: Callable[[float], float],
    x_low: float,
    x_high: float,
    tol_x: float = 1e-10,
    tol_f: float = 1e-6,
    max_iter: int = 200,
    record_history: bool = False,
) -> SolveResult:
    """Deterministic bisection root finder."""
    a, b = float(x_low), float(x_high)
    fa, fb = f(a), f(b)
    hist: List[IterationPoint] = []

    if fa == 0.0:
        return SolveResult(a, fa, 0, (a, b))
    if fb == 0.0:
        return SolveResult(b, fb, 0, (a, b))
    if fa * fb > 0:
        raise ValueError(f"Bisection requires sign change. f(a)={fa}, f(b)={fb}")

    m, fm = a, fa
    for it in range(1, max_iter + 1):
        m = 0.5 * (a + b)
        fm = f(m)
        if record_history:
            hist.append(IterationPoint(it, m, fm))
        if abs(fm) <= tol_f or abs(b - a) <= tol_x:
            return SolveResult(m, fm, it, (float(x_low), float(x_high)), tuple(hist))
        if fa * fm < 0:
            b, fb = m, fm
        else:
            a, fa = m, fm
    return SolveResult(m, fm, max_iter, (float(x_low), float(x_high)), tuple(hist))


def solve_brent(
    f: Callable[[float], float],
    x_low: float,
    x_high: float,
    tol_x: float = 1e-10,
    tol_f: float = 1e-6,
    max_iter: int = 200,
    record_history: bool = False,
) -> SolveResult:
    """Brent's method via SciPy brentq."""
    from scipy.optimize import brentq

    a, b = float(x_low), float(x_high)
    fa, fb = f(a), f(b)
    if fa == 0.0:
        return SolveResult(a, fa, 0, (a, b))
    if fb == 0.0:
        return SolveResult(b, fb, 0, (a, b))
    if fa * fb > 0:
        raise ValueError(f"Brent requires sign change. f(a)={fa}, f(b)={fb}")

    hist: List[IterationPoint] = []

    def fw(x: float) -> float:
        fx = f(x)
        if record_history:
            hist.append(IterationPoint(len(hist) + 1, float(x), float(fx)))
        return fx

    root, r = brentq(fw, a, b, xtol=float(tol_x), rtol=1e-14, maxiter=int(max_iter), full_output=True, disp=False)
    return SolveResult(float(root), float(f(root)), int(r.iterations), (a, b), tuple(hist))
