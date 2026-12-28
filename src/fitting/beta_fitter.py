"""Beta-function velocity-profile fitting for a single stroke."""
from dataclasses import dataclass
from typing import Tuple
import numpy as np
from scipy.optimize import least_squares
from scipy.special import betaln


@dataclass
class BetaFitResult:
    alpha: float = float("nan")
    beta_param: float = float("nan")
    amplitude: float = float("nan")   # A ~ path length / duration  (mm/s)
    duration: float = float("nan")    # s
    rmse: float = float("inf")
    r_squared: float = float("nan")
    success: bool = False


def beta_pdf(t: np.ndarray, alpha: float, beta: float) -> np.ndarray:
    t = np.clip(t, 1e-9, 1 - 1e-9)
    return np.exp((alpha - 1) * np.log(t) + (beta - 1) * np.log1p(-t) - betaln(alpha, beta))


def beta_velocity_model(t: np.ndarray, alpha: float, beta: float, amp: float) -> np.ndarray:
    return amp * beta_pdf(t, alpha, beta)


class BetaVelocityFitter:
    """Non-linear least-squares fit of A*BetaPDF(t; alpha, beta) to a speed profile."""

    def __init__(self, bounds: Tuple[float, float] = (1.05, 30.0), max_nfev: int = 400) -> None:
        self.lo, self.hi = bounds
        self.max_nfev = max_nfev

    def _init(self, speed: np.ndarray, t: np.ndarray):
        w = np.clip(speed, 0, None)
        w = w / (w.sum() + 1e-12)
        m = float((t * w).sum())
        v = float(((t - m) ** 2 * w).sum())
        k = m * (1 - m) / max(v, 1e-6) - 1
        a0 = float(np.clip(m * k, self.lo + 0.1, self.hi))
        b0 = float(np.clip((1 - m) * k, self.lo + 0.1, self.hi))
        return a0, b0, float(speed.max() / (beta_pdf(t, a0, b0).max() + 1e-12))

    def fit(self, speed: np.ndarray, fs: float) -> BetaFitResult:
        n = len(speed)
        dur = (n - 1) / fs
        if n < 8:
            return BetaFitResult(duration=dur)
        t = np.linspace(0, 1, n)
        a0, b0, A0 = self._init(speed, t)
        res = least_squares(lambda p: beta_velocity_model(t, *p) - speed, [a0, b0, A0],
                            bounds=([self.lo, self.lo, 0.0], [self.hi, self.hi, 20 * A0 + 1]),
                            max_nfev=self.max_nfev)
        a, b, A = res.x
        pred = beta_velocity_model(t, a, b, A)
        ss_tot = float(((speed - speed.mean()) ** 2).sum())
        r2 = 1 - float(((speed - pred) ** 2).sum()) / (ss_tot + 1e-12)
        return BetaFitResult(float(a), float(b), float(A), dur,
                             float(np.sqrt(np.mean((pred - speed) ** 2))), r2, bool(res.success))


def peak_time(alpha: float, beta: float) -> float:
    """Normalised time of peak speed, (alpha-1)/(alpha+beta-2)."""
    return (alpha - 1) / (alpha + beta - 2)


def beta_skewness(alpha: float, beta: float) -> float:
    """Skewness of the Beta distribution: 2(b-a)sqrt(a+b+1) / ((a+b+2) sqrt(ab))."""
    return 2 * (beta - alpha) * np.sqrt(alpha + beta + 1) / ((alpha + beta + 2) * np.sqrt(alpha * beta))
