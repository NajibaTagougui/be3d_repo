"""Lognormal (single-component sigma-lognormal) speed-profile fit for one stroke.

v(t) = A / (sigma*sqrt(2*pi)*(t - t0)) * exp(-(ln(t - t0) - mu)^2 / (2 sigma^2)),  t0 < 0 (normalised time).
Used as the speed-profile alternative to the Beta model in the baseline comparison; it is the
stroke profile of the Kinematic Theory of rapid human movements (Plamondon 1995).
"""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import least_squares


@dataclass
class LogNormalFitResult:
    amplitude: float = float("nan")
    t0: float = float("nan")
    mu: float = float("nan")
    sigma: float = float("nan")
    mode: float = float("nan")        # normalised time of peak speed
    duration: float = float("nan")
    rmse: float = float("inf")
    r_squared: float = float("nan")
    success: bool = False


def lognormal_pdf(t: np.ndarray, t0: float, mu: float, sigma: float) -> np.ndarray:
    tau = np.asarray(t, dtype=float) - t0
    out = np.zeros_like(tau)
    m = tau > 1e-9
    out[m] = np.exp(-(np.log(tau[m]) - mu) ** 2 / (2 * sigma ** 2)) / (tau[m] * sigma * np.sqrt(2 * np.pi))
    return out


class LogNormalVelocityFitter:
    """Bounded multi-start least-squares fit of A * lognormal_pdf(t - t0; mu, sigma)."""

    STARTS = [(-0.05, 0.3), (-0.2, 0.4), (-0.4, 0.6)]

    def __init__(self, t0_bounds=(-0.6, -1e-3), mu_bounds=(-6.0, 3.0), sigma_bounds=(0.05, 1.5),
                 max_nfev: int = 200) -> None:
        self.t0b, self.mub, self.sgb, self.max_nfev = t0_bounds, mu_bounds, sigma_bounds, max_nfev

    def fit(self, speed: np.ndarray, fs: float) -> LogNormalFitResult:
        n = len(speed)
        dur = (n - 1) / fs
        if n < 8:
            return LogNormalFitResult(duration=dur)
        t = np.linspace(0, 1, n)
        tpk = float(np.clip(t[int(np.argmax(speed))], 0.05, 0.95))
        best = None
        for t0, sg in self.STARTS:
            mu0 = np.log(max(tpk - t0, 1e-3)) + sg ** 2
            A0 = float(speed.max() / (lognormal_pdf(t, t0, mu0, sg).max() + 1e-12))
            lo = [0.0, self.t0b[0], self.mub[0], self.sgb[0]]
            hi = [50 * A0 + 1, self.t0b[1], self.mub[1], self.sgb[1]]
            x0 = [min(A0, hi[0]), t0, float(np.clip(mu0, lo[2], hi[2])), sg]
            res = least_squares(lambda p: p[0] * lognormal_pdf(t, p[1], p[2], p[3]) - speed,
                                x0, bounds=(lo, hi), max_nfev=self.max_nfev)
            if best is None or res.cost < best.cost:
                best = res
        A, t0, mu, sg = best.x
        pred = A * lognormal_pdf(t, t0, mu, sg)
        ss_tot = float(((speed - speed.mean()) ** 2).sum())
        r2 = 1 - float(((speed - pred) ** 2).sum()) / (ss_tot + 1e-12)
        return LogNormalFitResult(float(A), float(t0), float(mu), float(sg),
                                  float(np.exp(mu - sg ** 2) + t0), dur,
                                  float(np.sqrt(np.mean((pred - speed) ** 2))), r2, bool(best.success))
