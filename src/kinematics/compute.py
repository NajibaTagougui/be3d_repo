"""Kinematic signals, stroke segmentation, and non-segmented baseline features."""
from typing import Dict, List, Tuple
import numpy as np
from scipy.signal import find_peaks


def compute_velocity(traj: np.ndarray, fs: float) -> np.ndarray:
    return np.gradient(traj, 1.0 / fs, axis=0)


def compute_speed(vel: np.ndarray) -> np.ndarray:
    return np.linalg.norm(vel, axis=1)


def compute_acceleration(vel: np.ndarray, fs: float) -> np.ndarray:
    return np.gradient(vel, 1.0 / fs, axis=0)


def compute_jerk(acc: np.ndarray, fs: float) -> np.ndarray:
    return np.gradient(acc, 1.0 / fs, axis=0)


def compute_curvature(vel: np.ndarray, acc: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    cross = np.linalg.norm(np.cross(vel, acc), axis=1)
    return cross / (np.linalg.norm(vel, axis=1) ** 3 + eps)


class StrokeSegmenter:
    """Split a speed signal at prominent speed valleys.

    Args:
        fs: sampling rate (Hz).
        rel_prominence: valley prominence threshold as a fraction of peak smoothed speed.
        min_stroke_s: minimum stroke duration (s); also the minimum valley spacing.
        smooth_s: moving-average window (s) applied before valley detection.
    """

    def __init__(self, fs: float, rel_prominence: float = 0.10,
                 min_stroke_s: float = 0.12, smooth_s: float = 0.03) -> None:
        self.fs = fs
        self.rel_prominence = rel_prominence
        self.min_frames = max(3, int(round(min_stroke_s * fs)))
        self.win = max(1, int(round(smooth_s * fs)))

    def boundaries(self, speed: np.ndarray) -> List[Tuple[int, int]]:
        """Return inclusive (start, end) sample indices of each stroke."""
        n = len(speed)
        if n < 2 * self.min_frames:
            return [(0, n - 1)] if n >= self.min_frames else []
        sm = np.convolve(speed, np.ones(self.win) / self.win, mode="same") if self.win > 1 else speed
        peak = float(sm.max())
        if peak <= 0:
            return []
        valleys, _ = find_peaks(-sm, prominence=self.rel_prominence * peak,
                                distance=self.min_frames)
        valleys = [int(v) for v in valleys if self.min_frames <= v <= n - 1 - self.min_frames]
        idx = [0] + valleys + [n - 1]
        return [(idx[i], idx[i + 1]) for i in range(len(idx) - 1)]


# ── Non-segmented baseline features (used as comparison in the experiments) ──

def sparc(speed: np.ndarray, fs: float, padlevel: int = 4, fc: float = 10.0,
          amp_th: float = 0.05) -> float:
    """Spectral arc length smoothness (Balasubramanian et al.); more negative = less smooth."""
    nfft = int(2 ** (np.ceil(np.log2(len(speed))) + padlevel))
    f = np.arange(0, fs, fs / nfft)
    mf = np.abs(np.fft.fft(speed, nfft))
    mf = mf / (mf.max() + 1e-12)
    sel = f <= fc
    f_sel, m_sel = f[sel], mf[sel]
    inx = np.where(m_sel >= amp_th)[0]
    if len(inx) < 2:
        return 0.0
    f_sel, m_sel = f_sel[inx[0]:inx[-1] + 1], m_sel[inx[0]:inx[-1] + 1]
    return float(-np.sum(np.sqrt((np.diff(f_sel) / (f_sel[-1] - f_sel[0])) ** 2 + np.diff(m_sel) ** 2)))


def tremor_band_fraction(speed: np.ndarray, fs: float, band=(4.0, 6.0), total=(1.0, 10.0)) -> float:
    """Fraction of 1-10 Hz speed-spectrum power falling in the 4-6 Hz band."""
    x = speed - np.polyval(np.polyfit(np.arange(len(speed)), speed, 1), np.arange(len(speed)))
    nfft = int(2 ** np.ceil(np.log2(max(len(x), 64)) + 2))
    p = np.abs(np.fft.rfft(x * np.hanning(len(x)), nfft)) ** 2
    f = np.fft.rfftfreq(nfft, 1.0 / fs)
    tot = p[(f >= total[0]) & (f <= min(total[1], fs / 2))].sum()
    return float(p[(f >= band[0]) & (f <= band[1])].sum() / (tot + 1e-12))


BASELINE_NAMES = ["duration", "path_len", "peak_speed", "mean_speed", "mean_over_peak",
                  "sparc", "log_norm_jerk", "tremor_frac"]


def baseline_features(traj: np.ndarray, fs: float) -> Dict[str, float]:
    """Global kinematic features that need no stroke segmentation."""
    vel = compute_velocity(traj, fs)
    speed = compute_speed(vel)
    jerk = compute_jerk(compute_acceleration(vel, fs), fs)
    dur = (len(traj) - 1) / fs
    path = float(np.linalg.norm(np.diff(traj, axis=0), axis=1).sum())
    nj = np.sqrt(0.5 * np.trapezoid((jerk ** 2).sum(1), dx=1 / fs) * dur ** 5 / (path ** 2 + 1e-9))
    return {"duration": dur, "path_len": path, "peak_speed": float(speed.max()),
            "mean_speed": float(speed.mean()), "mean_over_peak": float(speed.mean() / (speed.max() + 1e-9)),
            "sparc": sparc(speed, fs), "log_norm_jerk": float(np.log(nj + 1e-9)),
            "tremor_frac": tremor_band_fraction(speed, fs)}


def power_law_fit(speed: np.ndarray, curvature: np.ndarray, min_rel_speed: float = 0.1):
    """EXPLORATORY -- NOT a validated descriptor (see experiments/scripts/neuro_checks.py).

    Slope and R^2 of ln(speed) vs ln(curvature); the two-thirds power law predicts slope -1/3.
    It is exact for noiseless harmonic motion, but it FAILED its negative control: on data where speed
    is decoupled from curvature by construction, measurement noise drives the slope to about -0.45
    because speed and curvature are derived from the same noisy derivatives. Do not interpret it
    as evidence for or against the power law.

    Samples below ``min_rel_speed`` x peak speed (noisy curvature) are excluded. Returns (nan, nan)
    when the stroke has too little curvature variation to fit.
    """
    m = (speed >= min_rel_speed * speed.max()) & (curvature > 1e-6)
    if m.sum() < 8:
        return float("nan"), float("nan")
    x, y = np.log(curvature[m]), np.log(speed[m])
    if np.ptp(x) < 1e-3:
        return float("nan"), float("nan")
    slope = float(np.polyfit(x, y, 1)[0])
    return slope, float(np.corrcoef(x, y)[0, 1] ** 2)


def min_jerk_distance(alpha: float, beta: float) -> float:
    """Log-space distance of (alpha, beta) from (3, 3), the Beta shape of a minimum-jerk profile
    (30 t^2 (1-t)^2 is exactly the Beta(3,3) density)."""
    return float(np.hypot(np.log(alpha / 3.0), np.log(beta / 3.0)))
