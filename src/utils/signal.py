"""Signal helpers."""
import numpy as np
from scipy.signal import butter, filtfilt


def butterworth_filter(x: np.ndarray, cutoff_hz: float, fs: float, order: int = 4) -> np.ndarray:
    """Zero-phase Butterworth low-pass filter applied column-wise to (T, D) data."""
    nyq = 0.5 * fs
    wn = min(cutoff_hz, 0.9 * nyq) / nyq
    b, a = butter(order, wn, btype="low")
    if len(x) <= 3 * max(len(a), len(b)):
        return x.copy()
    return filtfilt(b, a, x, axis=0)
