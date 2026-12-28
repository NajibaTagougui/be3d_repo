"""
Evaluation Metrics
====================
Reconstruction error, fitting quality, and classification metrics
for the Beta-Elliptic framework.
"""

import numpy as np
from typing import List, Dict
from sklearn.metrics import classification_report, confusion_matrix
import pandas as pd


def trajectory_rmse(predicted: np.ndarray, ground_truth: np.ndarray) -> float:
    """Mean per-frame Euclidean reconstruction error.

    Args:
        predicted: (T, 3) reconstructed trajectory.
        ground_truth: (T, 3) original trajectory.

    Returns:
        rmse: Scalar RMSE in mm.
    """
    assert predicted.shape == ground_truth.shape
    return float(np.sqrt(np.mean(np.sum((predicted - ground_truth) ** 2, axis=1))))


def trajectory_dtw(seq_a: np.ndarray, seq_b: np.ndarray) -> float:
    """Dynamic Time Warping distance between two 3D trajectories.

    Args:
        seq_a: (T1, 3) trajectory.
        seq_b: (T2, 3) trajectory.

    Returns:
        dtw_distance: Scalar DTW distance.
    """
    T1, T2 = len(seq_a), len(seq_b)
    dtw = np.full((T1 + 1, T2 + 1), np.inf)
    dtw[0, 0] = 0.0
    for i in range(1, T1 + 1):
        for j in range(1, T2 + 1):
            cost = np.linalg.norm(seq_a[i - 1] - seq_b[j - 1])
            dtw[i, j] = cost + min(dtw[i - 1, j], dtw[i, j - 1], dtw[i - 1, j - 1])
    return float(dtw[T1, T2])


def r_squared(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Coefficient of determination R²."""
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    return float(1.0 - ss_res / (ss_tot + 1e-12))


def evaluate_reconstruction(results: List[Dict]) -> pd.DataFrame:
    """Summarise reconstruction quality across all strokes.

    Args:
        results: List of dicts with 'rmse_3d', 'beta_r2', 'elliptic_rmse_2d'.

    Returns:
        DataFrame with summary statistics.
    """
    df = pd.DataFrame(results)
    summary = df.describe().loc[["mean", "std", "min", "max"]]
    return summary


def classification_metrics(y_true: List, y_pred: List, labels: List[str]) -> Dict:
    """Compute precision, recall, F1, and confusion matrix.

    Args:
        y_true: Ground truth labels.
        y_pred: Predicted labels.
        labels: Label names.

    Returns:
        Dict with report string and confusion matrix.
    """
    report = classification_report(y_true, y_pred, target_names=labels)
    cm = confusion_matrix(y_true, y_pred)
    return {"report": report, "confusion_matrix": cm}
