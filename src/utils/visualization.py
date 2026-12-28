"""
Visualisation Utilities
=========================
Publication-quality figures for trajectory analysis and Beta-Elliptic fitting.
"""

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
from typing import List, Optional
from mpl_toolkits.mplot3d import Axes3D


PALETTE = ["#2E86AB", "#E84855", "#3BB273", "#F18F01", "#6B4226"]


def plot_trajectory_3d(
    trajectory: np.ndarray,
    strokes: Optional[List[np.ndarray]] = None,
    title: str = "3D Hand Trajectory",
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Plot a 3D trajectory, optionally coloured by strokes.

    Args:
        trajectory: (T, 3) full trajectory.
        strokes: Optional list of (T_i, 3) stroke arrays.
        title: Figure title.
        save_path: If given, save figure here.

    Returns:
        Matplotlib Figure.
    """
    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(111, projection="3d")

    if strokes:
        for i, s in enumerate(strokes):
            col = PALETTE[i % len(PALETTE)]
            ax.plot(s[:, 0], s[:, 1], s[:, 2], color=col,
                    linewidth=1.8, label=f"Stroke {i+1}")
            ax.scatter(s[0, 0], s[0, 1], s[0, 2], color=col, s=30, marker="o")
            ax.scatter(s[-1, 0], s[-1, 1], s[-1, 2], color=col, s=30, marker="^")
    else:
        ax.plot(trajectory[:, 0], trajectory[:, 1], trajectory[:, 2],
                color=PALETTE[0], linewidth=1.5)

    ax.set_xlabel("X (mm)")
    ax.set_ylabel("Y (mm)")
    ax.set_zlabel("Z (mm)")
    ax.set_title(title, fontsize=13, fontweight="bold")
    if strokes:
        ax.legend(fontsize=8)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig


def plot_velocity_fit(
    speed: np.ndarray,
    beta_result,
    fs: float,
    stroke_id: int = 0,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Plot observed vs Beta-fitted velocity profile for one stroke.

    Args:
        speed: (T,) observed speed (mm/s).
        beta_result: BetaFitResult object.
        fs: Sampling frequency.
        stroke_id: Stroke index for title.
        save_path: Optional save path.

    Returns:
        Matplotlib Figure.
    """
    from fitting.beta_fitter import beta_velocity_model

    T = len(speed)
    t_norm = np.linspace(0, 1, T)
    t_abs = np.linspace(beta_result.t_start, beta_result.t_end, T)

    fitted = beta_velocity_model(t_norm, beta_result.alpha,
                                  beta_result.beta_param, beta_result.amplitude)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(t_abs, speed, color="#2E86AB", linewidth=1.5, label="Observed speed")
    ax.plot(t_abs, fitted, color="#E84855", linewidth=2.0,
            linestyle="--", label=f"Beta fit (α={beta_result.alpha:.2f}, β={beta_result.beta_param:.2f})")
    ax.fill_between(t_abs, speed, fitted, alpha=0.15, color="#E84855")

    ax.set_xlabel("Time (s)", fontsize=11)
    ax.set_ylabel("Speed (mm/s)", fontsize=11)
    ax.set_title(f"Beta Velocity Fit — Stroke {stroke_id}  |  R²={beta_result.r_squared:.3f}",
                 fontsize=12, fontweight="bold")
    ax.legend()
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig


def plot_elliptic_fit(
    stroke_3d: np.ndarray,
    elliptic_result,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Plot 2D ellipse fit overlay and 3D reconstruction side by side.

    Args:
        stroke_3d: (T, 3) original stroke.
        elliptic_result: EllipticArcResult.
        save_path: Optional save path.

    Returns:
        Matplotlib Figure.
    """
    from fitting.elliptic_fitter import (
        project_to_plane, sample_elliptic_arc, project_to_3d
    )

    fig = plt.figure(figsize=(12, 5))
    gs = gridspec.GridSpec(1, 2)

    # ── Left: 2D plane projection ──────────────────────────────────────────
    ax2d = fig.add_subplot(gs[0])
    r = elliptic_result

    pts_2d = project_to_plane(stroke_3d, r.plane_origin, r.basis_u, r.basis_v)
    arc_2d = sample_elliptic_arc(r.center_2d[0], r.center_2d[1],
                                  r.a_axis, r.b_axis, r.angle,
                                  r.theta_start, r.theta_end, len(stroke_3d))
    full_ellipse = sample_elliptic_arc(r.center_2d[0], r.center_2d[1],
                                        r.a_axis, r.b_axis, r.angle,
                                        0, 2 * np.pi, 200)

    ax2d.plot(pts_2d[:, 0], pts_2d[:, 1], "o", color="#2E86AB",
              markersize=3, label="Observed (2D)")
    ax2d.plot(full_ellipse[:, 0], full_ellipse[:, 1], "--",
              color="#999999", linewidth=1, label="Full ellipse")
    ax2d.plot(arc_2d[:, 0], arc_2d[:, 1], "-", color="#E84855",
              linewidth=2, label="Fitted arc")
    ax2d.set_aspect("equal")
    ax2d.set_xlabel("U (mm)")
    ax2d.set_ylabel("V (mm)")
    ax2d.set_title(f"2D Elliptic Fit  |  RMSE={r.rmse_2d:.2f} mm", fontweight="bold")
    ax2d.legend(fontsize=8)

    # ── Right: 3D reconstruction ───────────────────────────────────────────
    ax3d = fig.add_subplot(gs[1], projection="3d")
    arc_3d = project_to_3d(arc_2d, r.plane_origin, r.basis_u, r.basis_v)

    ax3d.plot(stroke_3d[:, 0], stroke_3d[:, 1], stroke_3d[:, 2],
              "o-", color="#2E86AB", markersize=2, linewidth=1, label="Original")
    ax3d.plot(arc_3d[:, 0], arc_3d[:, 1], arc_3d[:, 2],
              "-", color="#E84855", linewidth=2.5, label="Reconstruction")
    ax3d.set_xlabel("X")
    ax3d.set_ylabel("Y")
    ax3d.set_zlabel("Z")
    ax3d.set_title(f"3D Reconstruction  |  RMSE={r.rmse_3d:.2f} mm", fontweight="bold")
    ax3d.legend(fontsize=8)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig


def plot_feature_comparison(
    features_group_a: np.ndarray,
    features_group_b: np.ndarray,
    feature_names: List[str],
    label_a: str = "Control",
    label_b: str = "Patient",
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Box plots comparing feature distributions between two groups.

    Args:
        features_group_a: (N_a, D) feature matrix.
        features_group_b: (N_b, D) feature matrix.
        feature_names: List of D feature name strings.
        label_a, label_b: Group labels.
        save_path: Optional save path.

    Returns:
        Matplotlib Figure.
    """
    D = len(feature_names)
    fig, axes = plt.subplots(2, (D + 1) // 2, figsize=(14, 6))
    axes = axes.flatten()

    for i, (name, ax) in enumerate(zip(feature_names, axes)):
        data = [features_group_a[:, i], features_group_b[:, i]]
        bp = ax.boxplot(data, patch_artist=True,
                        boxprops=dict(facecolor="#2E86AB", alpha=0.6),
                        medianprops=dict(color="#E84855", linewidth=2))
        bp["boxes"][1].set_facecolor("#3BB273")
        ax.set_xticks([1, 2])
        ax.set_xticklabels([label_a, label_b])
        ax.set_title(name, fontsize=9, fontweight="bold")
        ax.grid(axis="y", alpha=0.4)

    for j in range(D, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("Kinematic Feature Comparison", fontsize=13, fontweight="bold")
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig
