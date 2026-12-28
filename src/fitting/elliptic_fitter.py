"""Planar elliptic-arc fitting for a 3D stroke, with a straight-line fallback.

Pipeline: SVD plane -> 2D projection -> numerically stable direct ellipse fit
(Halir & Flusser 1998, a stable variant of Fitzgibbon et al. 1999) -> arc sweep from
unwrapped per-point angles -> model selection against a straight chord.
Reconstruction is time-warped by the fitted Beta profile (arc length follows the Beta CDF).
"""
from dataclasses import dataclass, field
from typing import Optional, Tuple
import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import beta as beta_dist


@dataclass
class ArcFit:
    kind: str = "failed"                 # 'ellipse' | 'line' | 'failed'
    origin: np.ndarray = None
    u: np.ndarray = None
    v: np.ndarray = None
    normal: np.ndarray = None
    center: np.ndarray = None            # 2D
    a: float = float("nan")              # semi-major (line: half chord)
    b: float = 0.0                       # semi-minor (line: 0)
    rot: np.ndarray = None               # 2x2, columns = major/minor directions
    theta0: float = 0.0
    sweep: float = 0.0
    p0: np.ndarray = None
    p1: np.ndarray = None
    length: float = float("nan")         # arc length (mm)
    planarity: float = float("nan")      # out-of-plane RMS (mm)
    path_rmse: float = float("inf")      # point-to-curve RMSE (mm)


def estimate_plane(points: np.ndarray, method: str = "svd"):
    """Best-fit plane: (origin, normal, u, v).

    'svd' (default): least-squares plane through the centroid.
    'three_point': plane through the first point, the last point and the point farthest from their
    chord, as in the direct estimation used by Deep-BEJT (Ghabri et al.), which avoids a regression.
    """
    if method == "three_point":
        p0, p1 = points[0], points[-1]
        d = p1 - p0
        n = np.linalg.norm(d)
        if n > 1e-9:
            d = d / n
            off = (points - p0) - np.outer((points - p0) @ d, d)
            j = int(np.argmax(np.linalg.norm(off, axis=1)))
            normal = np.cross(d, points[j] - p0)
            if np.linalg.norm(normal) > 1e-9:
                normal = normal / np.linalg.norm(normal)
                return p0.copy(), normal, d, np.cross(normal, d)
    origin = points.mean(axis=0)
    _, _, vt = np.linalg.svd(points - origin, full_matrices=False)
    return origin, vt[2], vt[0], vt[1]


def fit_ellipse_direct(p: np.ndarray):
    """Direct least-squares ellipse fit. Returns (center, a, b, rot) or None."""
    mu = p.mean(axis=0)
    sc = float(np.abs(p - mu).max()) + 1e-12
    x, y = ((p - mu) / sc).T
    d1 = np.column_stack([x * x, x * y, y * y])
    d2 = np.column_stack([x, y, np.ones_like(x)])
    s1, s2, s3 = d1.T @ d1, d1.T @ d2, d2.T @ d2
    try:
        t = -np.linalg.solve(s3, s2.T)
        m = s1 + s2 @ t
        m = np.array([m[2] / 2, -m[1], m[0] / 2])
        _, vec = np.linalg.eig(m)
    except np.linalg.LinAlgError:
        return None
    vec = np.real(vec)
    cond = 4 * vec[0] * vec[2] - vec[1] ** 2
    ok = np.where(cond > 0)[0]
    if len(ok) == 0:
        return None
    a1 = vec[:, ok[np.argmax(cond[ok])]]
    A, B, C, D, E, F = np.concatenate([a1, t @ a1])
    Q = np.array([[A, B / 2], [B / 2, C]])
    dvec = np.array([D, E])
    try:
        qi = np.linalg.inv(Q)
    except np.linalg.LinAlgError:
        return None
    c0 = -0.5 * qi @ dvec
    c = 0.25 * dvec @ qi @ dvec - F
    if abs(c) < 1e-14:
        return None
    ev, evec = np.linalg.eigh(Q / c)
    if np.any(ev <= 0):
        return None
    axes = 1.0 / np.sqrt(ev)
    return c0 * sc + mu, float(axes[0] * sc), float(axes[1] * sc), evec[:, [0, 1]]


def _angles(p2: np.ndarray, center, a, b, rot) -> np.ndarray:
    loc = (p2 - center) @ rot
    return np.unwrap(np.arctan2(loc[:, 1] / b, loc[:, 0] / a))


def _dense_arc(fit: ArcFit, n: int = 800) -> Tuple[np.ndarray, np.ndarray]:
    """Dense 3D samples along the arc and their cumulative arc length."""
    if fit.kind == "line":
        pts = fit.p0 + np.linspace(0, 1, n)[:, None] * (fit.p1 - fit.p0)
    else:
        th = fit.theta0 + fit.sweep * np.linspace(0, 1, n)
        loc = np.stack([fit.a * np.cos(th), fit.b * np.sin(th)], axis=1)
        p2 = fit.center + loc @ fit.rot.T
        pts = fit.origin + p2[:, :1] * fit.u + p2[:, 1:2] * fit.v
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    return pts, s


def reconstruct(fit: ArcFit, alpha: float, beta: float, n: int) -> np.ndarray:
    """n-sample reconstruction; progress along the arc follows the Beta CDF."""
    pts, s = _dense_arc(fit)
    target = beta_dist.cdf(np.linspace(0, 1, n), alpha, beta) * s[-1]
    return np.stack([np.interp(target, s, pts[:, k]) for k in range(3)], axis=1)


def _path_rmse(points: np.ndarray, fit: ArcFit) -> float:
    dense, _ = _dense_arc(fit, 1500)
    d, _ = cKDTree(dense).query(points)
    return float(np.sqrt(np.mean(d ** 2)))


class EllipticArcFitter:
    """Fit an elliptic arc (or a line when the ellipse is not justified) to a 3D stroke."""

    def __init__(self, min_points: int = 8, line_margin: float = 0.8,
                 max_axis_ratio: float = 25.0, plane_method: str = "svd") -> None:
        self.plane_method = plane_method
        self.min_points = min_points
        self.line_margin = line_margin
        self.max_axis_ratio = max_axis_ratio

    def fit(self, stroke: np.ndarray) -> ArcFit:
        if len(stroke) < self.min_points:
            return ArcFit()
        origin, normal, u, v = estimate_plane(stroke, self.plane_method)
        planarity = float(np.sqrt(np.mean(((stroke - origin) @ normal) ** 2)))
        chord = float(np.linalg.norm(stroke[-1] - stroke[0]))
        line = ArcFit("line", origin, u, v, normal, a=chord / 2, b=0.0, p0=stroke[0].copy(),
                      p1=stroke[-1].copy(), length=chord, planarity=planarity)
        line.path_rmse = _path_rmse(stroke, line)

        p2 = np.stack([(stroke - origin) @ u, (stroke - origin) @ v], axis=1)
        sol = fit_ellipse_direct(p2)
        if sol is None:
            return line
        center, a, b, rot = sol
        if a / b > self.max_axis_ratio or a > 20 * max(chord, 1e-6):
            return line
        th = _angles(p2, center, a, b, rot)
        sweep = float(th[-1] - th[0])
        if abs(sweep) > 2 * np.pi or abs(sweep) < 1e-3:
            return line
        ell = ArcFit("ellipse", origin, u, v, normal, center, a, b, rot, float(th[0]), sweep,
                     planarity=planarity)
        _, s = _dense_arc(ell)
        ell.length = float(s[-1])
        ell.path_rmse = _path_rmse(stroke, ell)
        return ell if ell.path_rmse <= self.line_margin * line.path_rmse else line
