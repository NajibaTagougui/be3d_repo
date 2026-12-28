"""End-to-end Beta-Elliptic decomposition of a 3D trajectory."""
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np

from fitting.beta_fitter import (BetaFitResult, BetaVelocityFitter, beta_skewness, peak_time)
from fitting.elliptic_fitter import ArcFit, EllipticArcFitter, reconstruct
from kinematics.compute import (StrokeSegmenter, compute_acceleration, compute_curvature, compute_speed,
                                compute_velocity, min_jerk_distance, power_law_fit)
from utils.signal import butterworth_filter

FEATURE_GROUPS = {
    "timing": ["alpha", "beta", "t_peak", "sym", "skew", "log_amp", "duration"],
    "geometry": ["a", "b", "ecc", "sweep", "path_len", "planarity"],
}
AGG_NAMES = ([f"{k}_{s}" for g in FEATURE_GROUPS.values() for k in g for s in ("mean", "std")]
             + ["n_strokes", "total_duration", "line_frac", "beta_r2_mean"])
GROUP_COLUMNS = {
    "timing": [n for n in AGG_NAMES if n.rsplit("_", 1)[0] in FEATURE_GROUPS["timing"]],
    "geometry": [n for n in AGG_NAMES if n.rsplit("_", 1)[0] in FEATURE_GROUPS["geometry"]]
                + ["line_frac"],
    "count": ["n_strokes", "total_duration"],
}
GROUP_COLUMNS["all"] = AGG_NAMES


@dataclass
class StrokeResult:
    start: int
    end: int
    points: np.ndarray
    beta: BetaFitResult
    arc: ArcFit
    recon: Optional[np.ndarray]
    st_rmse: float          # time-aligned reconstruction RMSE (mm)
    feats: Dict[str, float]
    speed: np.ndarray = None  # stroke speed slice (mm/s)


class BetaEllipticPipeline:
    """Filter -> segment -> per-stroke Beta + elliptic fits -> reconstruction + features."""

    def __init__(self, fs: float, cutoff_hz: Optional[float] = 10.0, rel_prominence: float = 0.10,
                 min_stroke_s: float = 0.12, plane_method: str = "svd") -> None:
        self.fs = fs
        self.cutoff_hz = cutoff_hz
        self.segmenter = StrokeSegmenter(fs, rel_prominence, min_stroke_s)
        self.beta_fitter = BetaVelocityFitter()
        self.arc_fitter = EllipticArcFitter(plane_method=plane_method)

    def run(self, traj: np.ndarray) -> List[StrokeResult]:
        x = butterworth_filter(traj, self.cutoff_hz, self.fs) if self.cutoff_hz else traj
        vel = compute_velocity(x, self.fs)
        speed = compute_speed(vel)
        curv = compute_curvature(vel, compute_acceleration(vel, self.fs))
        out = []
        for s, e in self.segmenter.boundaries(speed):
            pts, sp = x[s:e + 1], speed[s:e + 1]
            beta = self.beta_fitter.fit(sp, self.fs)
            arc = self.arc_fitter.fit(pts)
            recon, st = None, float("nan")
            if beta.success and arc.kind != "failed":
                recon = reconstruct(arc, beta.alpha, beta.beta_param, len(pts))
                st = float(np.sqrt(np.mean(np.sum((recon - pts) ** 2, axis=1))))
            feats = self._stroke_feats(beta, arc, st)
            feats["mj_dist"] = min_jerk_distance(beta.alpha, beta.beta_param) if beta.success else float("nan")
            feats["pl_slope"], feats["pl_r2"] = (power_law_fit(sp, curv[s:e + 1]) if arc.kind == "ellipse"
                                                 else (float("nan"), float("nan")))
            pk = float(sp.max()) + 1e-9
            tr_s, tr_e = float(sp[0] / pk > 0.3), float(sp[-1] / pk > 0.3)
            hit = bool(beta.success and (min(beta.alpha, beta.beta_param) < self.beta_fitter.lo + 0.02
                                         or max(beta.alpha, beta.beta_param) > self.beta_fitter.hi - 0.1))
            feats.update(trunc_start=tr_s, trunc_end=tr_e, bound_hit=float(hit),
                         clean=float(beta.success and not (tr_s or tr_e or hit) and beta.r_squared > 0.95))
            out.append(StrokeResult(s, e, pts, beta, arc, recon, st, feats, sp))
        return out

    @staticmethod
    def _stroke_feats(beta: BetaFitResult, arc: ArcFit, st: float) -> Dict[str, float]:
        f = {k: float("nan") for g in FEATURE_GROUPS.values() for k in g}
        if beta.success:
            a, b = beta.alpha, beta.beta_param
            f.update(alpha=a, beta=b, t_peak=peak_time(a, b), sym=a / b, skew=beta_skewness(a, b),
                     log_amp=float(np.log(beta.amplitude + 1e-9)), duration=beta.duration)
        if arc.kind != "failed":
            f.update(a=arc.a, b=arc.b, ecc=float(np.sqrt(max(0.0, 1 - (arc.b / arc.a) ** 2))),
                     sweep=abs(arc.sweep), path_len=arc.length, planarity=arc.planarity)
        f.update(is_line=float(arc.kind == "line"), beta_r2=beta.r_squared, st_rmse=st,
                 path_rmse=arc.path_rmse)
        return f

    @staticmethod
    def feature_vector(results: List[StrokeResult], fs: float, clean_only: bool = False) -> np.ndarray:
        """Fixed-length (len(AGG_NAMES),) vector; NaN if nothing could be fitted.

        clean_only: use only strokes that are not truncated at an edge, not at a Beta-parameter bound and
        well fitted (R^2 > 0.95). Default False keeps all strokes.
        """
        v = np.full(len(AGG_NAMES), np.nan)
        ok = [r for r in results if r.beta.success and r.arc.kind != "failed"
              and (not clean_only or r.feats["clean"] > 0.5)]
        if not ok:
            return v
        d: Dict[str, float] = {}
        for g in FEATURE_GROUPS.values():
            for k in g:
                col = np.array([r.feats[k] for r in ok], dtype=float)
                d[f"{k}_mean"], d[f"{k}_std"] = float(np.mean(col)), float(np.std(col))
        d["n_strokes"] = float(len(ok))
        d["total_duration"] = float(sum(r.feats["duration"] for r in ok))
        d["line_frac"] = float(np.mean([r.feats["is_line"] for r in ok]))
        d["beta_r2_mean"] = float(np.mean([r.feats["beta_r2"] for r in ok]))
        return np.array([d[n] for n in AGG_NAMES])

    @staticmethod
    def neuro_summary(results: List[StrokeResult], clean_only: bool = False) -> Dict[str, float]:
        """Median hypothesis-driven descriptors over a trajectory's strokes (NaN-safe)."""
        if clean_only:
            results = [r for r in results if r.feats["clean"] > 0.5]
        med = lambda k: float(np.nanmedian([r.feats[k] for r in results] or [np.nan])) if any(
            np.isfinite(r.feats[k]) for r in results) else float("nan")
        return {"mj_dist": med("mj_dist"), "pl_slope": med("pl_slope"), "pl_r2": med("pl_r2")}
