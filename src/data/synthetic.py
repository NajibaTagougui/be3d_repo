"""Synthetic Beta-Elliptic trajectories with ground truth, plus an in-silico parkinsonian mode.

IMPORTANT: ``pd_severity`` > 0 applies *assumed* motor changes (slowing, hypokinesia with a
sequence effect, prolonged deceleration, fragmentation, 4-6 Hz tremor). The parameter values are
illustrative design choices, NOT calibrated to patient data. Results on this generator measure
how identifiable the changes are with the proposed features; they are not clinical evidence.
"""
from typing import Dict, List
import numpy as np
from scipy.stats import beta as beta_dist, norm


def _rand_rotation(rng: np.random.Generator) -> np.ndarray:
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1
    return q


def _beta_prog(alpha, beta):
    return lambda t: beta_dist.cdf(t, alpha, beta)


def _ln_params(rng, s):
    """Lognormal stroke profile in normalised time: (mode, sigma, t0); PD = earlier peak, longer tail."""
    m = rng.uniform(0.3, 0.5) * (1 - 0.35 * s)
    sg = min(rng.uniform(0.2, 0.35) * (1 + 0.4 * s), 0.6)
    return m, sg, -rng.uniform(0.02, 0.08)


def _ln_prog(m, sg, t0):
    mu = np.log(m - t0) + sg ** 2
    F = lambda t: norm.cdf((np.log(np.asarray(t) - t0) - mu) / sg)
    return lambda t: (F(t) - F(0.0)) / (F(1.0) - F(0.0))


def _arc_piece(c, u, v, a, b, th0, sweep, T, fs, prog):
    """n+1 samples of an elliptic arc whose arc-length progress follows prog(t), t in [0,1]."""
    n = max(int(round(T * fs)), 8)
    th = th0 + sweep * np.linspace(0, 1, 2000)
    pts = c + a * np.cos(th)[:, None] * u + b * np.sin(th)[:, None] * v
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    target = prog(np.arange(n + 1) / n) * s[-1]
    out = np.stack([np.interp(target, s, pts[:, k]) for k in range(3)], axis=1)
    return out, n, float(s[-1])


def generate_trajectory(n_strokes: int = 4, fs: float = 100.0, noise_std: float = 0.5,
                        pd_severity: float = 0.0, seed: int = 0, profile: str = "beta") -> Dict:
    """Generate a connected multi-stroke 3D trajectory (mm) with ground-truth stroke parameters.

    profile: 'beta' (default) or 'lognormal' speed-profile family for every stroke.
    """
    rng = np.random.default_rng(seed)
    s = float(pd_severity)
    pieces: List[np.ndarray] = []
    gt: List[Dict] = []
    pos = np.zeros(3)
    for k in range(n_strokes):
        T = rng.uniform(0.35, 0.8) * (1 + 0.8 * s)
        alpha = rng.uniform(2.0, 4.5)
        beta = rng.uniform(2.0, 4.5) * (1 + 0.8 * s)          # prolonged deceleration
        a = rng.uniform(50, 120) * max(0.4, 1 - 0.35 * s - 0.06 * s * k)  # hypokinesia + sequence effect
        b = a * rng.uniform(0.3, 0.9)
        sweep = rng.uniform(0.7 * np.pi, 1.5 * np.pi) * rng.choice([-1, 1])
        th0 = rng.uniform(0, 2 * np.pi)
        rot = _rand_rotation(rng)
        u, v = rot[:, 0], rot[:, 1]
        c = pos - (a * np.cos(th0) * u + b * np.sin(th0) * v)
        ln = profile == "lognormal"
        prof = _ln_params(rng, s) if ln else (alpha, beta)
        parts = [(th0, sweep, T, prof)]
        if rng.random() < 0.7 * s:                            # fragmentation into two sub-strokes
            f = rng.uniform(0.4, 0.6)
            p1 = _ln_params(rng, s) if ln else (rng.uniform(2, 4), rng.uniform(2, 4))
            p2 = _ln_params(rng, s) if ln else (rng.uniform(2, 4), rng.uniform(2, 4))
            parts = [(th0, f * sweep, f * T, p1), (th0 + f * sweep, (1 - f) * sweep, (1 - f) * T, p2)]
        for (t0, sw, Tp, pr) in parts:
            prog = _ln_prog(*pr) if ln else _beta_prog(*pr)
            pts, n, L = _arc_piece(c, u, v, a, b, t0, sw, Tp, fs, prog)
            pieces.append(pts[:-1])
            pos = pts[-1]
            al, be = (float("nan"), float("nan")) if ln else pr
            gt.append(dict(alpha=al, beta=be, a=a, b=b, sweep=abs(sw), duration=n / fs, length=L, n=n,
                           t_peak=(pr[0] if ln else (al - 1) / (al + be - 2)), normal=np.cross(u, v)))
    pieces.append(pos[None, :])
    x = np.concatenate(pieces)
    starts = np.cumsum([0] + [g["n"] for g in gt])
    for g, st in zip(gt, starts[:-1]):
        g["start"], g["end"] = int(st), int(st + g["n"])
    if s > 0:                                                  # 4-6 Hz tremor
        t = np.arange(len(x)) / fs
        d = rng.normal(size=3)
        d /= np.linalg.norm(d)
        x = x + 1.5 * s * np.sin(2 * np.pi * rng.uniform(4, 6) * t + rng.uniform(0, 2 * np.pi))[:, None] * d
    x = x + rng.normal(0, noise_std, x.shape)
    return {"trajectory": x, "fs": fs, "gt": gt, "gt_boundaries": [int(b) for b in starts[1:-1]],
            "pd_severity": s, "profile": profile}
