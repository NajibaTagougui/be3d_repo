"""Experiment 5: plane estimation, least-squares SVD (ours) vs three-point (BEJT-style), same everything else.

Healthy synthetic strokes with planted planes; metrics over matched strokes (temporal IoU >= 0.5).
"""
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from data.synthetic import generate_trajectory
from models.pipeline import BetaEllipticPipeline


def iou(a, b):
    return max(0, min(a[1], b[1]) - max(a[0], b[0])) / (max(a[1], b[1]) - min(a[0], b[0]) + 1e-9)


def run(method, noise, n=200, fs=100.0):
    pipe = BetaEllipticPipeline(fs, plane_method=method)
    ang, st, ell, a_err = [], [], [], []
    for i in range(n):
        rng = np.random.default_rng(10_000 + i)
        s = generate_trajectory(int(rng.integers(3, 7)), fs, noise, 0.0, seed=i)
        res = pipe.run(s["trajectory"])
        for g in s["gt"]:
            q, r = max(((iou((g["start"], g["end"]), (r.start, r.end)), r) for r in res), key=lambda c: c[0])
            if q < 0.5 or not r.beta.success or r.arc.kind == "failed":
                continue
            ell.append(float(r.arc.kind == "ellipse")); st.append(r.st_rmse)
            if r.arc.kind == "ellipse":
                ang.append(float(np.degrees(np.arccos(min(1.0, abs(float(np.dot(r.arc.normal, g["normal"]))))))))
                a_err.append(abs(r.arc.a - g["a"]) / g["a"])
    return dict(method=method, noise_mm=noise, normal_err_deg_med=float(np.median(ang)),
                normal_err_deg_p90=float(np.percentile(ang, 90)), a_relerr_med=float(np.median(a_err)),
                st_rmse_med=float(np.nanmedian(st)), st_rmse_p90=float(np.nanpercentile(st, 90)),
                ellipse_frac=float(np.mean(ell)), n_strokes=len(st))


if __name__ == "__main__":
    out = [run(m, nz) for nz in (0.0, 0.5, 1.0, 2.0) for m in ("svd", "three_point")]
    (ROOT / "experiments/results/plane_compare.json").write_text(json.dumps(out, indent=2))
    for r in out:
        print(f"noise {r['noise_mm']:.1f} {r['method']:11s} normal err med {r['normal_err_deg_med']:6.2f} deg (p90 {r['normal_err_deg_p90']:6.2f}) | "
              f"a err {100*r['a_relerr_med']:5.1f}% | RMSE med {r['st_rmse_med']:5.2f} mm (p90 {r['st_rmse_p90']:5.2f}) | ellipse {100*r['ellipse_frac']:.0f}%")
