"""Experiment 1: recovery of planted Beta-Elliptic parameters on healthy synthetic data.

Usage: python experiments/scripts/validate_recovery.py [--n 200]
Writes experiments/results/validation.json and paper/generated/validation_table.tex
"""
import argparse, json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from data.synthetic import generate_trajectory
from models.pipeline import BetaEllipticPipeline


def iou(a, b):
    inter = max(0, min(a[1], b[1]) - max(a[0], b[0]))
    return inter / (max(a[1], b[1]) - min(a[0], b[0]) + 1e-9)


def one_level(noise, n, fs=100.0):
    cnt = {3: [0, 0, 0], 6: [0, 0, 0]}   # tolerance (samples) -> tp, fp, fn
    exact = 0
    rec = {k: [] for k in ["alpha", "beta", "t_peak", "duration", "a", "b", "sweep", "normal_deg",
                           "st_rmse", "path_rmse", "beta_r2", "is_ellipse"]}
    n_matched = n_gt = 0
    for i in range(n):
        rng = np.random.default_rng(10_000 + i)
        s = generate_trajectory(int(rng.integers(3, 7)), fs, noise, 0.0, seed=i)
        res = BetaEllipticPipeline(fs).run(s["trajectory"])
        det = [r.start for r in res[1:]]
        gtb = s["gt_boundaries"]
        for tol, c in cnt.items():
            hit = sum(any(abs(d - g) <= tol for d in det) for g in gtb)
            c[0] += hit; c[2] += len(gtb) - hit
            c[1] += sum(not any(abs(d - g) <= tol for g in gtb) for d in det)
        exact += int(len(res) == len(s["gt"]))
        n_gt += len(s["gt"])
        for g in s["gt"]:
            cand = [(iou((g["start"], g["end"]), (r.start, r.end)), r) for r in res]
            q, r = max(cand, key=lambda c: c[0])
            if q < 0.5 or not r.beta.success or r.arc.kind == "failed":
                continue
            n_matched += 1
            rec["alpha"].append(abs(r.beta.alpha - g["alpha"]) / g["alpha"])
            rec["beta"].append(abs(r.beta.beta_param - g["beta"]) / g["beta"])
            rec["t_peak"].append(abs(r.feats["t_peak"] - g["t_peak"]))
            rec["duration"].append(abs(r.beta.duration - g["duration"]) / g["duration"])
            rec["st_rmse"].append(r.st_rmse); rec["path_rmse"].append(r.arc.path_rmse)
            rec["beta_r2"].append(r.beta.r_squared)
            rec["is_ellipse"].append(float(r.arc.kind == "ellipse"))
            if r.arc.kind == "ellipse":
                rec["a"].append(abs(r.arc.a - g["a"]) / g["a"])
                rec["b"].append(abs(r.arc.b - g["b"]) / g["b"])
                rec["sweep"].append(abs(abs(r.arc.sweep) - g["sweep"]))
                c = abs(float(np.dot(r.arc.normal, g["normal"])))
                rec["normal_deg"].append(float(np.degrees(np.arccos(min(1.0, c)))))
    f1 = {}
    for tol, (tp, fp, fn) in cnt.items():
        p, r_ = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
        f1[tol] = 2 * p * r_ / (p + r_ + 1e-12)
    med = lambda k: float(np.median(rec[k]))
    return dict(noise_mm=noise, n_traj=n, boundary_f1_tol3=f1[3], boundary_f1_tol6=f1[6], count_exact=exact / n,
                stroke_match_rate=n_matched / n_gt,
                alpha_relerr_med=med("alpha"), beta_relerr_med=med("beta"),
                t_peak_abserr_med=med("t_peak"), duration_relerr_med=med("duration"),
                a_relerr_med=med("a"), b_relerr_med=med("b"), sweep_abserr_rad_med=med("sweep"),
                normal_err_deg_med=med("normal_deg"), st_rmse_med=med("st_rmse"),
                st_rmse_p90=float(np.percentile(rec["st_rmse"], 90)),
                path_rmse_med=med("path_rmse"), beta_r2_med=med("beta_r2"),
                ellipse_frac=float(np.mean(rec["is_ellipse"])))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=200)
    n = ap.parse_args().n
    out = [one_level(nz, n) for nz in (0.0, 0.5, 1.0, 2.0)]
    (ROOT / "experiments/results").mkdir(parents=True, exist_ok=True)
    (ROOT / "experiments/results/validation.json").write_text(json.dumps(out, indent=2))
    for r in out:
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
