"""Experiment 2: in-silico parkinsonian sensitivity analysis (SIMULATED data, not patients).

Healthy synthetic (severity 0) vs synthetic with assumed PD-like changes. Run under two generators
whose stroke speed profiles are Beta-shaped or lognormal-shaped, so neither model family is favoured
by construction. Feature sets: BE (Beta + ellipse), sigma-lognormal (lognormal profile + the same
geometry), and non-segmented global kinematics. Because the changes are built into the generators,
this tests identifiability of effects -- it is NOT clinical validation.
"""
import argparse, json, sys, warnings
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from data.synthetic import generate_trajectory
from fitting.lognormal_fitter import LogNormalVelocityFitter
from kinematics.compute import BASELINE_NAMES, baseline_features
from models.pipeline import AGG_NAMES, GROUP_COLUMNS, BetaEllipticPipeline
from utils.signal import butterworth_filter

FS, NOISE = 100.0, 0.5
SLN_KEYS = ["log_amp", "mu", "sigma", "t0", "t_peak", "duration"]
SLN_NAMES = [f"ln_{k}_{s}" for k in SLN_KEYS for s in ("mean", "std")] + ["ln_r2_mean"]
LNFIT = LogNormalVelocityFitter()


def sln_vector(results):
    """Per-trajectory lognormal-profile features, computed on the same segmentation as BE."""
    rows, r2 = [], []
    for r in results:
        f = LNFIT.fit(r.speed, FS)
        if f.success or np.isfinite(f.r_squared):
            rows.append([np.log(f.amplitude + 1e-9), f.mu, f.sigma, f.t0, f.mode, f.duration]); r2.append(f.r_squared)
    if not rows:
        return np.full(len(SLN_NAMES), np.nan), np.nan
    a = np.array(rows)
    v = np.concatenate([np.ravel(np.column_stack([a.mean(0), a.std(0)])), [np.mean(r2)]])
    return v, float(np.median(r2))


def featurize(profile, severity, n, seed0):
    be, base, sln, r2b, r2l = [], [], [], [], []
    pipe = BetaEllipticPipeline(FS)
    for i in range(n):
        rng = np.random.default_rng(seed0 + i)
        s = generate_trajectory(int(rng.integers(3, 7)), FS, NOISE, severity, seed=seed0 + i, profile=profile)
        res = pipe.run(s["trajectory"])
        be.append(pipe.feature_vector(res, FS))
        base.append([baseline_features(butterworth_filter(s["trajectory"], 10.0, FS), FS)[k] for k in BASELINE_NAMES])
        v, m = sln_vector(res)
        sln.append(v); r2l.append(m)
        r2b.append(np.median([r.beta.r_squared for r in res if np.isfinite(r.beta.r_squared)] or [np.nan]))
    return np.array(be), np.array(base), np.array(sln), float(np.nanmedian(r2b)), float(np.nanmedian(r2l))


def auc(X, y, seed=0):
    ok = np.isfinite(X).all(axis=1)
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=seed)
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
    sc = cross_val_score(clf, X[ok], y[ok], cv=cv, scoring="roc_auc")
    return float(sc.mean()), float(sc.std()), int((~ok).sum())


def run_profile(profile, n_healthy, n_pd, levels, seed_base):
    data = {0.0: featurize(profile, 0.0, n_healthy, seed_base)}
    for k, s in enumerate(levels):
        data[s] = featurize(profile, s, n_pd, seed_base + 10_000 + 1000 * k)
    sev = np.concatenate([[s] * len(v[0]) for s, v in data.items()])
    stack = lambda j: np.vstack([v[j] for v in data.values()])
    corr = {}
    for names, M in ((AGG_NAMES, stack(0)), (BASELINE_NAMES, stack(1)), (SLN_NAMES, stack(2))):
        for j, nm in enumerate(names):
            ok = np.isfinite(M[:, j])
            corr[nm] = float(spearmanr(M[ok, j], sev[ok])[0]) if ok.sum() > 10 else float("nan")
    sln_time = list(range(0, len(SLN_NAMES) - 1)) + [len(SLN_NAMES) - 1]
    be_geo = [AGG_NAMES.index(c) for c in GROUP_COLUMNS["geometry"] + GROUP_COLUMNS["count"]]
    sets = {
        "BE (all)": lambda d: d[0][:, [AGG_NAMES.index(c) for c in GROUP_COLUMNS["all"]]],
        "BE timing (Beta)": lambda d: d[0][:, [AGG_NAMES.index(c) for c in GROUP_COLUMNS["timing"]]],
        "BE geometry (ellipse)": lambda d: d[0][:, [AGG_NAMES.index(c) for c in GROUP_COLUMNS["geometry"]]],
        "Stroke count/duration": lambda d: d[0][:, [AGG_NAMES.index(c) for c in GROUP_COLUMNS["count"]]],
        "Global kinematics": lambda d: d[1],
        "BE + global": lambda d: np.hstack([d[0], d[1]]),
        "SLN timing (lognormal)": lambda d: d[2],
        "SLN (all)": lambda d: np.hstack([d[2], d[0][:, be_geo]]),
    }
    res = {}
    for s in levels:
        d = tuple(np.vstack([data[0.0][j], data[s][j]]) for j in range(3))
        y = np.r_[np.zeros(len(data[0.0][0])), np.ones(len(data[s][0]))]
        res[str(s)] = {}
        for nm, fn in sets.items():
            m, sd, dr = auc(fn(d), y)
            res[str(s)][nm] = dict(auc=m, sd=sd, dropped=dr)
            print(f"[{profile}] sev {s:.2f}  {nm:24s} AUC {m:.3f} +/- {sd:.3f}  (dropped {dr})", flush=True)
    return dict(spearman=corr, auc=res,
                healthy_fit_r2=dict(beta=data[0.0][3], lognormal=data[0.0][4]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_healthy", type=int, default=300)
    ap.add_argument("--n_pd", type=int, default=150)
    a = ap.parse_args()
    warnings.filterwarnings("ignore")
    levels = [0.05, 0.10, 0.15, 0.25, 0.5, 1.0]
    out = dict(n_healthy=a.n_healthy, n_pd=a.n_pd, noise_mm=NOISE,
               beta_generator=run_profile("beta", a.n_healthy, a.n_pd, levels, 50_000),
               lognormal_generator=run_profile("lognormal", a.n_healthy, a.n_pd, levels, 150_000))
    (ROOT / "experiments/results/pd_sensitivity.json").write_text(json.dumps(out, indent=2))
    print("fit R2 (healthy, median):", {k: out[k]["healthy_fit_r2"] for k in ("beta_generator", "lognormal_generator")})
