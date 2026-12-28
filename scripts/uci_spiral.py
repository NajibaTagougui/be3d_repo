"""Experiment 6: PD vs control on the UCI spiral tablet data (REAL patient data), with batch-confound controls.

    python experiments/scripts/uci_spiral.py --root /path/to/unzipped_dataset

Stages: (1) audit by batch, (2) per-recording features, (3) subject-level leave-one-subject-out classification with
bootstrap CIs and permutation p-values, (4) controls: pd_hw vs pd_new (both PD) and an acquisition-only classifier.
Primary analysis (fixed before looking at results): BE-all vs global kinematics, all patients vs controls, both tests.
Everything else is exploratory.
"""
import argparse, json, sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from data.uci_spiral import iter_recordings
from kinematics.compute import BASELINE_NAMES, sparc, tremor_band_fraction, compute_speed, compute_velocity, compute_jerk, compute_acceleration
from models.pipeline import AGG_NAMES, GROUP_COLUMNS, BetaEllipticPipeline
from pd_sensitivity import SLN_NAMES, sln_vector   # lognormal-profile features (same script dir)
from shortcut_audit import hat_matrix, loo_auc_test, loo_scores, ridge_predict

FS, CUTOFF = 100.0, 12.0
PRESS_NAMES = ["p_mean", "p_std", "p_cv", "grip_mean", "grip_std"]
ACQ_NAMES = ["dt_native_ms", "dup_frac"]


def baseline_multi(segs, fs):
    """Global kinematics over contiguous segments (duration-weighted means for spectral/jerk measures)."""
    from utils.signal import butterworth_filter
    dur = path = 0.0; peak = 0.0; sp_l, nj_l, tr_l, w = [], [], [], []
    for x in segs:
        xf = butterworth_filter(x, CUTOFF, fs)
        v = compute_velocity(xf, fs); s = compute_speed(v); j = compute_jerk(compute_acceleration(v, fs), fs)
        d = (len(x) - 1) / fs; L = float(np.linalg.norm(np.diff(xf, axis=0), axis=1).sum())
        nj = np.sqrt(0.5 * np.trapezoid((j ** 2).sum(1), dx=1 / fs) * d ** 5 / (L ** 2 + 1e-9))
        dur += d; path += L; peak = max(peak, float(s.max()))
        sp_l.append(sparc(s, fs)); nj_l.append(np.log(nj + 1e-9)); tr_l.append(tremor_band_fraction(s, fs)); w.append(d)
    w = np.array(w) / sum(w)
    return {"duration": dur, "path_len": path, "peak_speed": peak, "mean_speed": path / dur, "mean_over_peak": path / dur / (peak + 1e-9),
            "sparc": float(np.dot(w, sp_l)), "log_norm_jerk": float(np.dot(w, nj_l)), "tremor_frac": float(np.dot(w, tr_l))}


def features(root, fs=FS):
    pipe = BetaEllipticPipeline(fs, cutoff_hz=CUTOFF)
    rows = []
    for rec in iter_recordings(root, tests=(0, 1), fs_out=fs):
        res = [r for seg in rec["segments"] for r in pipe.run(seg)]
        be = pipe.feature_vector(res, fs)
        bl = baseline_multi(rec["segments"], fs)
        sln, _ = sln_vector(res)
        p, g = rec["pressure"], rec["grip"]
        row = dict(subject=rec["subject"], group=rec["group"], label=rec["label"], test=rec["test"], n_strokes_all=len(res))
        row.update(dict(zip(AGG_NAMES, be))); row.update(dict(zip(SLN_NAMES, sln))); row.update({f"bl_{k}": bl[k] for k in BASELINE_NAMES})
        row.update(dict(p_mean=p.mean(), p_std=p.std(), p_cv=p.std() / (p.mean() + 1e-9), grip_mean=g.mean(), grip_std=g.std()))
        row.update(dt_native_ms=rec["dt_native_ms"], dup_frac=rec["dup_frac"], n_gaps=rec["n_gaps"], duration_s=rec["duration_s"])
        rows.append(row)
    return pd.DataFrame(rows)


def loso_scores(X, y, lam=1.0):
    """Leave-one-subject-out scores of the paper's single classifier (ridge least-squares, see shortcut_audit.py)."""
    return loo_scores(hat_matrix(X, lam), np.asarray(y, float)[:, None])[:, 0]


SCORES = {}


def auc_stats(X, y, n_perm=0, n_boot=2000, seed=0, lam=1.0, key=None):
    rng = np.random.default_rng(seed)
    s = loso_scores(X, y, lam); auc = roc_auc_score(y, s)
    if key is not None: SCORES[key] = (s, y)
    boot = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if len(set(y[idx])) == 2: boot.append(roc_auc_score(y[idx], s[idx]))
    out = dict(auc=float(auc), ci=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))], n=int(len(y)), n_pos=int(y.sum()))
    if n_perm:
        out["p_perm"] = loo_auc_test(X, y, n_perm, rng, lam)[2]
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); ap.add_argument("--n_perm", type=int, default=999)
    ap.add_argument("--out", default=str(ROOT / "experiments/results")); ap.add_argument("--reuse", action="store_true", help="reuse uci_features.csv if present")
    a = ap.parse_args()
    warnings.filterwarnings("ignore"); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    fcsv = out / "uci_features.csv"
    if a.reuse and fcsv.exists():
        df = pd.read_csv(fcsv)
    else:
        df = features(a.root); df.to_csv(fcsv, index=False)
    print(df.groupby(["test", "group"]).size().unstack().to_string())
    shape = [f"{k}_{t}" for k in ("alpha", "beta", "t_peak", "sym", "skew") for t in ("mean", "std")]
    sln_shape = [c for c in SLN_NAMES if any(c.startswith(f"ln_{k}_") for k in ("mu", "sigma", "t0", "t_peak"))]
    sets = {"BE (all)": AGG_NAMES, "BE timing": GROUP_COLUMNS["timing"], "BE geometry": GROUP_COLUMNS["geometry"],
            "SLN (all)": SLN_NAMES + GROUP_COLUMNS["geometry"] + GROUP_COLUMNS["count"],
            "Global kinematics": [f"bl_{k}" for k in BASELINE_NAMES], "Pressure/grip": PRESS_NAMES,
            "Acquisition only": ACQ_NAMES,
            "BE shape (speed-invariant)": shape, "SLN shape (speed-invariant)": sln_shape,
            "Global dimensionless": ["bl_mean_over_peak", "bl_sparc", "bl_log_norm_jerk"]}
    cohorts = {"PD (all) vs control": (["pd_hw", "pd_new"], ["control"]), "pd_new vs control": (["pd_new"], ["control"]),
               "pd_hw vs control": (["pd_hw"], ["control"]), "CONTROL: pd_hw vs pd_new": (["pd_new"], ["pd_hw"])}
    primary = {("PD (all) vs control", "BE (all)"), ("PD (all) vs control", "Global kinematics")}
    res = {}
    for test, tname in ((0, "static"), (1, "dynamic")):
        d0 = df[df.test == test]
        for cname, (pos, neg) in cohorts.items():
            d = d0[d0.group.isin(pos + neg)]; y = d.group.isin(pos).astype(int).values
            for sname, cols in sets.items():
                X = d[cols].values.astype(float)
                r = auc_stats(X, y, n_perm=a.n_perm if (cname, sname) in primary else 0, key=(tname, cname, sname))
                res[f"{tname}|{cname}|{sname}"] = r
                print(f"{tname:7s} {cname:26s} {sname:18s} AUC {r['auc']:.2f} [{r['ci'][0]:.2f},{r['ci'][1]:.2f}] n={r['n']}" + (f"  p_perm={r['p_perm']:.3f}" if "p_perm" in r else ""), flush=True)
    # paired bootstrap of AUC differences (same resampled subjects for both feature sets)
    pairs = [("BE (all)", "Global kinematics"), ("BE shape (speed-invariant)", "Global dimensionless"),
             ("BE (all)", "SLN (all)"), ("BE shape (speed-invariant)", "SLN shape (speed-invariant)")]
    paired = {}; rng = np.random.default_rng(1)
    for tname in ("static", "dynamic"):
        for cname in cohorts:
            for A, B in pairs:
                sa, y = SCORES[(tname, cname, A)]; sb, _ = SCORES[(tname, cname, B)]
                diffs = []
                for _ in range(2000):
                    idx = rng.integers(0, len(y), len(y))
                    if len(set(y[idx])) == 2: diffs.append(roc_auc_score(y[idx], sa[idx]) - roc_auc_score(y[idx], sb[idx]))
                paired[f"{tname}|{cname}|{A} - {B}"] = dict(diff=float(roc_auc_score(y, sa) - roc_auc_score(y, sb)),
                                                           ci=[float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))])
    # univariate AUCs: disease contrast vs batch contrast
    uni = {}
    keys = ["bl_duration", "bl_mean_speed", "bl_peak_speed", "bl_sparc", "bl_tremor_frac", "bl_log_norm_jerk", "n_strokes_all", "alpha_mean", "beta_mean", "t_peak_mean", "a_mean", "line_frac", "p_mean", "dt_native_ms", "dup_frac"]
    for test, tname in ((0, "static"), (1, "dynamic")):
        d0 = df[df.test == test]
        for k in keys:
            def au(pos, neg):
                x = d0[d0.group.isin(pos)][k].dropna(); z = d0[d0.group.isin(neg)][k].dropna()
                return float(mannwhitneyu(x, z).statistic / (len(x) * len(z)))
            uni[f"{tname}|{k}"] = dict(pd_vs_control=au(["pd_hw", "pd_new"], ["control"]), pd_new_vs_pd_hw=au(["pd_new"], ["pd_hw"]))
    (out / "uci_results.json").write_text(json.dumps(dict(classification=res, paired_auc_diff=paired, univariate_auc=uni, n_perm=a.n_perm), indent=1))
    print("saved", out / "uci_features.csv", out / "uci_results.json")
