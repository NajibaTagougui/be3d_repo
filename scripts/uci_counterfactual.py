"""Counterfactual batch shift on the real UCI control recordings (audit plan, section 5).

    python experiments/scripts/uci_counterfactual.py --root /path/to/unzipped_dataset

The 15 control recordings are re-acquired "in silico" under the two acquisition differences seen between batches:
  speed : drawn ``--speed`` times faster (pd_new draws about 2x faster than the controls), sampled on the native 7 ms grid;
  dt9   : same movement sampled every 9 ms with +-1 ms timestamp jitter (pd_hw is recorded at 9 ms).
Nothing about the person changes, so any feature shift or classifier flip is an acquisition effect by construction.
Reported: per-feature standardised shift (mean paired difference / SD of the original controls), Spearman rank
stability, and for each feature set the leave-one-subject-out classifier response to the shifted controls.
Patients come from the saved uci_features.csv; each control is scored by a model that never saw that control.
"""
import argparse, json, sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from data.uci_spiral import GROUP_DIRS, make_recording, read_subject_file
from kinematics.compute import BASELINE_NAMES
from models.pipeline import AGG_NAMES, GROUP_COLUMNS, BetaEllipticPipeline
from pd_sensitivity import SLN_NAMES, sln_vector
from uci_spiral import ACQ_NAMES, CUTOFF, FS, PRESS_NAMES, baseline_multi
from shortcut_audit import hat_matrix, loo_scores, prep_stats, ridge_predict

GAP_MS = 100.0
SHAPE = [f"{k}_{t}" for k in ("alpha", "beta", "t_peak", "sym", "skew") for t in ("mean", "std")]
SLN_SHAPE = [c for c in SLN_NAMES if any(c.startswith(f"ln_{k}_") for k in ("mu", "sigma", "t0", "t_peak"))]
SETS = {"BE (all)": AGG_NAMES, "BE timing": GROUP_COLUMNS["timing"], "BE geometry": GROUP_COLUMNS["geometry"],
        "SLN (all)": SLN_NAMES + GROUP_COLUMNS["geometry"] + GROUP_COLUMNS["count"],
        "Global kinematics": [f"bl_{k}" for k in BASELINE_NAMES], "Pressure/grip": PRESS_NAMES,
        "Acquisition only": ACQ_NAMES, "BE shape (speed-invariant)": SHAPE, "SLN shape (speed-invariant)": SLN_SHAPE,
        "Global dimensionless": ["bl_mean_over_peak", "bl_sparc", "bl_log_norm_jerk"]}
COHORTS = {"PD (all) vs control": ["pd_hw", "pd_new"], "pd_new vs control": ["pd_new"], "pd_hw vs control": ["pd_hw"]}
FEATS = list(dict.fromkeys(AGG_NAMES + SLN_NAMES + [f"bl_{k}" for k in BASELINE_NAMES] + PRESS_NAMES + ACQ_NAMES))


def reacquire(arr, test, mode, speed, rng):
    """Return the rows of one test as they would look under a different acquisition (same pen path).

    Works per contiguous pen-down segment (same gap rule as the loader) and keeps the pauses between segments
    unchanged, so the segmentation into pen-down pieces is not altered by the transformation.
    """
    a = arr[(arr[:, 6] == test) & (arr[:, 3] > 0)]
    if len(a) < 3:
        return a
    a = a[np.r_[True, np.diff(a[:, 5]) > 0]]
    t = a[:, 5]
    cuts = np.where(np.diff(t) > GAP_MS)[0] + 1
    out, clock, prev_end = [], float(t[0]), None
    for s in np.split(np.arange(len(a)), cuts):
        if prev_end is not None:
            clock += t[s[0]] - prev_end                       # original pause, unscaled
        prev_end = t[s[-1]]
        tt = t[s] - t[s[0]]
        if len(s) < 3 or tt[-1] <= 0:
            continue
        if mode == "speed":                                   # same path, `speed` times faster, native 7 ms sampling
            new_t = np.arange(0.0, tt[-1] / speed, 7.0); src = new_t * speed
        else:                                                 # same movement, 9 ms sampling with +-1 ms jitter
            new_t = np.arange(0.0, tt[-1], 9.0)
            new_t = new_t + np.r_[0, rng.integers(-1, 2, len(new_t) - 1)]; src = new_t
        if len(new_t) < 3:
            continue
        seg = np.zeros((len(new_t), 7))
        seg[:, 0] = np.round(np.interp(src, tt, a[s, 0])); seg[:, 1] = np.round(np.interp(src, tt, a[s, 1]))   # tablet units are integers
        seg[:, 3] = np.maximum(np.round(np.interp(src, tt, a[s, 3])), 1); seg[:, 4] = np.round(np.interp(src, tt, a[s, 4]))
        seg[:, 5] = clock + new_t; seg[:, 6] = test
        out.append(seg); clock += new_t[-1]
    return np.concatenate(out) if out else a[:0]


def feature_row(pipe, rec, fs=FS):
    res = [r for seg in rec["segments"] for r in pipe.run(seg)]
    be = pipe.feature_vector(res, fs); bl = baseline_multi(rec["segments"], fs); sln, _ = sln_vector(res)
    p, g = rec["pressure"], rec["grip"]
    row = dict(subject=rec["subject"], test=rec["test"], n_strokes_all=len(res))
    row.update(dict(zip(AGG_NAMES, be))); row.update(dict(zip(SLN_NAMES, sln))); row.update({f"bl_{k}": bl[k] for k in BASELINE_NAMES})
    row.update(dict(p_mean=p.mean(), p_std=p.std(), p_cv=p.std() / (p.mean() + 1e-9), grip_mean=g.mean(), grip_std=g.std()))
    row.update(dt_native_ms=rec["dt_native_ms"], dup_frac=rec["dup_frac"], n_gaps=rec["n_gaps"], duration_s=rec["duration_s"])
    return row


# condition name -> (mode, speed factor, jitter seed); "speed" and "dt9" are the headline conditions
CONDS_BASIC = {"speed": ("speed", 2.2, 0), "dt9": ("dt9", None, 0)}
CONDS_FULL = dict(CONDS_BASIC, **{f"speed{f:g}": ("speed", f, 0) for f in (1.25, 1.5, 2.0, 3.0)},
                  **{f"dt9_s{k}": ("dt9", None, k) for k in (1, 2, 3, 4)})


def control_features(root, conds=CONDS_BASIC, pipe=None, speed=None):
    """Features of the original controls and of each re-acquired version (one row per control x test x condition)."""
    pipe = pipe or BetaEllipticPipeline(FS, cutoff_hz=CUTOFF); rows = []
    for j, p in enumerate(sorted((Path(root) / GROUP_DIRS["control"]).glob("*.txt"))):
        arr = read_subject_file(p)
        for test in (0, 1):
            for cond, spec in [("orig", None)] + list(conds.items()):
                if spec is None:
                    a = arr
                else:
                    mode, f, seed = spec
                    if cond == "speed" and speed is not None: f = speed
                    a = reacquire(arr, test, mode, f, np.random.default_rng([seed, j, test]))
                rec = make_recording(a, p.stem, "control", test, fs_out=FS)
                if rec["segments"]:
                    rows.append(dict(feature_row(pipe, rec), cond=cond))
        print("  features:", p.stem, flush=True)
    return pd.DataFrame(rows)


def classifier_response(d_all, cf, cols, pos, conds=("speed", "dt9")):
    """LOSO scores (paper's ridge classifier) for patients and original controls; each re-acquired control is scored
    by the model that left that control out. Preprocessing statistics come from the original feature rows only, so
    the original scores equal the hat-matrix leave-one-out scores of the audit."""
    d = d_all[d_all.group.isin(pos + ["control"])].reset_index(drop=True)
    X = d[cols].values.astype(float); y = (d.group != "control").astype(int).values; n = len(y)
    stats = prep_stats(X); s = loo_scores(hat_matrix(X), y[:, None].astype(float))[:, 0]
    s_cf = {c: {} for c in conds}
    for i in np.where(y == 0)[0]:
        tr = np.arange(n) != i
        for c in s_cf:
            r = cf[(cf.cond == c) & (cf.subject == d.subject[i])]
            if len(r): s_cf[c][d.subject[i]] = float(ridge_predict(X[tr], y[tr], r[cols].values.astype(float), stats=stats)[0])
    ctrl = d.subject[y == 0].values; s0 = dict(zip(ctrl, s[y == 0])); sp = s[y == 1]
    out = dict(auc_orig=float(roc_auc_score(y, s)), p_pd_orig=float(np.mean(list(s0.values()))),
               called_pd_orig=float(np.mean([v >= 0.5 for v in s0.values()])))
    for c, sc in s_cf.items():
        k = [u for u in ctrl if u in sc]; a = np.array([s0[u] for u in k]); b = np.array([sc[u] for u in k])
        out[c] = dict(n=len(k), auc=float(roc_auc_score(np.r_[np.ones(len(sp)), np.zeros(len(b))], np.r_[sp, b])),
                      p_pd=float(b.mean()), called_pd=float((b >= 0.5).mean()),
                      flip_to_pd=float(((a < 0.5) & (b >= 0.5)).mean()), flip_to_control=float(((a >= 0.5) & (b < 0.5)).mean()),
                      frac_score_up=float((b > a).mean()))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); ap.add_argument("--speed", type=float, default=2.2)
    ap.add_argument("--out", default=str(ROOT / "experiments/results"))
    ap.add_argument("--reuse", action="store_true", help="reuse uci_counterfactual_features.csv if present")
    ap.add_argument("--basic", action="store_true", help="only the headline conditions (speed x2.2, 9 ms seed 0)")
    a = ap.parse_args(); warnings.filterwarnings("ignore"); out = Path(a.out)
    base = pd.read_csv(out / "uci_features.csv")
    fcsv = out / "uci_counterfactual_features.csv"
    if a.reuse and fcsv.exists():
        cf = pd.read_csv(fcsv); conds = [c for c in cf.cond.unique() if c != "orig"]
    else:
        cf = control_features(a.root, CONDS_BASIC if a.basic else CONDS_FULL, speed=a.speed); cf.to_csv(fcsv, index=False)
    conds = [c for c in cf.cond.unique() if c != "orig"]

    # sanity: the recomputed original controls must reproduce the saved feature table
    o = cf[cf.cond == "orig"].merge(base[base.group == "control"], on=["subject", "test"], suffixes=("", "_saved"))
    rel = max(float(np.nanmax(np.abs(o[f] - o[f + "_saved"]) / (np.abs(o[f + "_saved"]) + 1e-9))) for f in FEATS)
    print(f"sanity: {len(o)} original control recordings recomputed, max relative deviation from uci_features.csv = {rel:.2e}")

    res = dict(speed_factor=a.speed, conds={c: list(v) for c, v in CONDS_FULL.items() if c in conds}, sanity_max_rel_dev=rel, features={}, classifier={})
    for test, tname in ((0, "static"), (1, "dynamic")):
        c0 = cf[cf.test == test]; orig = c0[c0.cond == "orig"].set_index("subject")
        for cond in conds:
            new = c0[c0.cond == cond].set_index("subject"); idx = orig.index.intersection(new.index)
            for f in FEATS:
                x, z = orig.loc[idx, f].astype(float), new.loc[idx, f].astype(float); ok = x.notna() & z.notna()
                sd = x[ok].std(ddof=1); d = (z - x)[ok]
                rho = spearmanr(x[ok], z[ok]).statistic if ok.sum() > 2 and x[ok].nunique() > 1 and z[ok].nunique() > 1 else float("nan")
                res["features"][f"{tname}|{cond}|{f}"] = dict(n=int(ok.sum()), mean_orig=float(x[ok].mean()), mean_cf=float(z[ok].mean()),
                                                              std_shift=float(d.mean() / sd) if sd > 0 else float("nan"), spearman=float(rho))
        d_all = base[base.test == test]
        for cname, pos in COHORTS.items():
            for sname, cols in SETS.items():
                res["classifier"][f"{tname}|{cname}|{sname}"] = classifier_response(d_all, c0, cols, pos, conds)

    # per-set summary of feature shifts: median |standardised shift| and median Spearman
    res["set_summary"] = {}
    for tname in ("static", "dynamic"):
        for cond in conds:
            for sname, cols in SETS.items():
                v = [res["features"][f"{tname}|{cond}|{f}"] for f in cols]
                res["set_summary"][f"{tname}|{cond}|{sname}"] = dict(
                    median_abs_std_shift=float(np.nanmedian([abs(r["std_shift"]) for r in v])),
                    max_abs_std_shift=float(np.nanmax([abs(r["std_shift"]) for r in v])),
                    median_spearman=float(np.nanmedian([r["spearman"] for r in v])))
    (out / "uci_counterfactual.json").write_text(json.dumps(res, indent=1))

    for tname in ("static", "dynamic"):
        print(f"\n=== {tname}: feature shift in controls (median |std shift| / max |std shift| / median Spearman) ===")
        print(f"{'feature set':30s} {'speed x%.1f' % a.speed:>22s} {'7 -> 9 ms':>22s}")
        for sname in SETS:
            cells = []
            for cond in ("speed", "dt9"):
                r = res["set_summary"][f"{tname}|{cond}|{sname}"]
                cells.append(f"{r['median_abs_std_shift']:5.2f} /{r['max_abs_std_shift']:6.2f} /{r['median_spearman']:5.2f}")
            print(f"{sname:30s} {cells[0]:>22s} {cells[1]:>22s}")
        for cname in COHORTS:
            print(f"\n--- {tname}, {cname}: AUC orig -> shifted | controls called PD orig -> shifted | flipped to PD ---")
            for sname in SETS:
                r = res["classifier"][f"{tname}|{cname}|{sname}"]
                print(f"{sname:30s} " + "   ".join(
                    f"{c}: {r['auc_orig']:.2f}->{r[c]['auc']:.2f} | {r['called_pd_orig']:.2f}->{r[c]['called_pd']:.2f} | {r[c]['flip_to_pd']:.2f}"
                    for c in ("speed", "dt9")))
    print("\nsaved", fcsv, out / "uci_counterfactual.json")
