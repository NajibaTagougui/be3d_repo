"""Batch harmonisation comparison on the UCI features (audit plan, section 7).

    python experiments/scripts/uci_harmonise.py

Question: does harmonisation remove the batch signal, and what happens to the disease signal?

Method: ComBat-style location/scale harmonisation WITHOUT the empirical-Bayes shrinkage (per feature, each batch is
mapped to the pooled patient mean and pooled within-batch SD). It is fitted inside every leave-one-subject-out fold on
the training PATIENTS only (pd_hw vs pd_new, same diagnosis), so the diagnosis is never used and the held-out subject
never contributes to its own correction. The fitted map of a batch is then applied to every subject of that batch.

The controls have no same-diagnosis counterpart in another batch, so their batch membership cannot be estimated from
the data. Both assumptions are reported:
  "controls = pd_hw batch"  : same folder (hw_dataset);
  "controls = pd_new batch" : same native sampling interval (7 ms).
Classifier as in shortcut_audit.py (ridge). Task AUCs are leave-one-subject-out; batch AUCs are leave-pair-out (see lpo).
95% CIs from a stratified subject bootstrap.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from shortcut_audit import auc_cols, ridge_predict
from uci_counterfactual import SETS


def impute(X):
    X = np.asarray(X, float); med = np.nanmedian(X, axis=0); med = np.where(np.isnan(med), 0.0, med)
    return np.where(np.isnan(X), med, X)


def harmonise(X, batch, fit_mask):
    """Location/scale map of each batch to the pooled patient distribution, estimated on rows in fit_mask."""
    names = [b for b in np.unique(batch[fit_mask])]
    stats = {b: (X[fit_mask & (batch == b)].mean(0), X[fit_mask & (batch == b)].std(0, ddof=1)) for b in names}
    n = {b: int((fit_mask & (batch == b)).sum()) for b in names}; N = sum(n.values())
    m_pool = sum(n[b] * stats[b][0] for b in names) / N
    s_pool = np.sqrt(sum((n[b] - 1) * stats[b][1] ** 2 for b in names) / (N - len(names)))
    out = X.copy()
    for b in names:
        m, s = stats[b]; s = np.where(s > 0, s, 1.0); rows = batch == b
        out[rows] = (X[rows] - m) / s * s_pool + m_pool
    return out


def loo(X, y, batch, patient, do_harm):
    n = len(y); s = np.zeros(n)
    for i in range(n):
        tr = np.arange(n) != i
        Xh = harmonise(X, batch, tr & patient) if do_harm else X
        s[i] = ridge_predict(Xh[tr], y[tr], Xh[i])[0]
    return s


def lpo(X, yb, batch, do_harm, rng, n_boot=2000):
    """Leave-pair-out AUC for the batch contrast: hold out one subject of each batch, ask which scores higher.

    Leave-one-out is not usable once the batch signal is removed: the held-out subject's batch is always the rarer one
    in the training fold, so the intercept alone ranks every pair the wrong way and the AUC collapses to 0.
    """
    ia, ib = np.where(yb == 0)[0], np.where(yb == 1)[0]; M = np.zeros((len(ia), len(ib))); n = len(yb)
    for u, i in enumerate(ia):
        for v, j in enumerate(ib):
            tr = np.ones(n, bool); tr[[i, j]] = False
            Xh = harmonise(X, batch, tr) if do_harm else X
            s = ridge_predict(Xh[tr], yb[tr], Xh[[i, j]])
            M[u, v] = 1.0 if s[1] > s[0] else (0.5 if s[1] == s[0] else 0.0)
    b = [M[np.ix_(rng.integers(0, len(ia), len(ia)), rng.integers(0, len(ib), len(ib)))].mean() for _ in range(n_boot)]
    return dict(auc=float(M.mean()), ci=[float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))])


def auc_ci(s, y, strata, rng, n_boot=2000):
    auc = float(auc_cols(s[:, None], y[:, None].astype(float))[0]); b = []
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(ix, len(ix)) for ix in strata])
        b.append(auc_cols(s[idx][:, None], y[idx][:, None].astype(float))[0])
    return dict(auc=auc, ci=[float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--features", default=str(ROOT / "experiments/results/uci_features.csv"))
    ap.add_argument("--seed", type=int, default=0); a = ap.parse_args()
    df = pd.read_csv(a.features); out = Path(a.features).parent; rng = np.random.default_rng(a.seed); res = {}
    for test, tname in ((0, "static"), (1, "dynamic")):
        d = df[df.test == test].reset_index(drop=True); g = d.group.values
        patient = g != "control"; y = patient.astype(float)
        strata = [np.where(g == k)[0] for k in ("control", "pd_hw", "pd_new")]
        gp = g[patient]; yb = (gp == "pd_new").astype(float)
        for sname, cols in SETS.items():
            if sname == "Acquisition only": continue
            X = impute(d[cols].values); Xp = X[patient]
            r = dict(task_raw=auc_ci(loo(X, y, g, patient, False), y, strata, rng),
                     batch_raw=lpo(Xp, yb, gp, False, rng), batch_harm=lpo(Xp, yb, gp, True, rng))
            for label, home in (("task_harm_controls_as_pd_hw", "pd_hw"), ("task_harm_controls_as_pd_new", "pd_new")):
                batch = np.where(g == "control", home, g)
                r[label] = auc_ci(loo(X, y, batch, patient, True), y, strata, rng)
            res[f"{tname}|{sname}"] = r
    (out / "uci_harmonise.json").write_text(json.dumps(dict(seed=a.seed, results=res), indent=1))
    c = lambda v: f"{v['auc']:.2f} [{v['ci'][0]:.2f},{v['ci'][1]:.2f}]"
    for tname in ("static", "dynamic"):
        print(f"\n=== {tname} ===")
        print(f"{'feature set':28s} {'A_batch raw':>17s} {'A_batch harm.':>17s} | {'A_task raw':>17s} {'harm., ctrl=pd_hw':>18s} {'harm., ctrl=pd_new':>18s}")
        for sname in SETS:
            if sname == "Acquisition only": continue
            r = res[f"{tname}|{sname}"]
            print(f"{sname:28s} {c(r['batch_raw']):>17s} {c(r['batch_harm']):>17s} | {c(r['task_raw']):>17s} {c(r['task_harm_controls_as_pd_hw']):>18s} {c(r['task_harm_controls_as_pd_new']):>18s}")
    print("\nsaved", out / "uci_harmonise.json")
