"""Shortcut audit: task AUC, same-diagnosis batch AUC, acquisition-only AUC, shortcut index (audit plan, section 3).

    python experiments/scripts/shortcut_audit.py                 # real UCI features (experiments/results/uci_features.csv)

For a feature set X:
  A_task  : leave-one-subject-out AUC, patients vs controls;
  A_batch : leave-one-subject-out AUC, patient batch B vs patient batch A (same diagnosis, so 0.5 if X is clean);
  A_acq   : A_task computed from acquisition metadata only;
  SI = e_b / (e_b + e_t), AR = e_a / (e_a + e_t), with e = max(A - 0.5, 0).
Inference: label-permutation tests for A_task and A_batch (batch labels permuted among patients only), Holm correction
of the batch tests across feature sets, and a stratified subject bootstrap of the leave-one-out scores for SI.
SI is reported only when A_task passes its permutation test.

Classifier: ridge least-squares on median-imputed, standardised features. Its leave-one-out predictions are exact and
closed-form (hat matrix), so a 999-permutation test costs one matrix product. Imputation and standardisation use the
features only (never the labels), so the permutation tests stay valid. The same classifier is used for every table
in the paper (uci_spiral.py, uci_extra.py, uci_sensitivity.py, uci_counterfactual.py, uci_harmonise.py, uci_baselines.py).
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[2]


def hat_matrix(X, lam=1.0):
    """Hat matrix of ridge regression with an unpenalised intercept, after median imputation and standardisation."""
    X = np.asarray(X, float).copy()
    med = np.nanmedian(X, axis=0); med = np.where(np.isnan(med), 0.0, med)
    X = np.where(np.isnan(X), med, X)
    sd = X.std(axis=0); Z = (X - X.mean(axis=0)) / np.where(sd > 0, sd, 1.0)
    Z1 = np.c_[np.ones(len(Z)), Z]; P = lam * np.eye(Z1.shape[1]); P[0, 0] = 0.0
    return Z1 @ np.linalg.solve(Z1.T @ Z1 + P, Z1.T)


def prep_stats(X):
    """Label-free preprocessing statistics (median for imputation, mean and SD after imputation)."""
    X = np.asarray(X, float); med = np.nanmedian(X, axis=0); med = np.where(np.isnan(med), 0.0, med)
    Xi = np.where(np.isnan(X), med, X); sd = Xi.std(axis=0)
    return med, Xi.mean(axis=0), np.where(sd > 0, sd, 1.0)


def ridge_predict(Xtr, ytr, Xte, lam=1.0, stats=None):
    """Explicit train/test version of the same ridge classifier.

    stats=None: imputation and standardisation fitted on the training fold. Passing prep_stats(X_all) reproduces the
    hat-matrix leave-one-out scores exactly (preprocessing on all feature rows, never on labels)."""
    Xtr = np.asarray(Xtr, float); Xte = np.atleast_2d(np.asarray(Xte, float))
    med, mu, sd = stats if stats is not None else prep_stats(Xtr)
    Xtr = np.where(np.isnan(Xtr), med, Xtr); Xte = np.where(np.isnan(Xte), med, Xte)
    Z = np.c_[np.ones(len(Xtr)), (Xtr - mu) / sd]; P = lam * np.eye(Z.shape[1]); P[0, 0] = 0.0
    w = np.linalg.solve(Z.T @ Z + P, Z.T @ np.asarray(ytr, float))
    return np.c_[np.ones(len(Xte)), (Xte - mu) / sd] @ w


def loo_scores(H, Y):
    """Exact leave-one-out predictions for every column of Y (n x k label matrix)."""
    h = np.diag(H)[:, None]
    return (H @ Y - h * Y) / (1.0 - h)


def auc_cols(S, Y):
    """Column-wise AUC of scores S against 0/1 labels Y (ties get average ranks)."""
    R = rankdata(S, axis=0); n1 = Y.sum(axis=0); n0 = len(Y) - n1
    return ((R * Y).sum(axis=0) - n1 * (n1 + 1) / 2.0) / (n1 * n0)


def loo_auc_test(X, y, n_perm=999, rng=None, lam=1.0):
    """Leave-one-out AUC, its scores and a one-sided label-permutation p-value."""
    rng = rng or np.random.default_rng(0); y = np.asarray(y, float); H = hat_matrix(X, lam)
    s = loo_scores(H, y[:, None]); auc = float(auc_cols(s, y[:, None])[0])
    if not n_perm:
        return auc, s[:, 0], float("nan")
    Yp = np.stack([rng.permutation(y) for _ in range(n_perm)], axis=1)
    null = auc_cols(loo_scores(H, Yp), Yp)
    return auc, s[:, 0], float((1 + (null >= auc - 1e-12).sum()) / (1 + n_perm))


def index(e_num, e_task):
    return float(e_num / (e_num + e_task)) if (e_num + e_task) > 0 else float("nan")


def _auc1(s, y):
    return float(auc_cols(s[:, None], y[:, None].astype(float))[0])


def shortcut_audit(X, group, X_acq=None, n_perm=999, n_boot=2000, seed=0, alpha=0.05, lam=1.0):
    """group: array with values 'control', 'A', 'B' (A and B are the two patient batches)."""
    rng = np.random.default_rng(seed); group = np.asarray(group); X = np.asarray(X, float)
    y = (group != "control").astype(float); pat = group != "control"; yb = (group[pat] == "B").astype(float)
    a_t, s_t, p_t = loo_auc_test(X, y, n_perm, rng, lam)
    a_b, s_b, p_b = loo_auc_test(X[pat], yb, n_perm, rng, lam)
    out = dict(A_task=a_t, p_task=p_t, A_batch=a_b, p_batch=p_b, n_control=int((~pat).sum()), n_A=int((yb == 0).sum()), n_B=int((yb == 1).sum()))
    e_t, e_b = max(a_t - 0.5, 0.0), max(a_b - 0.5, 0.0)
    s_a = None
    if X_acq is not None:
        a_a, s_a, _ = loo_auc_test(X_acq, y, 0, rng, lam); out["A_acq"] = a_a; out["AR"] = index(max(a_a - 0.5, 0.0), e_t)
    out["SI"] = index(e_b, e_t); out["SI_reportable"] = bool(p_t < alpha)
    # stratified subject bootstrap of the leave-one-out scores (controls, batch A, batch B resampled separately)
    sb_full = np.full(len(group), np.nan); sb_full[pat] = s_b
    strata = [np.where(group == g)[0] for g in ("control", "A", "B")]; si, ar = [], []
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(ix, len(ix)) for ix in strata]); g = group[idx]; pp = g != "control"
        et = max(_auc1(s_t[idx], (g != "control")) - 0.5, 0.0)
        eb = max(_auc1(sb_full[idx][pp], (g[pp] == "B")) - 0.5, 0.0)
        si.append(index(eb, et))
        if s_a is not None: ar.append(index(max(_auc1(s_a[idx], (g != "control")) - 0.5, 0.0), et))
    out["SI_ci"] = [float(np.nanpercentile(si, 2.5)), float(np.nanpercentile(si, 97.5))]
    if ar: out["AR_ci"] = [float(np.nanpercentile(ar, 2.5)), float(np.nanpercentile(ar, 97.5))]
    return out


def holm(p):
    p = np.asarray(p, float); order = np.argsort(p); adj = np.empty(len(p)); run = 0.0
    for k, i in enumerate(order):
        run = max(run, (len(p) - k) * p[i]); adj[i] = min(run, 1.0)
    return adj


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "src"))
    from uci_counterfactual import SETS          # same feature sets as the paper tables
    from uci_spiral import ACQ_NAMES
    ap = argparse.ArgumentParser(); ap.add_argument("--features", default=str(ROOT / "experiments/results/uci_features.csv"))
    ap.add_argument("--n_perm", type=int, default=999); ap.add_argument("--n_boot", type=int, default=2000); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    df = pd.read_csv(a.features); out = Path(a.features).parent
    paper = json.loads((out / "uci_results.json").read_text())["classification"] if (out / "uci_results.json").exists() else {}
    res = {}
    for test, tname in ((0, "static"), (1, "dynamic")):
        d = df[df.test == test]; grp = d.group.map({"control": "control", "pd_hw": "A", "pd_new": "B"}).values
        for sname, cols in SETS.items():
            if sname == "Acquisition only": continue
            r = shortcut_audit(d[cols].values, grp, d[ACQ_NAMES].values, a.n_perm, a.n_boot, a.seed)
            r["A_task_logreg"] = paper.get(f"{tname}|PD (all) vs control|{sname}", {}).get("auc")
            r["A_batch_logreg"] = paper.get(f"{tname}|CONTROL: pd_hw vs pd_new|{sname}", {}).get("auc")
            res[f"{tname}|{sname}"] = r
    keys = list(res); adj = holm([res[k]["p_batch"] for k in keys])
    for k, p in zip(keys, adj): res[k]["p_batch_holm"] = float(p)
    (out / "uci_shortcut_audit.json").write_text(json.dumps(dict(n_perm=a.n_perm, n_boot=a.n_boot, seed=a.seed, audit=res), indent=1))
    f = lambda v: "  -  " if v is None or v != v else f"{v:5.2f}"
    for tname in ("static", "dynamic"):
        r0 = res[f"{tname}|BE (all)"]
        print(f"\n=== {tname}: controls {r0['n_control']}, pd_hw (A) {r0['n_A']}, pd_new (B) {r0['n_B']}; A_acq = {r0['A_acq']:.2f} ===")
        print(f"{'feature set':28s} A_task (logreg) p_task | A_batch (logreg) p_batch  Holm |   SI  [95% CI]      AR")
        for sname in SETS:
            if sname == "Acquisition only": continue
            r = res[f"{tname}|{sname}"]
            si = f"{f(r['SI'])} [{f(r['SI_ci'][0])},{f(r['SI_ci'][1])}]" if r["SI_reportable"] else "  n/a (A_task n.s.) "
            print(f"{sname:28s} {r['A_task']:5.2f}  ({f(r['A_task_logreg'])})  {r['p_task']:.3f} | {r['A_batch']:5.2f}   ({f(r['A_batch_logreg'])})  {r['p_batch']:.3f}  {r['p_batch_holm']:.3f} | {si}  {f(r['AR'])}")
    print("\nsaved", out / "uci_shortcut_audit.json")
