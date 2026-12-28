"""Experiment 7: cross-batch transfer and classifier sensitivity on the UCI spiral data (reuses uci_features.csv).

Cross-batch transfer: train on patient batch X + a random half of the controls, test on patient batch Y + the other half
(both directions, 300 random control splits). A feature set that captures a disease-related difference common to both patient
batches should transfer; one that captures batch-specific differences (e.g. drawing speed, sampling interval) should not.
Classifier: the paper's ridge least-squares classifier (shortcut_audit.ridge_predict, train-fold preprocessing).
Classifier sensitivity: leave-one-subject-out AUC with a random forest instead of the ridge classifier.
"""
import json, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(Path(__file__).parent))
from kinematics.compute import BASELINE_NAMES
from models.pipeline import AGG_NAMES
from uci_spiral import PRESS_NAMES, ACQ_NAMES
from pd_sensitivity import SLN_NAMES
from shortcut_audit import ridge_predict

warnings.filterwarnings("ignore")
df = pd.read_csv(ROOT / "experiments/results/uci_features.csv")
shape = [f"{k}_{t}" for k in ("alpha", "beta", "t_peak", "sym", "skew") for t in ("mean", "std")]
sln_shape = [c for c in SLN_NAMES if any(c.startswith(f"ln_{k}_") for k in ("mu", "sigma", "t0", "t_peak"))]
SETS = {"BE (all)": AGG_NAMES, "BE shape (speed-invariant)": shape, "SLN shape (speed-invariant)": sln_shape,
        "Global kinematics": [f"bl_{k}" for k in BASELINE_NAMES], "Global dimensionless": ["bl_mean_over_peak", "bl_sparc", "bl_log_norm_jerk"],
        "Pressure/grip": PRESS_NAMES, "Acquisition only": ACQ_NAMES}
lr = lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
out = {"transfer": {}, "rf": {}}
rng = np.random.default_rng(0)
N_SPLIT = 300
for test, tn in ((0, "static"), (1, "dynamic")):
    d = df[df.test == test].reset_index(drop=True)
    ctrl = d.index[d.group == "control"].values
    A, B = d.index[d.group == "pd_hw"].values, d.index[d.group == "pd_new"].values
    for sname, cols in SETS.items():
        X = d[cols].values.astype(float); y = (d.group != "control").astype(int).values
        res = {"A_to_B": [], "B_to_A": []}
        for _ in range(N_SPLIT):
            perm = rng.permutation(ctrl); c1, c2 = perm[:len(perm) // 2 + 1], perm[len(perm) // 2 + 1:]
            for name, (trp, tep) in {"A_to_B": (A, B), "B_to_A": (B, A)}.items():
                tr = np.r_[trp, c1]; te = np.r_[tep, c2]
                res[name].append(roc_auc_score(y[te], ridge_predict(X[tr], y[tr], X[te])))
        out["transfer"][f"{tn}|{sname}"] = {k: [float(np.mean(v)), float(np.std(v))] for k, v in res.items()}
        print(f"{tn:7s} transfer {sname:30s} A->B {np.mean(res['A_to_B']):.2f}+-{np.std(res['A_to_B']):.2f} | B->A {np.mean(res['B_to_A']):.2f}+-{np.std(res['B_to_A']):.2f}", flush=True)
    # random-forest sensitivity (LOSO)
    for cname, pos, neg in (("PD (all) vs control", ["pd_hw", "pd_new"], ["control"]), ("CONTROL: pd_hw vs pd_new", ["pd_new"], ["pd_hw"])):
        dd = d[d.group.isin(pos + neg)]; yy = dd.group.isin(pos).astype(int).values
        for sname in ("BE (all)", "Global kinematics", "BE shape (speed-invariant)"):
            X = dd[SETS[sname]].values.astype(float); s = np.zeros(len(yy))
            for i in range(len(yy)):
                trn = np.arange(len(yy)) != i
                m = make_pipeline(SimpleImputer(strategy="median"), RandomForestClassifier(n_estimators=200, random_state=0, n_jobs=-1)).fit(X[trn], yy[trn])
                s[i] = m.predict_proba(X[i:i + 1])[0, 1]
            out["rf"][f"{tn}|{cname}|{sname}"] = float(roc_auc_score(yy, s))
            print(f"{tn:7s} RF {cname:26s} {sname:30s} AUC {out['rf'][f'{tn}|{cname}|{sname}']:.2f}", flush=True)
(ROOT / "experiments/results/uci_extra.json").write_text(json.dumps(out, indent=1))
print("saved uci_extra.json")
