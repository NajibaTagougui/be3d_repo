"""Experiment 8: sensitivity of the UCI results and of the acquisition audit to preprocessing / segmentation settings.

    python experiments/scripts/uci_sensitivity.py <unzipped folder> [--reuse]

Re-extracts all features with alternative low-pass cutoffs (8, 20 Hz) and stroke-segmentation prominence (20%), then
repeats, for each setting:
  * PD-vs-control and patient-batch-control AUCs and cross-batch transfer (the older sensitivity table);
  * the full audit (task AUC, batch AUC with 999-permutation test, Holm within setting, shortcut index);
  * the counterfactual re-acquisition of the controls (2.2x faster; 9 ms sampling) and the classifier response.
All with the paper's ridge classifier. Per-setting feature tables are cached as uci_sens_features_<tag>.csv.
"""
import argparse, json, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(Path(__file__).parent))
import uci_spiral as U
from data.uci_spiral import iter_recordings
from models.pipeline import BetaEllipticPipeline
from shortcut_audit import holm, shortcut_audit
from uci_counterfactual import CONDS_BASIC, SETS, classifier_response, control_features, feature_row

warnings.filterwarnings("ignore")
FS = 100.0
OLD = {"BE (all)": "BE (all)", "Global kinematics": "Global kinematics", "BE shape": "BE shape (speed-invariant)",
       "Global dimensionless": "Global dimensionless"}
CFG = {"cutoff 8 Hz": (8.0, 0.10, "c8"), "cutoff 20 Hz": (20.0, 0.10, "c20"), "prominence 20%": (12.0, 0.20, "p20")}


def all_features(root, pipe):
    rows = []
    for rec in iter_recordings(root, tests=(0, 1), fs_out=FS):
        rows.append(dict(feature_row(pipe, rec), group=rec["group"]))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("root"); ap.add_argument("--reuse", action="store_true")
    ap.add_argument("--n_perm", type=int, default=999); a = ap.parse_args()
    res_dir = ROOT / "experiments/results"; out = {}; audit = {}; cfr = {}
    for name, (cut, prom, tag) in CFG.items():
        U.CUTOFF = cut
        pipe = BetaEllipticPipeline(FS, cutoff_hz=cut, rel_prominence=prom)
        fcsv, ccsv = res_dir / f"uci_sens_features_{tag}.csv", res_dir / f"uci_sens_cf_{tag}.csv"
        if a.reuse and fcsv.exists() and ccsv.exists():
            df, cf = pd.read_csv(fcsv), pd.read_csv(ccsv)
        else:
            df = all_features(a.root, pipe); df.to_csv(fcsv, index=False)
            cf = control_features(a.root, CONDS_BASIC, pipe=pipe); cf.to_csv(ccsv, index=False)
        res_cfg = {}
        for test, tn in ((0, "static"), (1, "dynamic")):
            d0 = df[df.test == test].reset_index(drop=True)
            for cname, (pos, neg) in {"PD (all) vs control": (["pd_hw", "pd_new"], ["control"]), "CONTROL: pd_hw vs pd_new": (["pd_new"], ["pd_hw"])}.items():
                d = d0[d0.group.isin(pos + neg)]; y = d.group.isin(pos).astype(int).values
                for sname, full in OLD.items():
                    res_cfg[f"{tn}|{cname}|{sname}"] = U.auc_stats(d[SETS[full]].values.astype(float), y, n_boot=200)["auc"]
            ctrl = d0.index[d0.group == "control"].values; A = d0.index[d0.group == "pd_hw"].values; B = d0.index[d0.group == "pd_new"].values
            y_all = (d0.group != "control").astype(int).values; rng = np.random.default_rng(0)
            for sname in ("BE shape", "Global kinematics"):
                X = d0[SETS[OLD[sname]]].values.astype(float); ab, ba = [], []
                for _ in range(150):
                    perm = rng.permutation(ctrl); c1, c2 = perm[:len(perm) // 2 + 1], perm[len(perm) // 2 + 1:]
                    for lst, (trp, tep) in ((ab, (A, B)), (ba, (B, A))):
                        tr = np.r_[trp, c1]; te = np.r_[tep, c2]
                        lst.append(roc_auc_score(y_all[te], U.ridge_predict(X[tr], y_all[tr], X[te])))
                res_cfg[f"{tn}|transfer A->B|{sname}"] = float(np.mean(ab)); res_cfg[f"{tn}|transfer B->A|{sname}"] = float(np.mean(ba))
            # full audit and counterfactual at this setting
            grp = d0.group.map({"control": "control", "pd_hw": "A", "pd_new": "B"}).values; c0 = cf[cf.test == test]
            for sname, cols in SETS.items():
                if sname == "Acquisition only": continue
                r = shortcut_audit(d0[cols].values, grp, d0[U.ACQ_NAMES].values, a.n_perm, 1000, 0)
                audit[f"{name}|{tn}|{sname}"] = {k: r[k] for k in ("A_task", "p_task", "A_batch", "p_batch", "SI", "SI_ci", "SI_reportable", "A_acq")}
                c = classifier_response(d0, c0, cols, ["pd_hw", "pd_new"], ("speed", "dt9"))
                cfr[f"{name}|{tn}|{sname}"] = dict(auc_orig=c["auc_orig"], auc_speed=c["speed"]["auc"], auc_dt9=c["dt9"]["auc"],
                                                     flip_speed=c["speed"]["flip_to_pd"])
        keys = [k for k in audit if k.startswith(name + "|")]
        for k, p in zip(keys, holm([audit[k]["p_batch"] for k in keys])): audit[k]["p_batch_holm"] = float(p)
        out[name] = res_cfg
        print(name, {k: round(v, 2) for k, v in res_cfg.items() if k.startswith("static")}, flush=True)
        for k in keys:
            r, c = audit[k], cfr[k]
            print(f"  {k:55s} task {r['A_task']:.2f} batch {r['A_batch']:.2f} (Holm {r['p_batch_holm']:.3f}) SI {r['SI']:.2f} | cf {c['auc_orig']:.2f}->{c['auc_speed']:.2f} / {c['auc_dt9']:.2f}", flush=True)
        (res_dir / "uci_sensitivity.json").write_text(json.dumps(dict(out, _audit=audit, _counterfactual=cfr), indent=1))
    print("done")
