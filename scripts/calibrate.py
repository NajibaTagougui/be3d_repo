"""Calibration of the same-diagnosis batch permutation test and the shortcut index (audit plan, section 4).

    python experiments/scripts/calibrate.py --n_sim 1000 --n_perm 999

Design matches the UCI sample: 15 controls, patient batches of 25 (A) and 36 (B). Two feature sets are simulated:
"speed-dependent" (8 features, like global kinematics) and "speed-invariant" (10 features, like Beta shape). Features are
correlated (equicorrelation ``--rho`` within a set). A disease effect shifts 3 features of each set in all patients; an
acquisition shortcut shifts every speed-dependent feature by ``off_A`` in batch A and ``off_B`` in batch B (SD units,
alternating sign across features) and leaves the speed-invariant set untouched.
Reported per scenario and feature set: rejection rate of H0 "no batch information" at alpha (with Monte Carlo SE),
rejection rate of the task test, mean A_task / A_batch, and the median shortcut index among simulations where the
task test passes. All AUCs are exact leave-one-out (see shortcut_audit.py).
"""
import argparse, json, time
from pathlib import Path
import numpy as np
from shortcut_audit import index, loo_auc_test

ROOT = Path(__file__).resolve().parents[2]
N_CTRL, N_A, N_B = 15, 25, 36
SCENARIOS = {  # name: (disease effect in SD, offset batch A, offset batch B)
    "Null, no shortcut": (0.0, 0.0, 0.0),
    "Very weak shortcut (-0.1 / +0.15)": (0.0, -0.1, 0.15),
    "Weak shortcut (-0.3 / +0.4)": (0.0, -0.3, 0.4),
    "Strong shortcut (-0.8 / +1.2)": (0.0, -0.8, 1.2),
    "Disease effect, no shortcut": (0.8, 0.0, 0.0),
    "Disease effect + weak shortcut": (0.8, -0.3, 0.4),
    "Disease effect + strong shortcut": (0.8, -0.8, 1.2),
}


def draw(rng, n, p, rho):
    return np.sqrt(rho) * rng.standard_normal((n, 1)) + np.sqrt(1 - rho) * rng.standard_normal((n, p))


def simulate(rng, disease, off_a, off_b, rho):
    group = np.r_[["control"] * N_CTRL, ["A"] * N_A, ["B"] * N_B]; n = len(group); pat = group != "control"
    sets = {}
    for name, p, shortcut in (("speed-dependent", 8, True), ("speed-invariant", 10, False)):
        X = draw(rng, n, p, rho)
        X[pat, :3] += disease * np.array([1.0, -1.0, 1.0])
        if shortcut:
            sign = np.where(np.arange(p) % 2 == 0, 1.0, -1.0)
            X[group == "A"] += off_a * sign; X[group == "B"] += off_b * sign
        sets[name] = X
    return group, sets


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--n_sim", type=int, default=1000); ap.add_argument("--n_perm", type=int, default=999)
    ap.add_argument("--rho", type=float, default=0.5); ap.add_argument("--alpha", type=float, default=0.05); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT / "experiments/results/shortcut_calibration.json"))
    a = ap.parse_args(); rng = np.random.default_rng(a.seed); res = {}; t0 = time.time()
    for sc, (dis, oa, ob) in SCENARIOS.items():
        acc = {k: dict(pb=[], pt=[], ab=[], at=[], si=[]) for k in ("speed-dependent", "speed-invariant")}
        for _ in range(a.n_sim):
            group, sets = simulate(rng, dis, oa, ob, a.rho)
            y = (group != "control").astype(float); pat = group != "control"; yb = (group[pat] == "B").astype(float)
            for k, X in sets.items():
                at, _, pt = loo_auc_test(X, y, a.n_perm, rng); ab, _, pb = loo_auc_test(X[pat], yb, a.n_perm, rng)
                d = acc[k]; d["pb"].append(pb); d["pt"].append(pt); d["ab"].append(ab); d["at"].append(at)
                d["si"].append(index(max(ab - 0.5, 0), max(at - 0.5, 0)) if pt < a.alpha else np.nan)
        for k, d in acc.items():
            rb = float(np.mean(np.array(d["pb"]) < a.alpha)); rt = float(np.mean(np.array(d["pt"]) < a.alpha)); si = np.array(d["si"])
            res[f"{sc}|{k}"] = dict(reject_batch=rb, se=float(np.sqrt(rb * (1 - rb) / a.n_sim)), reject_task=rt,
                                    mean_A_batch=float(np.mean(d["ab"])), mean_A_task=float(np.mean(d["at"])),
                                    SI_median=float(np.nanmedian(si)) if np.isfinite(si).any() else float("nan"),
                                    SI_iqr=[float(np.nanpercentile(si, 25)), float(np.nanpercentile(si, 75))] if np.isfinite(si).any() else None)
        print(f"done: {sc}  ({time.time() - t0:.0f} s)", flush=True)
    Path(a.out).write_text(json.dumps(dict(n_sim=a.n_sim, n_perm=a.n_perm, rho=a.rho, alpha=a.alpha, seed=a.seed,
                                           n=dict(control=N_CTRL, A=N_A, B=N_B), results=res), indent=1))
    print(f"\n{a.n_sim} simulations, {a.n_perm} permutations, rho = {a.rho}, alpha = {a.alpha}")
    print(f"{'scenario':34s} {'feature set':16s} reject batch (SE)  reject task  A_task  A_batch  SI median [IQR]")
    for key, r in res.items():
        sc, k = key.split("|"); si = f"{r['SI_median']:.2f} [{r['SI_iqr'][0]:.2f},{r['SI_iqr'][1]:.2f}]" if r["SI_iqr"] else "n/a"
        print(f"{sc:34s} {k:16s} {r['reject_batch']:.3f} ({r['se']:.3f})      {r['reject_task']:.3f}        {r['mean_A_task']:.2f}    {r['mean_A_batch']:.2f}     {si}")
    print("saved", a.out)
