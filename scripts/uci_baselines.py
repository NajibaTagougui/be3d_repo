"""Extra baselines for the UCI spiral audit (audit plan, section 2): handcrafted kinematic features and a small 1D-CNN.

    python experiments/scripts/uci_baselines.py --root <unzipped UCI folder>

Both baselines get the same three checks as the other feature sets:
  A_task  (all PD vs control), A_batch (pd_new vs pd_hw, both PD), shortcut index;
  counterfactual: the 15 controls re-acquired 2.2x faster / at 9 ms (see uci_counterfactual.py), scored by the model
  that left that control out.

Handcrafted set: literature-style tablet features (speed / acceleration / jerk statistics, numbers of velocity and
acceleration changes, speed entropy, tremor-band power, deviation from an Archimedean spiral). It is NOT a
reproduction of one specific published feature set. Classifier and tests as in shortcut_audit.py (ridge, exact
leave-one-subject-out, 999 permutations).

1D-CNN: 3 conv layers on 2.56 s windows of (vx, vy, speed) at 100 Hz, channel scaling fitted on the training fold,
subject score = mean window logit, leave-one-subject-out. 95% CIs from a stratified
bootstrap of the scores. Fixed architecture, no tuning; --cnn_seeds seeds (scores averaged over seeds) and a
--cnn_perm label-permutation test of the CNN batch AUC with full leave-one-subject-out refits.
"""
import argparse, json, sys, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from data.uci_spiral import GROUP_DIRS, make_recording, read_subject_file
from kinematics.compute import tremor_band_fraction
from utils.signal import butterworth_filter
from shortcut_audit import auc_cols, index, prep_stats, ridge_predict, shortcut_audit
from uci_counterfactual import reacquire
from uci_spiral import ACQ_NAMES, CUTOFF, FS

WIN, HOP = 256, 128
HC_NAMES = ["hc_speed_mean", "hc_speed_std", "hc_speed_median", "hc_speed_p95", "hc_speed_cv", "hc_acc_mean", "hc_acc_std", "hc_acc_p95",
            "hc_jerk_mean", "hc_jerk_std", "hc_jerk_p95", "hc_ncv_rate", "hc_nca_rate", "hc_duration", "hc_path_len", "hc_speed_entropy",
            "hc_speed_tremor", "hc_spiral_resid", "hc_spiral_turns", "hc_radial_tremor", "hc_radial_speed_ratio"]


def kin(seg, fs):
    xf = butterworth_filter(seg[:, :2], CUTOFF, fs); v = np.gradient(xf, 1 / fs, axis=0); s = np.linalg.norm(v, axis=1)
    return xf, v, s


def handcrafted(segs, fs=FS):
    S, A, J, P = [], [], [], []; ncv = nca = 0; dur = path = 0.0; tr, w = [], []
    for seg in segs:
        xf, v, s = kin(seg, fs); a = np.gradient(v, 1 / fs, axis=0); j = np.gradient(a, 1 / fs, axis=0); at = np.gradient(s, 1 / fs)
        S.append(s); A.append(np.linalg.norm(a, axis=1)); J.append(np.linalg.norm(j, axis=1)); P.append(xf)
        ncv += int((np.diff(np.sign(np.diff(s))) != 0).sum()); nca += int((np.diff(np.sign(np.diff(at))) != 0).sum())
        d = (len(seg) - 1) / fs; dur += d; path += float(np.linalg.norm(np.diff(xf, axis=0), axis=1).sum())
        tr.append(tremor_band_fraction(s, fs, band=(4.0, 7.0), total=(1.0, 12.0))); w.append(d)
    s, a, j, p = map(np.concatenate, (S, A, J, P))
    h = np.histogram(s / (s.max() + 1e-9), bins=20, range=(0, 1))[0] / len(s); ent = float(-(h[h > 0] * np.log(h[h > 0])).sum())
    c = p - p.mean(axis=0); r = np.linalg.norm(c, axis=1); th = np.unwrap(np.arctan2(c[:, 1], c[:, 0]))
    resid = r - np.polyval(np.polyfit(th, r, 1), th)                     # deviation from r = a + b*theta
    vr = np.gradient(r, 1 / fs)
    return dict(zip(HC_NAMES, [s.mean(), s.std(), np.median(s), np.percentile(s, 95), s.std() / (s.mean() + 1e-9),
                               a.mean(), a.std(), np.percentile(a, 95), j.mean(), j.std(), np.percentile(j, 95),
                               ncv / dur, nca / dur, dur, path, ent, float(np.dot(np.array(w) / sum(w), tr)),
                               resid.std() / (r.max() - r.min() + 1e-9), abs(th[-1] - th[0]) / (2 * np.pi),
                               tremor_band_fraction(resid, fs, band=(4.0, 7.0), total=(1.0, 12.0)), np.abs(vr).mean() / (s.mean() + 1e-9)]))


def windows(segs, fs=FS):
    out = []
    for seg in segs:
        _, v, s = kin(seg, fs); x = np.c_[v, s].T                         # 3 x T
        out += [x[:, k:k + WIN] for k in range(0, x.shape[1] - WIN + 1, HOP)]
    if not out:                                                           # no segment reaches one window: zero-pad the longest
        _, v, s = kin(max(segs, key=len), fs); x = np.c_[v, s].T; pad = np.zeros((3, WIN)); pad[:, :min(WIN, x.shape[1])] = x[:, :WIN]; out = [pad]
    return np.stack(out).astype(np.float32)


def load(root, speed, seed):
    """All recordings (original) plus the two re-acquired versions of every control."""
    rng = np.random.default_rng(seed); recs = []
    for group, rel in GROUP_DIRS.items():
        for p in sorted((Path(root) / rel).glob("*.txt")):
            arr = read_subject_file(p)
            for test in (0, 1):
                for cond in (("orig", "speed", "dt9") if group == "control" else ("orig",)):
                    a = arr if cond == "orig" else reacquire(arr, test, cond, speed, rng)
                    rec = make_recording(a, p.stem, group, test, fs_out=FS)
                    if rec["segments"]:
                        recs.append(dict(subject=p.stem, group=group, test=test, cond=cond, hc=handcrafted(rec["segments"]),
                                         win=windows(rec["segments"]), dt_native_ms=rec["dt_native_ms"], dup_frac=rec["dup_frac"]))
    return recs


def boot_ci(fn, strata, rng, n_boot=2000):
    b = [fn(np.concatenate([rng.choice(ix, len(ix)) for ix in strata])) for _ in range(n_boot)]
    return [float(np.nanpercentile(b, 2.5)), float(np.nanpercentile(b, 97.5))]


def auc1(s, y):
    return float(auc_cols(np.asarray(s, float)[:, None], np.asarray(y, float)[:, None])[0])


def cf_summary(s, y, s_cf):
    """AUC of patients vs shifted controls, and how the controls' scores moved."""
    out = {}; sp = s[y == 1]; s0 = s[y == 0]
    for c, v in s_cf.items():
        ok = ~np.isnan(v); out[c] = dict(n=int(ok.sum()), auc=auc1(np.r_[sp, v[ok]], np.r_[np.ones(len(sp)), np.zeros(ok.sum())]),
                                         frac_score_up=float((v[ok] > s0[ok]).mean()))
    return out


# ---------------------------------------------------------------- 1D-CNN
def cnn_fit_predict(Xtr, ytr, tests, seed, epochs=25):
    import torch, torch.nn as nn
    torch.manual_seed(seed)
    mu = Xtr.mean(axis=(0, 2), keepdims=True); sd = Xtr.std(axis=(0, 2), keepdims=True) + 1e-6
    net = nn.Sequential(nn.Conv1d(3, 16, 7, padding=3), nn.BatchNorm1d(16), nn.ReLU(), nn.MaxPool1d(2),
                        nn.Conv1d(16, 32, 5, padding=2), nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2),
                        nn.Conv1d(32, 32, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(32, 1))
    X = torch.from_numpy((Xtr - mu) / sd); y = torch.from_numpy(ytr.astype(np.float32))
    pos = float(ytr.mean()); loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((1 - pos) / max(pos, 1e-6)))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-3); g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        net.train(); perm = torch.randperm(len(X), generator=g)
        for k in range(0, len(X), 64):
            b = perm[k:k + 64]
            if len(b) < 2: continue
            opt.zero_grad(); loss_fn(net(X[b]).squeeze(1), y[b]).backward(); opt.step()
    net.eval()
    with torch.no_grad():
        return [float(net(torch.from_numpy((t - mu) / sd)).mean()) for t in tests]


def cnn_loso(items, y, extra=None, seed=0):
    """items: list of window arrays (one per subject). extra: {cond: list aligned with items (array or None)}."""
    n = len(items); s = np.zeros(n); s_cf = {c: np.full(n, np.nan) for c in (extra or {})}
    for i in range(n):
        tr = [k for k in range(n) if k != i]
        Xtr = np.concatenate([items[k] for k in tr]); ytr = np.concatenate([np.full(len(items[k]), y[k]) for k in tr])
        tests = [items[i]] + [extra[c][i] for c in s_cf if extra[c][i] is not None]
        p = cnn_fit_predict(Xtr, ytr, tests, seed + i); s[i] = p[0]
        for c, v in zip([c for c in s_cf if extra[c][i] is not None], p[1:]): s_cf[c][i] = v
    return s, s_cf


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); ap.add_argument("--speed", type=float, default=2.2)
    ap.add_argument("--n_perm", type=int, default=999); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--no_cnn", action="store_true")
    ap.add_argument("--cnn_seeds", type=int, default=3); ap.add_argument("--cnn_perm", type=int, default=19)
    ap.add_argument("--out", default=str(ROOT / "experiments/results"))
    a = ap.parse_args(); warnings.filterwarnings("ignore"); out = Path(a.out); rng = np.random.default_rng(a.seed); t0 = time.time()
    recs = load(a.root, a.speed, a.seed); print(f"loaded {len(recs)} recordings ({time.time() - t0:.0f} s)", flush=True)
    pd.DataFrame([dict(subject=r["subject"], group=r["group"], test=r["test"], cond=r["cond"], **r["hc"],
                       dt_native_ms=r["dt_native_ms"], dup_frac=r["dup_frac"]) for r in recs]).to_csv(out / "uci_handcrafted_features.csv", index=False)
    res = {}
    for test, tname in ((0, "static"), (1, "dynamic")):
        R = [r for r in recs if r["test"] == test and r["cond"] == "orig"]
        cfmap = {(r["subject"], r["cond"]): r for r in recs if r["test"] == test and r["cond"] != "orig"}
        g = np.array([r["group"] for r in R]); y = (g != "control").astype(float); pat = g != "control"; yb = (g[pat] == "pd_new").astype(float)
        grp = np.where(g == "control", "control", np.where(g == "pd_hw", "A", "B"))
        strata = [np.where(g == k)[0] for k in ("control", "pd_hw", "pd_new")]

        # handcrafted: audit + counterfactual
        X = np.array([[r["hc"][k] for k in HC_NAMES] for r in R]); Xacq = np.array([[r[k] for k in ACQ_NAMES] for r in R])
        h = shortcut_audit(X, grp, Xacq, a.n_perm, 2000, a.seed)
        s = np.zeros(len(R)); s_cf = {c: np.full(len(R), np.nan) for c in ("speed", "dt9")}; stats = prep_stats(X)
        for i in range(len(R)):
            tr = np.arange(len(R)) != i; s[i] = ridge_predict(X[tr], y[tr], X[i], stats=stats)[0]
            for c in s_cf:
                r = cfmap.get((R[i]["subject"], c)) if y[i] == 0 else None
                if r is not None: s_cf[c][i] = ridge_predict(X[tr], y[tr], np.array([r["hc"][k] for k in HC_NAMES]), stats=stats)[0]
        h["counterfactual"] = cf_summary(s, y, {c: v[y == 0] for c, v in s_cf.items()})
        res[f"{tname}|Handcrafted kinematic"] = h
        print(f"{tname} handcrafted done ({time.time() - t0:.0f} s)", flush=True)

        if not a.no_cnn:
            import torch; torch.set_num_threads(8)
            items = [r["win"] for r in R]; items_b = [w for w, p in zip(items, pat) if p]
            extra = {c: [cfmap[(r["subject"], c)]["win"] if (r["group"] == "control" and (r["subject"], c) in cfmap) else None for r in R] for c in ("speed", "dt9")}
            per_seed, ST, SB, SCF = [], [], [], {c: [] for c in extra}
            for k in range(a.cnn_seeds):
                sd_ = a.seed + 1000 * k
                st, st_cf = cnn_loso(items, y, extra, sd_); sb, _ = cnn_loso(items_b, yb, None, sd_)
                ST.append(st); SB.append(sb)
                for c in extra: SCF[c].append(st_cf[c])
                cfk = cf_summary(st, y, {c: v[y == 0] for c, v in st_cf.items()})
                per_seed.append(dict(seed=sd_, A_task=auc1(st, y), A_batch=auc1(sb, yb), auc_speed=cfk["speed"]["auc"], auc_dt9=cfk["dt9"]["auc"]))
                print(f"{tname} CNN seed {sd_}: task {per_seed[-1]['A_task']:.2f} batch {per_seed[-1]['A_batch']:.2f} ({time.time() - t0:.0f} s)", flush=True)
            # seed ensemble: mean score over seeds
            st, sb = np.mean(ST, axis=0), np.mean(SB, axis=0); st_cf = {c: np.mean(v, axis=0) for c, v in SCF.items()}
            sb_full = np.full(len(R), np.nan); sb_full[pat] = sb
            at, ab = auc1(st, y), auc1(sb, yb)
            # label-permutation test of the batch AUC (batch labels permuted among patients, full LOSO refit, first seed)
            null = []
            for q in range(a.cnn_perm):
                ybp = rng.permutation(yb); null.append(auc1(cnn_loso(items_b, ybp, None, a.seed + 7919 * (q + 1))[0], ybp))
                print(f"{tname} CNN batch permutation {q + 1}/{a.cnn_perm}: {null[-1]:.2f} ({time.time() - t0:.0f} s)", flush=True)
            ab0 = per_seed[0]["A_batch"]
            f_t = lambda ix: auc1(st[ix], y[ix]); f_b = lambda ix: auc1(sb_full[ix][pat[ix]], (g[ix][pat[ix]] == "pd_new"))
            f_si = lambda ix: index(max(f_b(ix) - 0.5, 0), max(f_t(ix) - 0.5, 0))
            ps = lambda key: [float(np.mean([r[key] for r in per_seed])), float(np.std([r[key] for r in per_seed]))]
            res[f"{tname}|1D-CNN (vx, vy, speed)"] = dict(A_task=at, A_task_ci=boot_ci(f_t, strata, rng), A_batch=ab, A_batch_ci=boot_ci(f_b, strata, rng),
                                                         SI=index(max(ab - 0.5, 0), max(at - 0.5, 0)), SI_ci=boot_ci(f_si, strata, rng),
                                                         n_windows=int(sum(len(w) for w in items)), n_seeds=a.cnn_seeds, per_seed=per_seed,
                                                         seed_mean_sd=dict(A_task=ps("A_task"), A_batch=ps("A_batch"), auc_speed=ps("auc_speed"), auc_dt9=ps("auc_dt9")),
                                                         n_perm_batch=a.cnn_perm, perm_null_batch=null,
                                                         p_batch=float((1 + sum(v >= ab0 - 1e-12 for v in null)) / (1 + len(null))) if null else float("nan"),
                                                         counterfactual=cf_summary(st, y, {c: v[y == 0] for c, v in st_cf.items()}))
            (out / "uci_baselines.json").write_text(json.dumps(res, indent=1))
    (out / "uci_baselines.json").write_text(json.dumps(res, indent=1))
    for k, r in res.items():
        cf = r["counterfactual"]; p = (f"p_task {r['p_task']:.3f}, " if "p_task" in r else "") + (f"p_batch {r['p_batch']:.3f}, " if "p_batch" in r else "")
        print(f"{k:34s} A_task {r['A_task']:.2f}  A_batch {r['A_batch']:.2f}  {p}SI {r['SI']:.2f} [{r['SI_ci'][0]:.2f},{r['SI_ci'][1]:.2f}]"
              f"  | A_task after speed-up {cf['speed']['auc']:.2f} (scores up in {cf['speed']['frac_score_up']:.0%} of controls), after 9 ms {cf['dt9']['auc']:.2f}")
    print("saved", out / "uci_baselines.json")
