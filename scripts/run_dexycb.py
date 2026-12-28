"""Experiment 3: healthy normative reference on DexYCB (REAL DATA; run on your machine).

    export DEX_YCB_DIR=/path/to/dex-ycb
    python experiments/scripts/run_dexycb.py --serials 0 1 --joint wrist

Writes <out_dir>/dexycb_features.csv, dexycb_summary.json and LaTeX macros/tables that the
paper \\input's. DexYCB contains healthy subjects only -> this yields a normative reference,
not disease results.
"""
import argparse, json, os, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from data.dexycb_loader import DexYCBTrajectories, available_serials
from kinematics.compute import BASELINE_NAMES, baseline_features
from models.pipeline import AGG_NAMES, BetaEllipticPipeline
from utils.signal import butterworth_filter


def eta_squared(values, groups):
    """Between-subject share of variance (one-way ANOVA SS_between / SS_total)."""
    v, g = np.asarray(values, float), np.asarray(groups)
    ok = np.isfinite(v)
    v, g = v[ok], g[ok]
    sst = ((v - v.mean()) ** 2).sum()
    ssb = sum(len(v[g == k]) * (v[g == k].mean() - v.mean()) ** 2 for k in np.unique(g))
    return float(ssb / (sst + 1e-12))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("DEX_YCB_DIR"))
    ap.add_argument("--serials", nargs="+", default=["auto"],
                    help="camera indices into SERIALS, or 'auto' = first two camera folders found")
    ap.add_argument("--joint", default="wrist")
    ap.add_argument("--fs", type=float, default=30.0)
    ap.add_argument("--cutoff", type=float, default=8.0)
    ap.add_argument("--max_sequences", type=int, default=None)
    ap.add_argument("--out_dir", default=str(ROOT / "paper/generated"))
    a = ap.parse_args()
    assert a.root, "set --root or DEX_YCB_DIR"
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    serials = available_serials(a.root)[:2] if a.serials == ["auto"] else [int(x) for x in a.serials]
    assert serials, f"no camera folders found under {a.root}; run check_dexycb.py"
    print("using camera indices:", serials)

    ds = DexYCBTrajectories(a.root, serials, a.joint, a.fs, max_sequences=a.max_sequences)
    pipe = BetaEllipticPipeline(a.fs, cutoff_hz=a.cutoff)
    rows = []
    for smp in ds:
        res = pipe.run(smp["trajectory"])
        fv = pipe.feature_vector(res, a.fs)
        bf = baseline_features(butterworth_filter(smp["trajectory"], a.cutoff, a.fs), a.fs)
        st = [r.st_rmse for r in res if np.isfinite(r.st_rmse)]
        mj = pipe.neuro_summary(res)["mj_dist"]
        rows.append(dict(subject=smp["subject"], sequence=smp["sequence"], camera=smp["camera"],
                         side=smp["mano_side"], ycb_id=smp["ycb_id"], n_frames=len(smp["trajectory"]),
                         st_rmse_med=float(np.median(st)) if st else np.nan, mj_dist_med=mj,
                         **dict(zip(AGG_NAMES, fv)), **{f"bl_{k}": bf[k] for k in BASELINE_NAMES}))
    df = pd.DataFrame(rows)
    if df.empty:
        sys.exit(f"No usable sequences found (skipped: {ds.skipped}). Run check_dexycb.py to diagnose.")
    df.to_csv(out / "dexycb_features.csv", index=False)

    first = df[df.camera == serials[0]]
    summ = dict(n_rows=int(len(df)), n_sequences=int(len(first)), n_subjects=int(first.subject.nunique()),
                skipped=ds.skipped, median_n_strokes=float(first.n_strokes.median()),
                frac_single_stroke=float((first.n_strokes == 1).mean()),
                beta_r2_median=float(first.beta_r2_mean.median()),
                st_rmse_median=float(first.st_rmse_med.median()),
                line_frac_mean=float(first.line_frac.mean()), mj_dist_median=float(first.mj_dist_med.median()),
                feature_median_iqr={n: [float(first[n].median()), float(first[n].quantile(.25)),
                                         float(first[n].quantile(.75))]
                                    for n in ["alpha_mean", "beta_mean", "t_peak_mean", "sym_mean",
                                              "duration_mean", "a_mean", "b_mean", "sweep_mean"]},
                eta2_between_subject={n: eta_squared(first[n], first.subject)
                                      for n in ["alpha_mean", "t_peak_mean", "sym_mean", "duration_mean",
                                                "a_mean", "n_strokes"]})
    if len(serials) > 1:
        c0, c1 = serials[:2]
        m = df[df.camera == c0].merge(df[df.camera == c1], on=["subject", "sequence"], suffixes=("_0", "_1"))
        rho = [spearmanr(m[f"{n}_0"], m[f"{n}_1"], nan_policy="omit")[0]
               for n in ["alpha_mean", "t_peak_mean", "sym_mean", "duration_mean", "a_mean", "b_mean"]]
        summ["cross_view_spearman_median"] = float(np.nanmedian(rho))
        summ["cross_view_pairs"] = int(len(m))
    (out / "dexycb_summary.json").write_text(json.dumps(summ, indent=2))

    f = lambda x, d=2: f"{x:.{d}f}"
    mac = {"dexNseq": str(summ["n_sequences"]), "dexNsubj": str(summ["n_subjects"]),
           "dexMedStrokes": f(summ["median_n_strokes"], 1), "dexSingle": f(100 * summ["frac_single_stroke"], 0),
           "dexBetaR": f(summ["beta_r2_median"]), "dexRmse": f(summ["st_rmse_median"], 1),
           "dexLine": f(100 * summ["line_frac_mean"], 0), "dexMJ": f(summ["mj_dist_median"]),
           "dexCross": f(summ["cross_view_spearman_median"]) if "cross_view_spearman_median" in summ else "n/a"}
    (out / "dexycb_macros.tex").write_text("\n".join(f"\\renewcommand{{\\{k}}}{{{v}}}" for k, v in mac.items()) + "\n")
    print(json.dumps({k: v for k, v in summ.items() if not isinstance(v, dict)}, indent=1))
