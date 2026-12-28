"""Per-stroke diagnostics on DexYCB (REAL DATA; run on your machine after run_dexycb.py).

Question it answers: is the large minimum-jerk distance on real reaches (d_MJ) a property of the strokes, or an
artefact of strokes truncated at the sequence edges, Beta fits sitting on their bounds, or poor fits?

    python experiments/scripts/dexycb_diagnostics.py --serial 6
Writes experiments/results/dexycb_strokes.csv, dexycb_diagnostics.json and dexycb_diagnostics.png.
"""
import argparse, json, os, sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from data.dexycb_loader import DexYCBTrajectories, available_serials
from models.pipeline import BetaEllipticPipeline

ap = argparse.ArgumentParser()
ap.add_argument("--root", default=os.environ.get("DEX_YCB_DIR"))
ap.add_argument("--serial", type=int, default=None, help="camera index (default: first available)")
ap.add_argument("--fs", type=float, default=30.0)
ap.add_argument("--cutoff", type=float, default=8.0)
ap.add_argument("--max_sequences", type=int, default=None)
ap.add_argument("--out_dir", default=str(ROOT / "experiments/results"))
a = ap.parse_args()
assert a.root, "set --root or DEX_YCB_DIR"
cam = a.serial if a.serial is not None else available_serials(a.root)[0]
out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)

pipe = BetaEllipticPipeline(a.fs, cutoff_hz=a.cutoff)
lo, hi = pipe.beta_fitter.lo, pipe.beta_fitter.hi
rows = []
for smp in DexYCBTrajectories(a.root, [cam], fs=a.fs, max_sequences=a.max_sequences):
    res = pipe.run(smp["trajectory"])
    n = len(res)
    for k, r in enumerate(res):
        sp = r.speed
        pk = float(sp.max()) + 1e-9
        b = r.beta
        rows.append(dict(
            subject=smp["subject"], sequence=smp["sequence"], k=k, n_strokes=n,
            position="only" if n == 1 else ("first" if k == 0 else ("last" if k == n - 1 else "middle")),
            n_frames=r.end - r.start + 1, duration=(r.end - r.start) / a.fs,
            alpha=b.alpha, beta=b.beta_param, t_peak=r.feats["t_peak"], d_mj=r.feats["mj_dist"],
            bound_hit=bool(b.success and (min(b.alpha, b.beta_param) < lo + 0.02 or max(b.alpha, b.beta_param) > hi - 0.1)),
            beta_r2=b.r_squared, start_speed_ratio=float(sp[0] / pk), end_speed_ratio=float(sp[-1] / pk),
            arc=r.arc.kind, path_len=r.arc.length, st_rmse=r.st_rmse))
df = pd.DataFrame(rows)
df.to_csv(out / "dexycb_strokes.csv", index=False)
ok = df[np.isfinite(df.d_mj)]
trunc = (ok.start_speed_ratio > 0.3) | (ok.end_speed_ratio > 0.3)
clean = ok[(~trunc) & (~ok.bound_hit) & (ok.beta_r2 > 0.95)]
q = lambda s: [float(s.quantile(p)) for p in (0.25, 0.5, 0.75)]
summ = dict(
    camera=cam, n_strokes=int(len(df)), n_with_beta=int(len(ok)),
    share_by_position=df.position.value_counts(normalize=True).round(3).to_dict(),
    d_mj_overall=q(ok.d_mj), alpha=q(ok.alpha), beta=q(ok.beta), t_peak=q(ok.t_peak),
    share_bound_hit=float(ok.bound_hit.mean()), share_truncated=float(trunc.mean()),
    share_r2_below_0p8=float((ok.beta_r2 < 0.8).mean()),
    d_mj_by_position={p: q(g.d_mj) for p, g in ok.groupby("position")},
    d_mj_median_by_subject={int(s): float(g.d_mj.median()) for s, g in ok.groupby("subject")},
    share_bound_hit_by_position=ok.groupby("position").bound_hit.mean().round(3).to_dict(),
    share_start_truncated_among_first=float((df[df.position == "first"].start_speed_ratio > 0.3).mean()),
    share_end_truncated_among_last=float((df[df.position == "last"].end_speed_ratio > 0.3).mean()),
    share_end_truncated_among_first=float((df[df.position == "first"].end_speed_ratio > 0.3).mean()),
    share_start_truncated_among_last=float((df[df.position == "last"].start_speed_ratio > 0.3).mean()),
    n_clean=int(len(clean)), d_mj_clean=q(clean.d_mj) if len(clean) else None,
    t_peak_clean=q(clean.t_peak) if len(clean) else None)
(out / "dexycb_diagnostics.json").write_text(json.dumps(summ, indent=2))
print(json.dumps(summ, indent=1))

fig, axs = plt.subplots(1, 4, figsize=(13, 3))
for ax, col, ttl in zip(axs, ["alpha", "beta", "t_peak", "d_mj"], [r"$\alpha$", r"$\beta$", r"$t^*$ (peak time)", r"$d_{MJ}$"]):
    for pos, g in ok.groupby("position"):
        ax.hist(g[col].clip(upper=ok[col].quantile(0.99)), bins=25, alpha=0.5, label=pos)
    ax.set_title(ttl, fontsize=9)
axs[0].legend(fontsize=7, frameon=False)
fig.tight_layout(); fig.savefig(out / "dexycb_diagnostics.png", dpi=130)
print("saved:", out / "dexycb_strokes.csv", "|", out / "dexycb_diagnostics.png")
