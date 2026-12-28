"""Sanity-check a DexYCB download before the real experiments.

    python experiments/scripts/check_dexycb.py --root D:\\path\\to\\dex-ycb-20210415

Prints which subjects/cameras are present, loads a few sequences, runs the pipeline, flags implausible values
(units, frame rate) and saves a diagnostic figure to experiments/results/dexycb_check.png.
"""
import argparse, os, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from data.dexycb_loader import SERIALS, SUBJECTS, DexYCBTrajectories, available_serials
from kinematics.compute import compute_speed, compute_velocity
from models.pipeline import BetaEllipticPipeline
from utils.signal import butterworth_filter

ap = argparse.ArgumentParser()
ap.add_argument("--root", default=os.environ.get("DEX_YCB_DIR"))
ap.add_argument("--max_seqs", type=int, default=6)
ap.add_argument("--fs", type=float, default=30.0)
ap.add_argument("--cutoff", type=float, default=8.0)
a = ap.parse_args()
assert a.root and Path(a.root).is_dir(), "set --root (or DEX_YCB_DIR) to the folder that contains the subject folders"
root = Path(a.root)

present = [i for i, s in enumerate(SUBJECTS) if (root / s).is_dir()]
print(f"Subjects found ({len(present)}/{len(SUBJECTS)}):")
for i in present:
    seqs = [p for p in (root / SUBJECTS[i]).iterdir() if p.is_dir()]
    n_meta = sum((p / "meta.yml").exists() for p in seqs)
    print(f"  {SUBJECTS[i]}: {len(seqs)} sequence folders, {n_meta} with meta.yml")
ids = available_serials(a.root)
print("Camera folders found in the first sequence:", [(i, SERIALS[i]) for i in ids] or "NONE")
if not ids:
    sys.exit("No known camera-serial folders found. The folder layout should be <subject>/<sequence>/<serial>/labels_XXXXXX.npz")
print(f"-> use:  --serials {' '.join(map(str, ids[:2]))}   (or --serials auto)\n")

ds = DexYCBTrajectories(a.root, ids[:1], fs=a.fs, subjects=present, max_sequences=a.max_seqs)
pipe = BetaEllipticPipeline(a.fs, cutoff_hz=a.cutoff)
print(f"{'subject':>8} {'sequence':>16} {'frames':>6} {'dur(s)':>6} {'path(mm)':>9} {'peak(mm/s)':>10} {'strokes':>7} {'betaR2':>7}  flags")
first = None
for smp in ds:
    x = smp["trajectory"]
    xf = butterworth_filter(x, a.cutoff, a.fs)
    sp = compute_speed(compute_velocity(xf, a.fs))
    path = float(np.linalg.norm(np.diff(xf, axis=0), axis=1).sum())
    res = pipe.run(x)
    r2 = np.nanmedian([r.beta.r_squared for r in res]) if res else np.nan
    flags = []
    if not 30 <= path <= 2000: flags.append("path outside 30-2000 mm: check units")
    if not 100 <= sp.max() <= 4000: flags.append("peak speed outside 100-4000 mm/s: check units/fps")
    print(f"{smp['subject']:>8} {smp['sequence']:>16} {len(x):>6} {(len(x)-1)/a.fs:>6.2f} {path:>9.0f} {sp.max():>10.0f} {len(res):>7} {r2:>7.3f}  {'; '.join(flags)}")
    if first is None:
        first = (xf, sp, res)
print("\nskipped:", ds.skipped)
if first is None:
    sys.exit("No sequence could be loaded (all skipped). Check that labels_*.npz files are present and contain hand labels.")
xf, sp, res = first
fig = plt.figure(figsize=(10, 3.6))
ax = fig.add_subplot(121, projection="3d"); ax.plot(*xf.T, lw=1.3)
for r in res:
    ax.plot(*r.points.T, lw=2.2)
ax.set_title("wrist path (mm), strokes coloured", fontsize=9)
ax2 = fig.add_subplot(122); t = np.arange(len(sp)) / a.fs; ax2.plot(t, sp, color="0.5")
for r in res:
    ax2.axvline(t[r.start], color="r", lw=0.7)
ax2.set_xlabel("time (s)"); ax2.set_ylabel("speed (mm/s)"); ax2.set_title("speed and detected stroke boundaries", fontsize=9)
fig.tight_layout()
out = ROOT / "experiments/results/dexycb_check.png"; out.parent.mkdir(parents=True, exist_ok=True); fig.savefig(out, dpi=130)
print("figure saved:", out)
