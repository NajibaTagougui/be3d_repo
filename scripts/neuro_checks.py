"""Experiment 4: sanity checks of the two hypothesis-driven descriptors (SIMULATED data).

 * min-jerk distance: positive control = strokes with exactly Beta(3,3) timing (distance should be ~0);
 * two-thirds power-law slope: positive control = harmonic motion on an ellipse (slope -1/3);
   negative control = the project's generator, which decouples speed from curvature by construction
   (a slope near -1/3 there would indicate a bug, not physiology);
 * how both descriptors move with simulated severity under the Beta generator.
"""
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from data.synthetic import _arc_piece, _beta_prog, _rand_rotation, generate_trajectory
from models.pipeline import BetaEllipticPipeline

FS, N = 100.0, 100
pipe = BetaEllipticPipeline(FS)


def med(xs):
    xs = [x for x in xs if np.isfinite(x)]
    return (float(np.median(xs)), float(np.percentile(xs, 25)), float(np.percentile(xs, 75)), len(xs)) if xs else (np.nan,) * 3 + (0,)


def single_stroke(seed, alpha, beta, noise=0.5):
    rng = np.random.default_rng(seed)
    a = rng.uniform(50, 120); b = a * rng.uniform(0.3, 0.9)
    rot = _rand_rotation(rng)
    pts, _, _ = _arc_piece(np.zeros(3), rot[:, 0], rot[:, 1], a, b, rng.uniform(0, 6.28),
                           rng.uniform(0.7 * np.pi, 1.5 * np.pi), rng.uniform(0.4, 0.8), FS, _beta_prog(alpha, beta))
    return pts + rng.normal(0, noise, pts.shape)


def harmonic(seed, noise=0.5):
    rng = np.random.default_rng(seed)
    a = rng.uniform(50, 120); b = a * rng.uniform(0.3, 0.7)
    rot = _rand_rotation(rng)
    th = 2 * np.pi * 1.0 * np.arange(0, 1.0, 1 / FS)       # constant angular speed (harmonic)
    x = (a * np.cos(th))[:, None] * rot[:, 0] + (b * np.sin(th))[:, None] * rot[:, 1]
    return x + rng.normal(0, noise, x.shape)


out = {}
# positive control: minimum-jerk timing
d, al, be = [], [], []
for i in range(N):
    res = pipe.run(single_stroke(i, 3.0, 3.0))
    sm = pipe.neuro_summary(res); d.append(sm["mj_dist"])
    al += [r.beta.alpha for r in res if r.beta.success]; be += [r.beta.beta_param for r in res if r.beta.success]
out["minjerk_control"] = dict(mj_dist=med(d), alpha=med(al), beta=med(be))
# contrast: a clearly non-minimum-jerk stroke (alpha=2, beta=6)
d2 = [pipe.neuro_summary(pipe.run(single_stroke(500 + i, 2.0, 6.0)))["mj_dist"] for i in range(N)]
out["non_minjerk_control"] = dict(mj_dist=med(d2))
# power law: harmonic positive control vs generator negative control
out["powerlaw_harmonic"] = dict(slope=med([pipe.neuro_summary(pipe.run(harmonic(i)))["pl_slope"] for i in range(N)]))
neg = []
for i in range(N):
    s = generate_trajectory(3, FS, 0.5, 0.0, seed=900 + i)
    neg.append(pipe.neuro_summary(pipe.run(s["trajectory"]))["pl_slope"])
out["powerlaw_generator_negative_control"] = dict(slope=med(neg))
# noise dependence of the negative control (is the spurious slope a noise artefact?)
out["powerlaw_negative_control_vs_noise"] = {}
for nz in (0.0, 0.5, 2.0):
    out["powerlaw_negative_control_vs_noise"][str(nz)] = med([
        pipe.neuro_summary(pipe.run(generate_trajectory(3, FS, nz, 0.0, seed=900 + i)["trajectory"]))["pl_slope"]
        for i in range(N)])
# severity dependence (Beta generator)
sev = {}
for s_ in (0.0, 0.25, 0.5, 1.0):
    mj, pl = [], []
    for i in range(N):
        sm = pipe.neuro_summary(pipe.run(generate_trajectory(4, FS, 0.5, s_, seed=7000 + i)["trajectory"]))
        mj.append(sm["mj_dist"]); pl.append(sm["pl_slope"])
    sev[str(s_)] = dict(mj_dist=med(mj), pl_slope=med(pl))
out["severity"] = sev
(ROOT / "experiments/results/neuro_checks.json").write_text(json.dumps(out, indent=2))
f = lambda t: f"median {t[0]:.3f} (IQR {t[1]:.3f}-{t[2]:.3f}, n={t[3]})"
print("min-jerk control   mj_dist:", f(out["minjerk_control"]["mj_dist"]), "| alpha", f(out["minjerk_control"]["alpha"]), "| beta", f(out["minjerk_control"]["beta"]))
print("non-min-jerk (2,6) mj_dist:", f(out["non_minjerk_control"]["mj_dist"]))
print("power law harmonic slope  :", f(out["powerlaw_harmonic"]["slope"]))
print("power law generator slope :", f(out["powerlaw_generator_negative_control"]["slope"]))
for k, v in out["powerlaw_negative_control_vs_noise"].items():
    print(f"negative control, noise {k} mm: slope {f(v)}")
for k, v in sev.items():
    print(f"severity {k}: mj_dist {f(v['mj_dist'])} | pl_slope {f(v['pl_slope'])}")
