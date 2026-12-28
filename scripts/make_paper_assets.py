"""Build figures, LaTeX tables and number macros from experiments/results/*.json."""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from data.synthetic import generate_trajectory
from fitting.beta_fitter import beta_velocity_model
from kinematics.compute import compute_speed, compute_velocity
from models.pipeline import BetaEllipticPipeline
from utils.signal import butterworth_filter

GEN = ROOT / "paper/generated"; FIG = ROOT / "paper/figures"
GEN.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
val = json.load(open(ROOT / "experiments/results/validation.json"))
pdj = json.load(open(ROOT / "experiments/results/pd_sensitivity.json"))
pd_ = pdj["beta_generator"]; pl_ = pdj["lognormal_generator"]
esc = lambda s: s.replace("_", r"\_")

# ── macros ────────────────────────────────────────────────────────────────────
mac = {}
for r, k in zip(val, ["Zero", "Half", "One", "Two"]):
    mac[f"valFthree{k}"] = f"{r['boundary_f1_tol3']:.2f}"
    mac[f"valFsix{k}"] = f"{r['boundary_f1_tol6']:.2f}"
    mac[f"valExact{k}"] = f"{100*r['count_exact']:.0f}"
    mac[f"valAlpha{k}"] = f"{100*r['alpha_relerr_med']:.1f}"
    mac[f"valA{k}"] = f"{100*r['a_relerr_med']:.1f}"
    mac[f"valSt{k}"] = f"{r['st_rmse_med']:.2f}"
    mac[f"valStNinety{k}"] = f"{r['st_rmse_p90']:.1f}"
    mac[f"valBetaR{k}"] = f"{r['beta_r2_med']:.3f}"
    mac[f"valNormal{k}"] = f"{r['normal_err_deg_med']:.2f}"
sev_key = {"0.05": "SevA", "0.1": "SevB", "0.15": "SevC", "0.25": "SevD", "0.5": "SevE", "1.0": "SevF"}
set_key = {"BE (all)": "BEall", "BE timing (Beta)": "BEtim", "BE geometry (ellipse)": "BEgeo",
           "Stroke count/duration": "Cnt", "Global kinematics": "Glob", "BE + global": "Both",
           "SLN timing (lognormal)": "SLNtim", "SLN (all)": "SLNall"}
for prefix, src in (("auc", pd_), ("aucLN", pl_)):
    for sv, d in src["auc"].items():
        for nm, v in d.items():
            mac[f"{prefix}{sev_key[sv]}{set_key[nm]}"] = f"{v['auc']:.2f}"
mac["fitRbetaB"], mac["fitRlnB"] = f"{pd_['healthy_fit_r2']['beta']:.3f}", f"{pd_['healthy_fit_r2']['lognormal']:.3f}"
mac["fitRbetaL"], mac["fitRlnL"] = f"{pl_['healthy_fit_r2']['beta']:.3f}", f"{pl_['healthy_fit_r2']['lognormal']:.3f}"
mac["pdNhealthy"], mac["pdNpd"] = str(pdj["n_healthy"]), str(pdj["n_pd"])
mac["maxGapBESLN"] = f"{max(abs(sr['auc'][k]['BE (all)']['auc'] - sr['auc'][k]['SLN (all)']['auc']) for sr in (pd_, pl_) for k in sr['auc']):.2f}"

# ── neuro checks (macros + table) ──
nc = json.load(open(ROOT / "experiments/results/neuro_checks.json"))
neg = lambda v: f"\\ensuremath{{{v:.2f}}}" if v < 0 else f"{v:.2f}"
mac["ncMJctrl"] = f"{nc['minjerk_control']['mj_dist'][0]:.3f}"
mac["ncAlphaCtrl"], mac["ncBetaCtrl"] = f"{nc['minjerk_control']['alpha'][0]:.2f}", f"{nc['minjerk_control']['beta'][0]:.2f}"
mac["ncMJnon"] = f"{nc['non_minjerk_control']['mj_dist'][0]:.2f}"
mac["ncPLharm"] = neg(nc["powerlaw_harmonic"]["slope"][0])
mac["ncPLneg"] = neg(nc["powerlaw_generator_negative_control"]["slope"][0])
for k, nm in (("0.0", "Zero"), ("0.5", "Half"), ("2.0", "Two")):
    mac[f"ncPLnoise{nm}"] = neg(nc["powerlaw_negative_control_vs_noise"][k][0])
for k, nm in (("0.0", "A"), ("0.25", "B"), ("0.5", "C"), ("1.0", "D")):
    mac[f"ncMJsev{nm}"] = f"{nc['severity'][k]['mj_dist'][0]:.2f}"
(GEN / "results_macros.tex").write_text("\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in mac.items()) + "\n")
m_ = lambda x: f"${x:.2f}$" if x < 0 else f"{x:.2f}"
iqr = lambda t: f"{m_(t[0])} ({m_(t[1])}, {m_(t[2])})"
rows = [
 ("$d_{MJ}$, Beta(3,3) strokes (positive control)", "$\\approx 0$", f"{nc['minjerk_control']['mj_dist'][0]:.3f} ({nc['minjerk_control']['mj_dist'][1]:.3f}, {nc['minjerk_control']['mj_dist'][2]:.3f})", "pass"),
 ("fitted $(\\alpha,\\beta)$ for those strokes", "$(3,3)$", f"({nc['minjerk_control']['alpha'][0]:.2f}, {nc['minjerk_control']['beta'][0]:.2f})", "pass"),
 ("$d_{MJ}$, Beta(2,6) strokes", "$0.80$", iqr(nc["non_minjerk_control"]["mj_dist"]), "pass"),
 ("power-law slope, harmonic ellipse (positive control)", "$-0.33$", iqr(nc["powerlaw_harmonic"]["slope"]), "approx."),
 ("power-law slope, generator, 0\\,mm noise (negative control)", "noise-independent", iqr(nc["powerlaw_negative_control_vs_noise"]["0.0"]), ""),
 ("\\hspace{1.2em}same, 0.5\\,mm noise", "noise-independent", iqr(nc["powerlaw_negative_control_vs_noise"]["0.5"]), "\\textbf{fail}"),
 ("\\hspace{1.2em}same, 2\\,mm noise", "noise-independent", iqr(nc["powerlaw_negative_control_vs_noise"]["2.0"]), "\\textbf{fail}"),
]
(GEN / "neuro_table.tex").write_text("\\begin{tabular}{@{}llll@{}}\n\\toprule\nCheck & Expected & Observed: median (IQR) & Verdict \\\\\n\\midrule\n" +
    "\n".join(" & ".join(r) + " \\\\" for r in rows) + "\n\\bottomrule\n\\end{tabular}\n")

# ── plane comparison (macros + table) ──
pc = json.load(open(ROOT / "experiments/results/plane_compare.json"))
by = {(r["method"], r["noise_mm"]): r for r in pc}
nz = [0.0, 0.5, 1.0, 2.0]
rat = [by[("three_point", n)]["normal_err_deg_med"] / by[("svd", n)]["normal_err_deg_med"] for n in nz[1:]]
mac["pcRatio"] = f"{np.mean(rat):.1f}"
mac["pcNormalSvdTwo"], mac["pcNormalTpTwo"] = (f"{by[('svd', 2.0)]['normal_err_deg_med']:.2f}", f"{by[('three_point', 2.0)]['normal_err_deg_med']:.2f}")
mac["pcRmseSvdTwo"], mac["pcRmseTpTwo"] = (f"{by[('svd', 2.0)]['st_rmse_med']:.2f}", f"{by[('three_point', 2.0)]['st_rmse_med']:.2f}")
mac["pcMaxRmseGap"] = f"{max(by[('three_point', n)]['st_rmse_med'] - by[('svd', n)]['st_rmse_med'] for n in nz):.2f}"
(GEN / "results_macros.tex").write_text("\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in mac.items()) + "\n")
rows = [f"{n:.1f} & {by[('svd', n)]['normal_err_deg_med']:.2f} & {by[('three_point', n)]['normal_err_deg_med']:.2f} & "
        f"{by[('svd', n)]['st_rmse_med']:.2f} & {by[('three_point', n)]['st_rmse_med']:.2f} \\\\" for n in nz]
(GEN / "plane_table.tex").write_text("\\begin{tabular}{@{}ccccc@{}}\n\\toprule\nNoise & \\multicolumn{2}{c}{Plane-normal error (deg)} & \\multicolumn{2}{c}{Reconstruction RMSE (mm)} \\\\\n"
    "(mm) & SVD & three-point & SVD & three-point \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

# ── tables ────────────────────────────────────────────────────────────────────
rows = [f"{r['noise_mm']:.1f} & {r['boundary_f1_tol3']:.2f} & {r['boundary_f1_tol6']:.2f} & "
        f"{100*r['count_exact']:.0f}\\% & {100*r['alpha_relerr_med']:.1f} & {100*r['beta_relerr_med']:.1f} & "
        f"{100*r['a_relerr_med']:.1f} & {100*r['b_relerr_med']:.1f} & {r['normal_err_deg_med']:.2f} & "
        f"{r['st_rmse_med']:.2f} & {r['beta_r2_med']:.3f} \\\\" for r in val]
(GEN / "validation_table.tex").write_text(
    "\\begin{tabular}{@{}cccccccccccc@{}}\n\\toprule\n"
    "Noise & \\multicolumn{2}{c}{Boundary $F_1$} & Count & \\multicolumn{2}{c}{Beta err.\\ (\\%)} & "
    "\\multicolumn{2}{c}{Axis err.\\ (\\%)} & Plane & RMSE & Beta \\\\\n"
    "(mm) & $\\pm$3 & $\\pm$6 & exact & $\\alpha$ & $\\beta$ & $a$ & $b$ & (deg) & (mm) & $R^2$ \\\\\n\\midrule\n"
    .replace("{@{}cccccccccccc@{}}", "{@{}ccccccccccc@{}}")
    + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

cols = [("BE (all)", "BE all"), ("SLN (all)", "SLN all"), ("BE timing (Beta)", "BE timing"),
        ("SLN timing (lognormal)", "SLN timing"), ("BE geometry (ellipse)", "Geometry"),
        ("Global kinematics", "Global")]
def auc_table(src, fname):
    head = " & ".join(["Severity"] + [c[1] for c in cols])
    body = []
    for sv, d in src["auc"].items():
        best = max(d[c[0]]["auc"] for c in cols)
        cells = [f"\\textbf{{{d[c[0]]['auc']:.2f}}}" if best - d[c[0]]["auc"] <= 0.01 else f"{d[c[0]]['auc']:.2f}"
                 for c in cols]
        body.append(f"{float(sv):.2f} & " + " & ".join(cells) + " \\\\")
    (GEN / fname).write_text("\\begin{tabular}{@{}l" + "c" * len(cols) + "@{}}\n\\toprule\n" + head +
                             " \\\\\n\\midrule\n" + "\n".join(body) + "\n\\bottomrule\n\\end{tabular}\n")
auc_table(pd_, "auc_table.tex"); auc_table(pl_, "auc_table_ln.tex")

lab = {"ln_log_amp_mean": "lognormal $\\log A$ (mean)", "ln_sigma_mean": "lognormal $\\sigma$ (mean)", "ln_mu_mean": "lognormal $\\mu$ (mean)", "ln_t0_mean": "lognormal $t_0$ (mean)", "mean_speed": "global mean speed", "log_amp_mean": "Beta amplitude $\\log A$ (mean)",
       "planarity_mean": "out-of-plane RMS (mean)", "a_mean": "semi-major axis $a$ (mean)",
       "path_len_mean": "arc length (mean)", "planarity_std": "out-of-plane RMS (std)",
       "peak_speed": "global peak speed", "b_mean": "semi-minor axis $b$ (mean)",
       "total_duration": "total duration", "duration": "global duration", "n_strokes": "stroke count",
       "t_peak_mean": "peak-time $t^*$ (mean)", "sym_mean": "$\\alpha/\\beta$ (mean)",
       "beta_mean": "$\\beta$ (mean)", "alpha_mean": "$\\alpha$ (mean)", "sparc": "SPARC",
       "tremor_frac": "4--6\\,Hz power fraction", "log_norm_jerk": "log normalised jerk"}
top = sorted([(k, v) for k, v in pd_["spearman"].items() if np.isfinite(v)], key=lambda kv: -abs(kv[1]))[:8]
extra = [(k, pd_["spearman"][k]) for k in ("n_strokes", "t_peak_mean", "sym_mean", "tremor_frac", "sparc")
         if k not in dict(top)]
(GEN / "spearman_table.tex").write_text(
    "\\begin{tabular}{@{}lr@{}}\n\\toprule\nFeature & Spearman $\\rho$ with severity \\\\\n\\midrule\n" +
    "\n".join(f"{lab.get(k, esc(k))} & {v:+.2f} \\\\" for k, v in top) + "\n\\midrule\n" +
    "\n".join(f"{lab.get(k, esc(k))} & {v:+.2f} \\\\" for k, v in extra) + "\n\\bottomrule\n\\end{tabular}\n")

# ── figures ───────────────────────────────────────────────────────────────────
s = generate_trajectory(4, 100.0, 0.5, 0.0, seed=7)
pipe = BetaEllipticPipeline(100.0)
res = pipe.run(s["trajectory"])
xf = butterworth_filter(s["trajectory"], 10.0, 100.0)
sp = compute_speed(compute_velocity(xf, 100.0))
cols = plt.cm.tab10.colors
fig = plt.figure(figsize=(10.5, 3.8))
ax = fig.add_subplot(121, projection="3d")
for i, r in enumerate(res):
    ax.plot(*r.points.T, color=cols[i], lw=1.2, alpha=0.8)
    if r.recon is not None:
        ax.plot(*r.recon.T, "--", color="k", lw=1.0)
ax.set_xlabel("x (mm)"); ax.set_ylabel("y (mm)"); ax.set_zlabel("z (mm)")
ax.set_title("(a) Strokes (colour) and reconstruction (dashed)", fontsize=9)
ax2 = fig.add_subplot(122)
t = np.arange(len(sp)) / 100.0
ax2.plot(t, sp, color="0.6", lw=1.0, label="measured speed")
for i, r in enumerate(res):
    tt = np.linspace(0, 1, r.end - r.start + 1)
    ax2.plot(t[r.start:r.end + 1], beta_velocity_model(tt, r.beta.alpha, r.beta.beta_param, r.beta.amplitude),
             color=cols[i], lw=1.8)
    ax2.axvline(t[r.start], color="0.8", lw=0.6)
ax2.set_xlabel("time (s)"); ax2.set_ylabel("speed (mm/s)")
ax2.set_title("(b) Per-stroke Beta fits", fontsize=9); ax2.legend(fontsize=8, frameon=False)
fig.tight_layout(); fig.savefig(FIG / "fig_decomposition.pdf"); plt.close(fig)

fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.4), sharey=True)
for ax, src, ttl in ((axs[0], pd_, "(a) Beta-profile generator"), (axs[1], pl_, "(b) Lognormal-profile generator")):
    sev = [float(k) for k in src["auc"]]
    for nm, st in [("BE (all)", "-o"), ("SLN (all)", "-s"), ("BE geometry (ellipse)", "-^"),
                   ("Global kinematics", "--d"), ("Stroke count/duration", ":x")]:
        ax.plot(range(len(sev)), [src["auc"][k][nm]["auc"] for k in src["auc"]], st, ms=4, lw=1.3, label=nm)
    ax.set_xticks(range(len(sev))); ax.set_xticklabels([f"{x:g}" for x in sev])
    ax.axhline(0.5, color="0.7", lw=0.8); ax.set_xlabel("simulated severity"); ax.set_title(ttl, fontsize=9)
axs[0].set_ylabel("ROC-AUC (healthy vs simulated)"); axs[0].set_ylim(0.4, 1.02)
axs[1].legend(fontsize=7, frameon=False, loc="lower right")
fig.tight_layout(); fig.savefig(FIG / "fig_auc.pdf"); plt.close(fig)
print("assets written:", sorted(p.name for p in GEN.iterdir()), sorted(p.name for p in FIG.iterdir()))


# ── DexYCB per-stroke diagnostics (real data; written by dexycb_diagnostics.py) ──
dj = ROOT / "experiments/results/dexycb_diagnostics.json"
if dj.exists():
    d = json.load(open(dj))
    f0 = lambda x: f"{x:.0f}"
    f2 = lambda x: f"{x:.2f}"
    m = {"dgNstrokes": str(d["n_strokes"]), "dgFirst": f0(100 * d["share_by_position"]["first"]),
         "dgLast": f0(100 * d["share_by_position"]["last"]), "dgMid": f0(100 * d["share_by_position"]["middle"]),
         "dgBound": f0(100 * d["share_bound_hit"]), "dgTrunc": f0(100 * d["share_truncated"]),
         "dgRsqLow": f0(100 * d["share_r2_below_0p8"]), "dgAlphaLow": f2(d["alpha"][0]),
         "dgTpeakAll": f2(d["t_peak"][1]), "dgMJfirst": f2(d["d_mj_by_position"]["first"][1]),
         "dgMJlast": f2(d["d_mj_by_position"]["last"][1]), "dgNclean": str(d["n_clean"]),
         "dgCleanShare": f0(100 * d["n_clean"] / d["n_strokes"]), "dgMJclean": f2(d["d_mj_clean"][1]),
         "dgTpeakClean": f2(d["t_peak_clean"][1])}
    (GEN / "dexycb_diag_macros.tex").write_text("\n".join(f"\\renewcommand{{\\{k}}}{{{v}}}" for k, v in m.items()) + "\n")
    print("diagnostics macros written:", len(m))
