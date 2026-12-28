"""Generate the LaTeX tables of the audit paper from the result files (run after the audit scripts).

    python experiments/scripts/make_audit_assets.py

Inputs (experiments/results): uci_shortcut_audit.json, uci_baselines.json, uci_counterfactual.json,
uci_handcrafted_features.csv, uci_harmonise.json, shortcut_calibration.json.
Outputs (paper/generated): audit_si_table.tex, audit_cf_table.tex, audit_harm_table.tex, audit_calib_table.tex.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
RES, GEN = ROOT / "experiments/results", ROOT / "paper/generated"
NAMES = {"Global kinematics": "Global kinematics (8)", "Global dimensionless": "Global dimensionless (3)",
         "BE (all)": "Beta-elliptic, all (30)", "BE timing": "Beta-elliptic timing", "BE geometry": "Beta-elliptic geometry",
         "SLN (all)": "Lognormal + geometry", "BE shape (speed-invariant)": "Beta shape (10)",
         "SLN shape (speed-invariant)": "Lognormal shape", "Pressure/grip": "Pressure and grip (5)"}
HC, CNN = "Handcrafted kinematic", "1D-CNN (vx, vy, speed)"
TESTS = ("static", "dynamic")
f2 = lambda v: "--" if v is None or v != v else f"{v:.2f}"
ci = lambda c: f"({c[0]:.2f}--{c[1]:.2f})"


def write(name, header, rows, spec):
    body = "\n".join(r if r.startswith("\\") else r + " \\\\" for r in rows)
    (GEN / name).write_text(f"\\begin{{tabular}}{{{spec}}}\n\\toprule\n{header}\n\\midrule\n{body}\n\\bottomrule\n\\end{{tabular}}\n")
    print("wrote", GEN / name)


audit = json.loads((RES / "uci_shortcut_audit.json").read_text())["audit"]
base = json.loads((RES / "uci_baselines.json").read_text())
cf = json.loads((RES / "uci_counterfactual.json").read_text())
harm = json.loads((RES / "uci_harmonise.json").read_text())["results"]
cal = json.loads((RES / "shortcut_calibration.json").read_text())

# ---- Table: task AUC, batch AUC, Holm p, shortcut index
rows = []
for key, disp in NAMES.items():
    cells = []
    for t in TESTS:
        r = audit[f"{t}|{key}"]
        si = f"{r['SI']:.2f} {ci(r['SI_ci'])}" if r["SI_reportable"] else "n.r."
        cells += [f2(r["A_task"]), f2(r["A_batch"]), f"{r['p_batch_holm']:.3f}", si]
    rows.append(" & ".join([disp] + cells))
rows.append("\\midrule")
for key, disp in ((HC, "Handcrafted kinematic (21)"), (CNN, "1D-CNN")):
    cells = []
    for t in TESTS:
        r = base[f"{t}|{key}"]
        cells += [f2(r["A_task"]), f2(r["A_batch"]), (f"{r['p_batch']:.3f}$^\\ast$" if "p_batch" in r else "--"), f"{r['SI']:.2f} {ci(r['SI_ci'])}"]
    rows.append(" & ".join([disp] + cells))
write("audit_si_table.tex",
      " & \\multicolumn{4}{c}{Static spiral} & \\multicolumn{4}{c}{Dynamic spiral} \\\\\n"
      "Feature set & $A_\\text{task}$ & $A_\\text{batch}$ & $p_\\text{Holm}$ & SI (95\\% CI) & $A_\\text{task}$ & $A_\\text{batch}$ & $p_\\text{Holm}$ & SI (95\\% CI) \\\\",
      rows, "@{}lcccccccc@{}")

# ---- Table: counterfactual re-acquisition of the controls
hc = pd.read_csv(RES / "uci_handcrafted_features.csv"); hc = hc[hc.group == "control"]
hc_cols = [c for c in hc.columns if c.startswith("hc_")]


def hc_shift(test):
    d = hc[hc.test == test]; o = d[d.cond == "orig"].set_index("subject"); s = d[d.cond == "speed"].set_index("subject").loc[o.index]
    sh = [abs((s[c] - o[c]).mean() / o[c].std(ddof=1)) for c in hc_cols]; rho = [spearmanr(o[c], s[c]).statistic for c in hc_cols]
    return float(np.nanmedian(sh)), float(np.nanmedian(rho))


rows = []
for key, disp in NAMES.items():
    cells = []
    for t in TESTS:
        s = cf["set_summary"][f"{t}|speed|{key}"]; c = cf["classifier"][f"{t}|PD (all) vs control|{key}"]
        cells += [f2(s["median_abs_std_shift"]), f2(s["median_spearman"]), f2(c["auc_orig"]), f2(c["speed"]["auc"]), f2(c["dt9"]["auc"])]
    rows.append(" & ".join([disp] + cells))
rows.append("\\midrule")
cells = []
for ti, t in enumerate(TESTS):
    r = base[f"{t}|{HC}"]; sh, rho = hc_shift(ti)
    cells += [f2(sh), f2(rho), f2(r["A_task"]), f2(r["counterfactual"]["speed"]["auc"]), f2(r["counterfactual"]["dt9"]["auc"])]
rows.append(" & ".join(["Handcrafted kinematic (21)"] + cells))
cells = []
for t in TESTS:
    r = base[f"{t}|{CNN}"]; cells += ["--", "--", f2(r["A_task"]), f2(r["counterfactual"]["speed"]["auc"]), f2(r["counterfactual"]["dt9"]["auc"])]
rows.append(" & ".join(["1D-CNN"] + cells))
write("audit_cf_table.tex",
      " & \\multicolumn{5}{c}{Static spiral} & \\multicolumn{5}{c}{Dynamic spiral} \\\\\n"
      " & \\multicolumn{2}{c}{Features, faster} & \\multicolumn{3}{c}{$A_\\text{task}$} & \\multicolumn{2}{c}{Features, faster} & \\multicolumn{3}{c}{$A_\\text{task}$} \\\\\n"
      "Feature set & Shift & $\\rho$ & Orig. & Faster & 9\\,ms & Shift & $\\rho$ & Orig. & Faster & 9\\,ms \\\\",
      rows, "@{}lcccccccccc@{}")

# ---- Table: harmonisation
rows = []
for key, disp in NAMES.items():
    cells = []
    for t in TESTS:
        r = harm[f"{t}|{key}"]
        cells += [f2(r["batch_raw"]["auc"]), f2(r["batch_harm"]["auc"]), f2(r["task_raw"]["auc"]),
                  f2(r["task_harm_controls_as_pd_hw"]["auc"]), f2(r["task_harm_controls_as_pd_new"]["auc"])]
    rows.append(" & ".join([disp] + cells))
write("audit_harm_table.tex",
      " & \\multicolumn{5}{c}{Static spiral} & \\multicolumn{5}{c}{Dynamic spiral} \\\\\n"
      " & \\multicolumn{2}{c}{$A_\\text{batch}$} & \\multicolumn{3}{c}{$A_\\text{task}$} & \\multicolumn{2}{c}{$A_\\text{batch}$} & \\multicolumn{3}{c}{$A_\\text{task}$} \\\\\n"
      "Feature set & Raw & Harm. & Raw & Ctrl$\\in$A & Ctrl$\\in$B & Raw & Harm. & Raw & Ctrl$\\in$A & Ctrl$\\in$B \\\\",
      rows, "@{}lcccccccccc@{}")

# ---- Table: calibration
rows = []
for sc in dict.fromkeys(k.split("|")[0] for k in cal["results"]):
    d, i = cal["results"][f"{sc}|speed-dependent"], cal["results"][f"{sc}|speed-invariant"]
    si = f"{d['SI_median']:.2f} ({d['SI_iqr'][0]:.2f}--{d['SI_iqr'][1]:.2f})" if d["reject_task"] > 0.5 else "n.r."
    rows.append(" & ".join([sc.replace("-0.", "$-$0."), f"{d['reject_batch']:.3f}", f"{i['reject_batch']:.3f}", f"{d['reject_task']:.3f}", f2(d["mean_A_task"]), f2(d["mean_A_batch"]), si]))
write("audit_calib_table.tex",
      " & \\multicolumn{2}{c}{Batch test rejects} & \\multicolumn{4}{c}{Speed-dependent set} \\\\\n"
      "Scenario (offsets in SD, batch A / B) & Speed-dep. & Speed-inv. & Task test rejects & $A_\\text{task}$ & $A_\\text{batch}$ & SI, median (IQR) \\\\",
      rows, "@{}lcccccc@{}")

# ---- Figure: task AUC vs batch AUC per feature set (one panel per test)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FAM = {"Global kinematics": "g", "Global dimensionless": "g", "BE (all)": "s", "BE timing": "s", "BE geometry": "s", "SLN (all)": "s",
       "BE shape (speed-invariant)": "i", "SLN shape (speed-invariant)": "i", "Pressure/grip": "p", HC: "b", CNN: "b"}
COL = {"s": "#2a78d6", "g": "#eb6834", "i": "#1baf7a", "b": "#eda100", "p": "#e87ba4"}
FAMNAME = {"s": "Stroke models (all, timing, geometry)", "g": "Global kinematics", "i": "Stroke shape only",
           "b": "Handcrafted / 1D-CNN", "p": "Pressure and grip"}
SHORT = {"Global kinematics": "Global", "Global dimensionless": "Global dimless.", "BE (all)": "BE all", "BE timing": "BE timing",
         "BE geometry": "BE geometry", "SLN (all)": "Lognormal", "BE shape (speed-invariant)": "BE shape",
         "SLN shape (speed-invariant)": "LN shape", "Pressure/grip": "Pressure", HC: "Handcrafted", CNN: "CNN"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2})
fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.5), sharex=True, sharey=True)
for ax, t in zip(axs, TESTS):
    ax.add_patch(plt.Rectangle((0.5, 0.5), 0.5, 0.5, color="#f3f2ee", zorder=0, lw=0))
    ax.plot([0.3, 1], [0.3, 1], color=INK2, lw=0.8, ls="--", zorder=1)
    ax.axhline(0.5, color=GRID, lw=0.8, zorder=1); ax.axvline(0.5, color=GRID, lw=0.8, zorder=1)
    pts = []
    for key in FAM:
        r = audit.get(f"{t}|{key}") or base.get(f"{t}|{key}")
        if r is None: continue
        p = r.get("p_batch_holm", r.get("p_batch", float("nan")))
        sig = p == p and p < 0.05
        c = COL[FAM[key]]
        ax.scatter(r["A_task"], r["A_batch"], s=42, marker="o", facecolor=c if sig else "white", edgecolor=c, lw=1.6, zorder=3)
        pts.append((r["A_task"], r["A_batch"], SHORT[key]))
    # greedy label placement: try 8 positions around each point, keep the first that hits no placed label or point
    W, Hh = 0.0098, 0.026                                   # approx. text box per character / height, in data units
    placed = [(x - 0.013, y - 0.013, x + 0.013, y + 0.013) for x, y, _ in pts]
    cand = [(0.012, 0.004, "left", "bottom"), (0.012, -0.004, "left", "top"), (-0.012, 0.004, "right", "bottom"),
            (-0.012, -0.004, "right", "top"), (0, 0.016, "center", "bottom"), (0, -0.016, "center", "top"),
            (0.016, 0.0, "left", "center"), (-0.016, 0.0, "right", "center")]
    cand += [(sx * d, sy * d, "left" if sx > 0 else "right", "bottom" if sy > 0 else "top") for d in (0.045, 0.07, 0.095)
             for sx, sy in ((1, 1), (-1, 1), (1, -1), (-1, -1))]
    for x, y, lab in sorted(pts, key=lambda q: -q[1]):
        w = W * len(lab)
        for dx, dy, ha, va in cand:
            x0 = x + dx - (w if ha == "right" else w / 2 if ha == "center" else 0)
            y0 = y + dy - (Hh if va == "top" else Hh / 2 if va == "center" else 0)
            box = (x0, y0, x0 + w, y0 + Hh)
            if box[2] <= 1.0 and all(box[2] < b[0] or box[0] > b[2] or box[3] < b[1] or box[1] > b[3] for b in placed):
                placed.append(box); ax.text(x + dx, y + dy, lab, ha=ha, va=va, fontsize=6.5, color=INK2, zorder=4)
                if abs(dx) > 0.03: ax.plot([x, x + dx], [y, y + dy], color=INK2, lw=0.5, zorder=2)
                break
    ax.set_title(f"{t.capitalize()} spiral", fontsize=9, color=INK)
    ax.set_xlim(0.4, 1.0); ax.set_ylim(0.4, 1.0); ax.set_aspect("equal")
    ax.set_xlabel(r"$A_\mathrm{task}$ (patients vs controls)")
    for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
axs[0].set_ylabel(r"$A_\mathrm{batch}$ (batch B vs batch A, all PD)")
h = [plt.Line2D([], [], marker="o", ls="", color=COL[k], mfc=COL[k], ms=6, label=v) for k, v in FAMNAME.items()]
h += [plt.Line2D([], [], marker="o", ls="", color=INK2, mfc="white", ms=6, label="batch test n.s. (Holm)")]
fig.legend(handles=h, loc="lower center", ncol=3, fontsize=7, frameon=False)
fig.tight_layout(rect=[0, 0.13, 1, 1])
(ROOT / "paper/figures").mkdir(exist_ok=True)
fig.savefig(ROOT / "paper/figures/fig_audit.pdf"); fig.savefig(ROOT / "paper/figures/fig_audit.png", dpi=200); plt.close(fig)
print("wrote", ROOT / "paper/figures/fig_audit.pdf")

# ---- Table: dose-response of the counterfactual (speed factors, 9 ms jitter seeds)
SPEEDS = [("speed1.25", "1.25"), ("speed1.5", "1.5"), ("speed2", "2"), ("speed", "2.2"), ("speed3", "3")]
DT9 = [c for c in ["dt9"] + [f"dt9_s{k}" for k in range(1, 10)] if f"static|PD (all) vs control|BE (all)" in cf["classifier"] and c in cf["classifier"]["static|PD (all) vs control|BE (all)"]]
DOSE_SETS = ["Global kinematics", "Global dimensionless", "BE (all)", "BE shape (speed-invariant)", "SLN shape (speed-invariant)", "Pressure/grip"]
mac = {}
if all(c in cf["classifier"]["static|PD (all) vs control|BE (all)"] for c, _ in SPEEDS):
    rows = []
    for t in TESTS:
        for key in DOSE_SETS:
            c = cf["classifier"][f"{t}|PD (all) vs control|{key}"]
            d9 = [c[k]["auc"] for k in DT9]
            rows.append(" & ".join([t.capitalize() if key == DOSE_SETS[0] else "", NAMES[key], f2(c["auc_orig"])] + [f2(c[k]["auc"]) for k, _ in SPEEDS]
                                   + [f"{np.mean(d9):.2f} ({min(d9):.2f}--{max(d9):.2f})"]))
        if t == "static": rows.append(r"\midrule")
    write("audit_dose_table.tex",
          r" & & & \multicolumn{5}{c}{Controls replayed faster, factor} & 9\,ms, " + f"{len(DT9)}" + " seeds \\\\\n"
          "Test & Feature set & Orig. & " + " & ".join(rf"$\times${l}" for _, l in SPEEDS) + r" & mean (range) \\", rows, "@{}llccccccc@{}")
    for t, tn in (("static", "St"), ("dynamic", "Dy")):
        for key, kn in (("Global kinematics", "Glob"), ("Global dimensionless", "Dim"), ("BE (all)", "BE"), ("BE shape (speed-invariant)", "Shape"),
                        ("SLN shape (speed-invariant)", "LNshape"), ("Pressure/grip", "Press"), ("Acquisition only", "Acq")):
            c = cf["classifier"][f"{t}|PD (all) vs control|{key}"]
            mac[f"cfOrig{kn}{tn}"] = f2(c["auc_orig"]); mac[f"cfSpeed{kn}{tn}"] = f2(c["speed"]["auc"])
            for k, l in SPEEDS: mac[f"cfX{ {'1.25': 'OneQ', '1.5': 'OneH', '2': 'Two', '2.2': 'TwoTwo', '3': 'Three'}[l] }{kn}{tn}"] = f2(c[k]["auc"])
            d9 = [c[k]["auc"] for k in DT9]; mac[f"cfNine{kn}{tn}"] = f2(np.mean(d9))
            mac[f"cfNineMaxDev{kn}{tn}"] = f2(max(abs(v - c["auc_orig"]) for v in d9))
            cb = cf["classifier"][f"{t}|pd_new vs control|{key}"]; mac[f"cfFlipB{kn}{tn}"] = f"{100 * cb['speed']['flip_to_pd']:.0f}"
            s = cf["set_summary"][f"{t}|speed|{key}"]; mac[f"cfShift{kn}{tn}"] = f2(s["median_abs_std_shift"]); mac[f"cfRho{kn}{tn}"] = f2(s["median_spearman"])
            mac[f"cfShiftMax{kn}{tn}"] = f"{s['max_abs_std_shift']:.1f}"
    mac["cfNseeds"] = str(len(DT9))
    mx = max(abs(cf["classifier"][f"{t}|PD (all) vs control|{k}"][d]["auc"] - cf["classifier"][f"{t}|PD (all) vs control|{k}"]["auc_orig"])
             for t in TESTS for k in NAMES for d in DT9)
    mac["cfNineMaxDevAll"] = f2(mx)
    mac["cfNineMaxShift"] = f2(max(cf["set_summary"][f"{t}|{d}|{k}"]["median_abs_std_shift"] for t in TESTS for k in NAMES for d in DT9))

# ---- Table: audit across preprocessing settings
SNF = json.loads((RES / "uci_sensitivity.json").read_text())
if "_audit" in SNF:
    A_, C_ = SNF["_audit"], SNF["_counterfactual"]
    cfgs = [(r"Default (12\,Hz, 10\%)", None), (r"Cutoff 8\,Hz", "cutoff 8 Hz"), (r"Cutoff 20\,Hz", "cutoff 20 Hz"), (r"Prominence 20\%", "prominence 20%")]
    cfgs = [c for c in cfgs if c[1] is None or f"{c[1]}|static|Global kinematics" in A_]
    def get(cfg, t, key):
        if cfg is None:
            r = audit[f"{t}|{key}"]; c = cf["classifier"][f"{t}|PD (all) vs control|{key}"]
            return r, dict(auc_orig=c["auc_orig"], auc_speed=c["speed"]["auc"], auc_dt9=c["dt9"]["auc"])
        return A_[f"{cfg}|{t}|{key}"], C_[f"{cfg}|{t}|{key}"]
    rows = []; allflag = {}
    for t in TESTS:
        for lab, cfg in cfgs:
            fl = [k for k in NAMES if get(cfg, t, k)[0]["p_batch_holm"] < 0.05]
            sis = [get(cfg, t, k)[0]["SI"] for k in fl if get(cfg, t, k)[0]["SI_reportable"]]
            rs, cs = get(cfg, t, "BE shape (speed-invariant)"); rg, cg = get(cfg, t, "Global kinematics")
            allflag[(t, cfg)] = fl
            rows.append(" & ".join([t.capitalize() if cfg is None else "", lab, f"{len(fl)}/9", f"{min(sis):.2f}--{max(sis):.2f}" if sis else "--",
                                    f"{rg['A_batch']:.2f}", f"{rs['A_batch']:.2f} ({rs['p_batch_holm']:.2f})",
                                    rf"{cg['auc_orig']:.2f}$\to${cg['auc_speed']:.2f}", rf"{cs['auc_orig']:.2f}$\to${cs['auc_speed']:.2f}"]))
        if t == "static": rows.append(r"\midrule")
    write("audit_sens_table.tex",
          r" & & \multicolumn{2}{c}{Batch test, 9 sets} & \multicolumn{2}{c}{$A_\text{batch}$} & \multicolumn{2}{c}{$A_\text{task}$, controls $\times$2.2 faster} \\" + "\n"
          r"Test & Setting & Flagged & SI range & Global & Beta shape ($p_\text{Holm}$) & Global & Beta shape \\", rows, "@{}llcccccc@{}")
    nflag = [len(v) for v in allflag.values()]; mac["sensFlagLo"], mac["sensFlagHi"] = str(min(nflag)), str(max(nflag))
    mac["sensShapeFlagged"] = str(sum("BE shape (speed-invariant)" in v for v in allflag.values()))
    gsp = [get(cfg, t, "Global kinematics")[1]["auc_speed"] for t in TESTS for _, cfg in cfgs]
    ssp = [get(cfg, t, "BE shape (speed-invariant)")[1]["auc_speed"] for t in TESTS for _, cfg in cfgs]
    mac["sensGlobSpeedLo"], mac["sensGlobSpeedHi"] = f2(min(gsp)), f2(max(gsp)); mac["sensShapeSpeedLo"], mac["sensShapeSpeedHi"] = f2(min(ssp)), f2(max(ssp))

# ---- macros: baselines (handcrafted, CNN) and audit summary
for t, tn in (("static", "St"), ("dynamic", "Dy")):
    for key, kn in ((HC, "HC"), (CNN, "CNN")):
        r = base.get(f"{t}|{key}")
        if not r: continue
        mac[f"b{kn}Task{tn}"] = f2(r["A_task"]); mac[f"b{kn}Batch{tn}"] = f2(r["A_batch"]); mac[f"b{kn}SI{tn}"] = f2(r["SI"])
        mac[f"b{kn}Speed{tn}"] = f2(r["counterfactual"]["speed"]["auc"]); mac[f"b{kn}Nine{tn}"] = f2(r["counterfactual"]["dt9"]["auc"])
        if "p_batch" in r: mac[f"b{kn}P{tn}"] = f"{r['p_batch']:.3f}"
        if "seed_mean_sd" in r:
            for q in ("A_task", "A_batch", "auc_speed"):
                m_, s_ = r["seed_mean_sd"][q]; mac[f"b{kn}{q.replace('_', '')}SD{tn}"] = f"{s_:.2f}"
            mac["bCNNseeds"] = str(r["n_seeds"]); mac["bCNNperm"] = str(r["n_perm_batch"])
            mac[f"bCNNBatchSeedLo{tn}"] = f2(min(p["A_batch"] for p in r["per_seed"])); mac[f"bCNNBatchSeedHi{tn}"] = f2(max(p["A_batch"] for p in r["per_seed"]))
            mac[f"bCNNTaskSeedLo{tn}"] = f2(min(p["A_task"] for p in r["per_seed"])); mac[f"bCNNTaskSeedHi{tn}"] = f2(max(p["A_task"] for p in r["per_seed"]))
            if r["perm_null_batch"]: mac[f"bCNNNullMax{tn}"] = f2(max(r["perm_null_batch"]))
import re as _re
assert all(_re.fullmatch(r"[A-Za-z]+", k) for k in mac), [k for k in mac if not _re.fullmatch(r"[A-Za-z]+", k)]
(GEN / "audit_macros.tex").write_text("\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in mac.items()) + "\n")
print("wrote", GEN / "audit_macros.tex", len(mac), "macros")
