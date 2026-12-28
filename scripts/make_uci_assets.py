"""Tables, macros and a figure for the UCI spiral paper, generated from experiments/results/uci_*.{csv,json}."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
GEN = ROOT / "paper/generated"; FIG = ROOT / "paper/figures"
GEN.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
R = json.load(open(ROOT / "experiments/results/uci_results.json"))
C, P, U = R["classification"], R["paired_auc_diff"], R["univariate_auc"]
df = pd.read_csv(ROOT / "experiments/results/uci_features.csv")
f2 = lambda x: f"{x:.2f}"
def cell(r): return f"{r['auc']:.2f} ({r['ci'][0]:.2f}--{r['ci'][1]:.2f})"
mac = {}

# ---- audit table (by batch and test) ----
rows = []
names = {"control": "Controls", "pd_hw": "Patients, batch A", "pd_new": "Patients, batch B"}
for t, tn in ((0, "Static"), (1, "Dynamic")):
    for g in ("control", "pd_hw", "pd_new"):
        d = df[(df.test == t) & (df.group == g)]
        rows.append(f"{tn} & {names[g]} & {len(d)} & {d.dt_native_ms.median():.0f} & {d.duration_s.median():.0f} & {d.bl_path_len.median():.0f} & "
                    f"{d.bl_mean_speed.median():.0f} & {d.dup_frac.median():.2f} \\\\")
(GEN / "uci_audit_table.tex").write_text("\\begin{tabular}{@{}llrrrrrr@{}}\n\\toprule\nTest & Group & $n$ & Interval (ms) & Duration (s) & Path (units) & Speed (units/s) & Repeated pos. \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
d0 = df[df.test == 0]
mac["uciNctrl"] = str((d0.group == "control").sum()); mac["uciNpd"] = str(d0.group.isin(["pd_hw", "pd_new"]).sum())
mac["uciNctrlDyn"] = str(((df.test == 1) & (df.group == "control")).sum()); mac["uciNpdDyn"] = str(((df.test == 1) & df.group.isin(["pd_hw", "pd_new"])).sum())
mac["uciNbatchA"] = str((d0.group == "pd_hw").sum()); mac["uciNbatchB"] = str((d0.group == "pd_new").sum())
mac["uciCtrlAtSeven"] = str(int(((d0.group == "control") & (d0.dt_native_ms.round() == 7)).sum()))
for k, g in (("A", "pd_hw"), ("B", "pd_new"), ("C", "control")):
    for t, tn in ((0, "St"), (1, "Dy")):
        d = df[(df.test == t) & (df.group == g)]
        mac[f"uciSpeed{k}{tn}"] = f"{d.bl_mean_speed.median():.0f}"; mac[f"uciDur{k}{tn}"] = f"{d.duration_s.median():.0f}"
        mac[f"uciDup{k}{tn}"] = f"{d.dup_frac.median():.2f}"
mac["uciPath"] = f"{d0.bl_path_len.median():.0f}"

from sklearn.metrics import roc_auc_score
for t, tn in ((0, "St"), (1, "Dy")):
    d = df[df.test == t]; y = d.group.isin(["pd_hw", "pd_new"]).astype(int)
    dirfree = lambda v: max(v, 1 - v)
    mac[f"uciDtAuc{tn}"] = f"{dirfree(roc_auc_score(y, d.dt_native_ms)):.2f}"; mac[f"uciDupAuc{tn}"] = f"{dirfree(roc_auc_score(y, d.dup_frac)):.2f}"

# ---- main table: PD (all) vs control ----
sets_main = ["BE (all)", "SLN (all)", "Global kinematics", "BE shape (speed-invariant)", "SLN shape (speed-invariant)", "Global dimensionless", "Pressure/grip", "Acquisition only"]
lab = {"BE (all)": "Beta-elliptic, all (30)", "SLN (all)": "Lognormal + geometry", "Global kinematics": "Global kinematics (8)",
       "BE shape (speed-invariant)": "Beta shape only (10)$^\\dagger$", "SLN shape (speed-invariant)": "Lognormal shape only$^\\dagger$",
       "Global dimensionless": "Global dimensionless (3)$^\\dagger$", "Pressure/grip": "Pressure and grip (5)", "Acquisition only": "Acquisition metadata only (2)"}
rows = [f"{lab[s]} & {cell(C['static|PD (all) vs control|' + s])} & {cell(C['dynamic|PD (all) vs control|' + s])} \\\\" for s in sets_main]
(GEN / "uci_main_table.tex").write_text("\\begin{tabular}{@{}lcc@{}}\n\\toprule\nFeature set & Static spiral AUC (95\\% CI) & Dynamic spiral AUC (95\\% CI) \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
key = {"BE (all)": "BEall", "SLN (all)": "SLNall", "Global kinematics": "Glob", "BE shape (speed-invariant)": "BEshape", "SLN shape (speed-invariant)": "SLNshape",
       "Global dimensionless": "GlobDim", "Pressure/grip": "Press", "Acquisition only": "Acq", "BE timing": "BEtim", "BE geometry": "BEgeo"}
ck = {"PD (all) vs control": "All", "pd_new vs control": "NewCtrl", "pd_hw vs control": "HwCtrl", "CONTROL: pd_hw vs pd_new": "Batch"}
for t, tn in (("static", "St"), ("dynamic", "Dy")):
    for c, cn in ck.items():
        for s, sn in key.items():
            r = C.get(f"{t}|{c}|{s}")
            if r: mac[f"ucia{tn}{cn}{sn}"] = f"{r['auc']:.2f}"
for t, tn in (("static", "St"), ("dynamic", "Dy")):
    r = C[f"{t}|PD (all) vs control|BE (all)"]; mac[f"uciPermBE{tn}"] = f"{r['p_perm']:.3f}"
    for s, sn in (("BE (all)", "BEall"), ("Global kinematics", "Glob")):
        r = C[f"{t}|PD (all) vs control|{s}"]; mac[f"uciCI{tn}{sn}"] = f"{r['ci'][0]:.2f}--{r['ci'][1]:.2f}"

# ---- controls table ----
sets_c = ["BE (all)", "Global kinematics", "BE shape (speed-invariant)", "Global dimensionless", "Pressure/grip", "Acquisition only"]
head = ["BE all", "Global", "BE shape", "Global dimless.", "Pressure", "Acquisition"]
rows = []
for t, tn in (("static", "Static"), ("dynamic", "Dynamic")):
    for c, cl in (("PD (all) vs control", "All patients vs controls"), ("pd_new vs control", "Batch B vs controls"), ("pd_hw vs control", "Batch A vs controls"),
                  ("CONTROL: pd_hw vs pd_new", "\\textbf{Batch A vs batch B (both PD)}")):
        rows.append(f"{tn} & {cl} & " + " & ".join(f"{C[f'{t}|{c}|{s}']['auc']:.2f}" for s in sets_c) + " \\\\")
(GEN / "uci_controls_table.tex").write_text("\\begin{tabular}{@{}ll" + "c" * len(sets_c) + "@{}}\n\\toprule\nTest & Contrast & " + " & ".join(head) + " \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

# ---- paired differences (macros): PD vs control (prefix ucid) and patient-batch control (prefix ucidB) ----
for coh, pre in (("PD (all) vs control", "ucid"), ("CONTROL: pd_hw vs pd_new", "ucidB")):
    for t, tn in (("static", "St"), ("dynamic", "Dy")):
        for A, B, nm in (("BE (all)", "Global kinematics", "BEvsGlob"), ("BE shape (speed-invariant)", "Global dimensionless", "ShapeVsDim"),
                         ("BE (all)", "SLN (all)", "BEvsSLN"), ("BE shape (speed-invariant)", "SLN shape (speed-invariant)", "ShapeVsSLNshape")):
            r = P.get(f"{t}|{coh}|{A} - {B}")
            if r: mac[f"{pre}{tn}{nm}"] = f"{r['diff']:+.2f}"; mac[f"uciCI{pre[4:]}{tn}{nm}"] = f"{r['ci'][0]:+.2f} to {r['ci'][1]:+.2f}"

# ---- univariate table ----
feats = [("bl_mean_speed", "Mean speed"), ("bl_duration", "Duration"), ("n_strokes_all", "Stroke count"), ("alpha_mean", "Beta $\\alpha$ (mean)"),
         ("beta_mean", "Beta $\\beta$ (mean)"), ("t_peak_mean", "Peak time $t^*$ (mean)"), ("a_mean", "Semi-major axis $a$ (mean)"), ("line_frac", "Share of line strokes"),
         ("bl_tremor_frac", "4--6\\,Hz power fraction"), ("p_mean", "Mean pressure")]
rows = []
for k, nm in feats:
    s_, d_ = U[f"static|{k}"], U[f"dynamic|{k}"]
    rows.append(f"{nm} & {s_['pd_vs_control']:.2f} & {s_['pd_new_vs_pd_hw']:.2f} & {d_['pd_vs_control']:.2f} & {d_['pd_new_vs_pd_hw']:.2f} \\\\")
    kk = k.replace("_", "")
    mac[f"uciU{kk}StPD"], mac[f"uciU{kk}StB"] = f"{s_['pd_vs_control']:.2f}", f"{s_['pd_new_vs_pd_hw']:.2f}"
    mac[f"uciU{kk}DyPD"], mac[f"uciU{kk}DyB"] = f"{d_['pd_vs_control']:.2f}", f"{d_['pd_new_vs_pd_hw']:.2f}"
(GEN / "uci_uni_table.tex").write_text("\\begin{tabular}{@{}lcccc@{}}\n\\toprule\n & \\multicolumn{2}{c}{Static spiral} & \\multicolumn{2}{c}{Dynamic spiral} \\\\\nFeature & PD vs ctrl & B vs A & PD vs ctrl & B vs A \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

# ---- figure: AUC by contrast ----
fig, axs = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
cohs = [("PD (all) vs control", "all PD\nvs ctrl"), ("pd_new vs control", "batch B\nvs ctrl"), ("pd_hw vs control", "batch A\nvs ctrl"), ("CONTROL: pd_hw vs pd_new", "A vs B\n(both PD)")]
show = [("BE (all)", "o", "Beta-elliptic (all)"), ("Global kinematics", "s", "Global kinematics"), ("BE shape (speed-invariant)", "^", "Beta shape only"),
        ("Pressure/grip", "d", "Pressure/grip"), ("Acquisition only", "x", "Acquisition metadata only")]
for ax, (t, ttl) in zip(axs, (("static", "Static spiral"), ("dynamic", "Dynamic spiral"))):
    for j, (s, m, nm) in enumerate(show):
        xs = np.arange(len(cohs)) + (j - 2) * 0.12
        a = np.array([C[f"{t}|{c}|{s}"]["auc"] for c, _ in cohs]); lo = np.array([C[f"{t}|{c}|{s}"]["ci"][0] for c, _ in cohs]); hi = np.array([C[f"{t}|{c}|{s}"]["ci"][1] for c, _ in cohs])
        ax.errorbar(xs, a, yerr=[a - lo, hi - a], fmt=m, ms=5, lw=1, capsize=2, label=nm)
    ax.axhline(0.5, color="0.7", lw=0.8); ax.set_xticks(range(len(cohs))); ax.set_xticklabels([c[1] for c in cohs], fontsize=8)
    ax.set_title(ttl, fontsize=10); ax.set_ylim(0.2, 1.05)
axs[0].set_ylabel("leave-one-subject-out AUC")
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=5, fontsize=8, frameon=False)
fig.tight_layout(rect=[0, 0.09, 1, 1]); fig.savefig(FIG / "fig_uci.pdf"); plt.close(fig)
# ---- cross-batch transfer table + random-forest macros ----
X = json.load(open(ROOT / "experiments/results/uci_extra.json"))
tr_sets = [("BE (all)", "Beta-elliptic, all", "BEall"), ("BE shape (speed-invariant)", "Beta shape only$^\\dagger$", "BEshape"), ("SLN shape (speed-invariant)", "Lognormal shape only$^\\dagger$", "SLNshape"),
           ("Global kinematics", "Global kinematics", "Glob"), ("Global dimensionless", "Global dimensionless$^\\dagger$", "GlobDim"), ("Pressure/grip", "Pressure and grip", "Press"),
           ("Acquisition only", "Acquisition metadata only", "Acq")]
rows = []
for s_, nm, kk in tr_sets:
    cells = []
    for t, tn in (("static", "St"), ("dynamic", "Dy")):
        r = X["transfer"][f"{t}|{s_}"]
        for dr, dn in (("A_to_B", "AB"), ("B_to_A", "BA")):
            cells.append(f"{r[dr][0]:.2f} $\\pm$ {r[dr][1]:.2f}"); mac[f"uciTr{kk}{tn}{dn}"] = f"{r[dr][0]:.2f}"
    rows.append(f"{nm} & " + " & ".join(cells) + " \\\\")
(GEN / "uci_transfer_table.tex").write_text("\\begin{tabular}{@{}lcccc@{}}\n\\toprule\n & \\multicolumn{2}{c}{Static spiral} & \\multicolumn{2}{c}{Dynamic spiral} \\\\\nFeature set & A$\\to$B & B$\\to$A & A$\\to$B & B$\\to$A \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
for k, v in X["rf"].items():
    t, c, s_ = k.split("|"); mac[f"uciRF{'St' if t == 'static' else 'Dy'}{'All' if c.startswith('PD') else 'Batch'}{ {'BE (all)': 'BEall', 'Global kinematics': 'Glob', 'BE shape (speed-invariant)': 'BEshape'}[s_] }"] = f"{v:.2f}"
# ---- sensitivity table + range macros ----
SN = {k: v for k, v in json.load(open(ROOT / "experiments/results/uci_sensitivity.json")).items() if not k.startswith("_")}
dflt = {}
for t in ("static", "dynamic"):
    g = lambda k, t=t: C[f"{t}|{k}"]["auc"]
    dflt[t] = {"PD (all) vs control|BE (all)": g("PD (all) vs control|BE (all)"), "PD (all) vs control|Global kinematics": g("PD (all) vs control|Global kinematics"),
               "CONTROL: pd_hw vs pd_new|BE shape": g("CONTROL: pd_hw vs pd_new|BE (all)") * 0 + g("CONTROL: pd_hw vs pd_new|BE shape (speed-invariant)"),
               "CONTROL: pd_hw vs pd_new|Global dimensionless": g("CONTROL: pd_hw vs pd_new|Global dimensionless"),
               "transfer A->B|BE shape": X["transfer"][f"{t}|BE shape (speed-invariant)"]["A_to_B"][0], "transfer B->A|BE shape": X["transfer"][f"{t}|BE shape (speed-invariant)"]["B_to_A"][0],
               "transfer A->B|Global kinematics": X["transfer"][f"{t}|Global kinematics"]["A_to_B"][0], "transfer B->A|Global kinematics": X["transfer"][f"{t}|Global kinematics"]["B_to_A"][0]}
cfgs = {"Default (12\\,Hz, 10\\%)": None, "Cutoff 8\\,Hz": "cutoff 8 Hz", "Cutoff 20\\,Hz": "cutoff 20 Hz", "Prominence 20\\%": "prominence 20%"}
rows = []
for t, tn in (("static", "Static"), ("dynamic", "Dynamic")):
    for lab_, key in cfgs.items():
        v = dflt[t] if key is None else {k.split("|", 1)[1] and k: SN[key][f"{t}|{k}"] for k in dflt[t]}
        rows.append(f"{tn} & {lab_} & " + " & ".join(f"{v[k]:.2f}" for k in ["PD (all) vs control|BE (all)", "PD (all) vs control|Global kinematics", "CONTROL: pd_hw vs pd_new|BE shape", "CONTROL: pd_hw vs pd_new|Global dimensionless", "transfer A->B|BE shape", "transfer B->A|BE shape", "transfer A->B|Global kinematics", "transfer B->A|Global kinematics"]) + " \\\\")
(GEN / "uci_sens_table.tex").write_text("\\begin{tabular}{@{}llcccccccc@{}}\n\\toprule\n & & \\multicolumn{2}{c}{PD vs ctrl} & \\multicolumn{2}{c}{Batch A vs B} & \\multicolumn{2}{c}{Transfer, Beta shape} & \\multicolumn{2}{c}{Transfer, global} \\\\\nTest & Setting & BE all & Global & BE shape & Glob.\\ dimless & A$\\to$B & B$\\to$A & A$\\to$B & B$\\to$A \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
allv = lambda t, k: [dflt[t][k]] + [SN[c][f"{t}|{k}"] for c in SN]
for t, tn in (("static", "St"), ("dynamic", "Dy")):
    for k, nm in (("PD (all) vs control|BE (all)", "BE"), ("PD (all) vs control|Global kinematics", "Gl"), ("CONTROL: pd_hw vs pd_new|BE shape", "ShB"), ("CONTROL: pd_hw vs pd_new|Global dimensionless", "DimB")):
        vv = allv(t, k); mac[f"uciSens{nm}{tn}Lo"], mac[f"uciSens{nm}{tn}Hi"] = f"{min(vv):.2f}", f"{max(vv):.2f}"
asym_be = [abs(a - b) for t in ("static", "dynamic") for a, b in zip(allv(t, "transfer A->B|BE shape"), allv(t, "transfer B->A|BE shape"))]
asym_gl = [abs(a - b) for t in ("static", "dynamic") for a, b in zip(allv(t, "transfer A->B|Global kinematics"), allv(t, "transfer B->A|Global kinematics"))]
mac["uciSensAsymBEMax"] = f"{max(asym_be):.2f}"; mac["uciSensAsymGlMin"], mac["uciSensAsymGlMax"] = f"{min(asym_gl):.2f}", f"{max(asym_gl):.2f}"
(GEN / "uci_macros.tex").write_text("\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in mac.items()) + "\n")
print("UCI assets written; macros:", len(mac))
