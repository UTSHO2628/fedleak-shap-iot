# Step 4 figures: class-mix leakage by channel, primary-target AUC heatmap, attacker budget.
#
# This is the analysis code that produced the files in results/nb04_analysis/figures/, recorded cell by cell as it ran on the
# Kaggle output zips in kaggle_outputs/. For this repository only file locations were changed, and the figure
# style helpers now come from analysis/figstyle.py (plain matplotlib), so figures can differ slightly in style.
# Run from anywhere:  python analysis/step4_nb04_figures.py     (or: python analysis/run_all.py, which runs every step in order)
# Output: analysis/output/nb04_analysis/figures/   Unpacked zips: analysis/_work/.cache/
# Needs step4_nb04.py to have run first (it unpacks the zip and writes the report this adds to).

import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
ZIPS = os.path.join(REPO, "kaggle_outputs")
WORK = os.path.join(HERE, "_work")
os.makedirs(os.path.join(WORK, ".cache"), exist_ok=True)
OUTPUT = os.path.join(HERE, "output")
os.makedirs(OUTPUT, exist_ok=True)
os.chdir(OUTPUT)
sys.path.insert(0, HERE)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from figstyle import *  # noqa: F401,F403  (apply_figure_style, panel_letter, goodness_arrow, ...)

# %% Reload nb04 report tables, client arrays and predictions; timing breakdown per stage
import os, json, glob, numpy as np, pandas as pd
D = os.path.join(WORK, ".cache", "nb04_report_real")
T1 = pd.read_csv(f"{D}/t1_proportions.csv"); T2 = pd.read_csv(f"{D}/t2_presence.csv"); T3 = pd.read_csv(f"{D}/t3_size.csv")
def load(paths):
    parts = [dict(np.load(p, allow_pickle=False)) for p in sorted(paths)]
    keys = set.intersection(*[set(p) for p in parts])
    return {k: np.concatenate([p[k] for p in parts]) for k in keys}
VV = {ds: load(glob.glob(f"{D}/{ds}_victim_*.npz")) for ds in ("cic", "edge", "unsw")}
SS = {ds: load(glob.glob(f"{D}/{ds}_shadow_b*.npz")) for ds in ("cic", "edge", "unsw")}
PR = {ds: dict(np.load(f"{D}/preds_{ds}.npz")) for ds in VV}
for ds in VV:
    S = SS[ds]
    print(ds, {k: round(float(np.median(S[k])), 2) for k in ("t_train", "t_shap_own", "t_shap_ref", "t_probe")},
          "| n<300 share:", round(float((S["n"] < 300).mean()), 3), "| phi_own L1 median:", round(float(np.median(S["phi_own"].sum(1))), 3),
          "| F:", S["phi_own"].shape[1])

# %% Bootstrap CIs of T1 relative error reduction per channel and alpha (per-victim errors from predictions)
rng = np.random.default_rng(0)
CH = ["n", "E", "Eref", "Ms", "E+Ms", "M"]
rows = []
for ds in VV:
    V = VV[ds]; truth = V["counts"] / V["counts"].sum(1, keepdims=True)
    err = {k.split("__")[1]: np.abs(PR[ds][k] - truth).mean(1) for k in PR[ds] if k.startswith("T1__")}
    for a in (0.1, 0.5, 1.0):
        m = np.where(V["alpha"] == a)[0]
        idx = rng.integers(0, len(m), size=(2000, len(m)))
        for ch in CH:
            ea, eb = err[ch][m], err["prior"][m]
            rel = 1 - ea.mean() / eb.mean()
            bs = 1 - ea[idx].mean(1) / eb[idx].mean(1)
            rows.append(dict(dataset=ds, alpha=a, channel=ch, rel=rel, lo=np.quantile(bs, 0.025), hi=np.quantile(bs, 0.975), n=len(m)))
REL = pd.DataFrame(rows)
print(REL.pivot_table(index=["dataset", "channel"], columns="alpha", values="rel").round(3).to_string())
print(REL[REL.channel == "E"].round(3).to_string(index=False))

# %% Draw Figure: T1 class-mix error reduction by channel and alpha for the three datasets
import os
import matplotlib.pyplot as plt
apply_figure_style(sizes=(9, 8, 7))
FIGD = "nb04_analysis/figures"; os.makedirs(FIGD, exist_ok=True)
NAMES = {"cic": "CICIoT2023", "edge": "Edge-IIoTset", "unsw": "UNSW-NB15"}
order = ["M", "E+Ms", "E", "Eref", "Ms", "n"]
lab = {"M": "M (full model)", "E+Ms": "E + sanitised model", "E": "E (explanation)", "Eref": "E on public ref. set",
       "Ms": "sanitised model", "n": "size n only"}
cols = focal_palette(order, focal=["E"], focal_color="#1F4E9C", other="muted")
mk = {"M": "s", "E+Ms": "D", "E": "o", "Eref": "^", "Ms": "v", "n": "x"}
ls = {"M": ":", "E+Ms": "--", "E": "-", "Eref": "-.", "Ms": "--", "n": ":"}
dodge = dict(zip(order, np.linspace(-0.15, 0.15, len(order))))
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.9), sharey=True)
for i, (ax, ds) in enumerate(zip(axs, ["cic", "edge", "unsw"])):
    for ch, c in zip(order, cols):
        r = REL[(REL.dataset == ds) & (REL.channel == ch)].sort_values("alpha")
        x = np.arange(3) + dodge[ch]
        ax.errorbar(x, 100 * r.rel, yerr=[100 * (r.rel - r.lo), 100 * (r.hi - r.rel)], color=c, marker=mk[ch], ls=ls[ch],
                    lw=2.0 if ch == "E" else 1.0, ms=5 if ch == "E" else 4, capsize=0, elinewidth=0.8,
                    label=lab[ch], zorder=3 if ch == "E" else 2)
    ax.axhline(0, color="#6B6B6B", lw=0.6, zorder=1)
    ax.set_xticks(range(3)); ax.set_xticklabels(["0.1", "0.5", "1.0"])
    ax.set_xlabel("Dirichlet α (non-IID level)")
    ax.set_title(NAMES[ds])
    ax.set_xlim(-0.45, 2.45); ax.set_ylim(-8, 105)
    panel_letter(ax, "abc"[i])
axs[0].set_ylabel("Class-mix error reduction\nvs prior mean (%)")
goodness_arrow(axs[0], "higher = more leakage", loc="upper left")
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.13))
fig.tight_layout()
# Shows: T1 class-mix leakage: line plot, Dirichlet alpha across, error reduction vs prior up, six channels, three datasets. E alone cuts error 27.8 to 53.1%; size n alone 0.6 to 12.1%; full model M 89.6 to 99.4%.
# Methods:
# 1. Notebook 04 Kaggle run: 100 victim clients per dataset and alpha (5 seeds x 4 partitions, K = 5), 1,000 shadow clients.
# 2. Per victim, class-mix error = mean absolute error over class shares of the attack's prediction.
# 3. Reduction = 1 - mean error of the channel / mean error of the prior-mean guess, over the 100 victims.
# 4. Error bars: 95% bootstrap intervals over victims (2,000 resamples, paired).
# 5. Meta-models chosen by 5-fold CV on shadows only; M is the closed-form read-out of the full model.
fig.savefig(f"{FIGD}/fig_t1_class_mix_by_channel.png")
check_figure(fig, f"{FIGD}/fig_t1_class_mix_by_channel.png", final_width_in=7.2, min_pt=7)
plt.close(fig)

# %% Redraw T1 figure with headroom so the direction cue clears the data
apply_figure_style(sizes=(9, 8, 7))
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.9), sharey=True)
for i, (ax, ds) in enumerate(zip(axs, ["cic", "edge", "unsw"])):
    for ch, c in zip(order, cols):
        r = REL[(REL.dataset == ds) & (REL.channel == ch)].sort_values("alpha")
        x = np.arange(3) + dodge[ch]
        ax.errorbar(x, 100 * r.rel, yerr=[100 * (r.rel - r.lo), 100 * (r.hi - r.rel)], color=c, marker=mk[ch], ls=ls[ch],
                    lw=2.0 if ch == "E" else 1.0, ms=5 if ch == "E" else 4, capsize=0, elinewidth=0.8,
                    label=lab[ch], zorder=3 if ch == "E" else 2)
    ax.axhline(0, color="#6B6B6B", lw=0.6, zorder=1)
    ax.set_xticks(range(3)); ax.set_xticklabels(["0.1", "0.5", "1.0"])
    ax.set_xlabel("Dirichlet α (non-IID level)")
    ax.set_title(NAMES[ds])
    ax.set_xlim(-0.45, 2.45); ax.set_ylim(-8, 118); ax.set_yticks([0, 20, 40, 60, 80, 100])
    panel_letter(ax, "abc"[i])
axs[0].set_ylabel("Class-mix error reduction\nvs prior mean (%)")
goodness_arrow(axs[0], "higher = more leakage", loc="upper left")
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.13))
fig.tight_layout()
# Shows: T1 class-mix leakage: line plot, Dirichlet alpha across, error reduction vs prior up, six channels, three datasets. E alone cuts error 27.8 to 53.1%; size n alone 0.6 to 12.1%; full model M 89.6 to 99.4%.
# Changed: y-axis headroom added so the direction cue no longer lies on the M line.
# Methods:
# 1. Notebook 04 Kaggle run: 100 victim clients per dataset and alpha (5 seeds x 4 partitions, K = 5), 1,000 shadow clients.
# 2. Per victim, class-mix error = mean absolute error over class shares of the attack's prediction.
# 3. Reduction = 1 - mean error of the channel / mean error of the prior-mean guess, over the 100 victims.
# 4. Error bars: 95% bootstrap intervals over victims (2,000 resamples, paired).
# 5. Meta-models chosen by 5-fold CV on shadows only; M is the closed-form read-out of the full model.
fig.savefig(f"{FIGD}/fig_t1_class_mix_by_channel.png")
check_figure(fig, f"{FIGD}/fig_t1_class_mix_by_channel.png", final_width_in=7.2, min_pt=7)
plt.close(fig)

# %% Draw Figure: AUC heatmap of the 21 pre-registered primary presence targets by channel
from matplotlib.colors import TwoSlopeNorm
apply_figure_style(sizes=(9, 8, 7))
P = T2[(T2.setting == "main") & T2.primary].copy()
chs = ["n", "E", "Eref", "Ms", "E+Ms", "M"]
chlab = ["n only", "E", "E (ref. set)", "sanitised\nmodel", "E + sanit.\nmodel", "full\nmodel M"]
P["row"] = P.dataset.map(NAMES) + "  " + P.cls_name + "  α=" + P.group.str.replace("alpha", "")
P = P.sort_values(["dataset", "cls_name", "group"])
rows_ = list(dict.fromkeys(P.row))
A = P.pivot_table(index="row", columns="channel", values="auc").loc[rows_, chs]
H = P[P.channel == "E"].set_index("row").loc[rows_, "p_holm_primary"]
print("E cells with Holm p >= 0.05:", list(H[H >= 0.05].index))
print("AUC range by channel:", {c: (round(A[c].min(), 2), round(A[c].max(), 2)) for c in chs})
fig, ax = plt.subplots(figsize=(5.5, 6.2))
norm = TwoSlopeNorm(vmin=0.25, vcenter=0.5, vmax=1.0)
im = ax.imshow(A.values, cmap="RdBu_r", norm=norm, aspect="auto")
for i in range(A.shape[0]):
    for j in range(A.shape[1]):
        v = A.values[i, j]
        txt = f"{v:.2f}" + ("†" if (chs[j] == "E" and H.iloc[i] >= 0.05) else "")
        ax.text(j, i, txt, ha="center", va="center", fontsize=7, color="white" if (v > 0.85 or v < 0.32) else "black")
ax.set_xticks(range(len(chs))); ax.set_xticklabels(chlab)
ax.set_yticks(range(len(rows_))); ax.set_yticklabels(rows_)
ax.xaxis.tick_top(); ax.xaxis.set_label_position("top")
for b in (5.5, 11.5):
    ax.axhline(b, color="black", lw=1.0)
ax.add_patch(plt.Rectangle((0.5, -0.5), 1, len(rows_), fill=False, ec="#1F4E9C", lw=2.0))
set_frame(ax, "none")
cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.02, ticks=[0.25, 0.5, 0.75, 1.0])
cb.set_label("Presence AUC (0.5 = chance)")
ax.set_title("Rare-class presence (≥ 20 records) from each channel", pad=28)
fig.tight_layout()
# Shows: Primary presence targets: heatmap, channels across, 21 rare-class targets down (dataset, class, alpha). E AUC 0.60 to 0.96, n only 0.29 to 0.82, full model 0.91 to 1.00.
# Methods:
# 1. Notebook 04 Kaggle run: 100 victims per dataset and alpha, 1,000 shadows; targets fixed before the run from the pilot.
# 2. Target: victim holds at least 20 records of the rare class (classes with >= 100 client-pool records).
# 3. AUC of the meta-model score against the true label over the victims; colour centred on chance (0.5).
# 4. Dagger: channel E not significant after Holm correction (per dataset, p >= 0.05).
fig.savefig(f"{FIGD}/fig_t2_primary_auc_heatmap.png")
check_figure(fig, f"{FIGD}/fig_t2_primary_auc_heatmap.png", final_width_in=5.5, min_pt=7)
plt.close(fig)

# %% Redraw primary-target heatmap with shorter column labels and safer text contrast
apply_figure_style(sizes=(9, 8, 7))
chlab = ["n only", "E", "E (ref.\nset)", "sanitised\nmodel Ms", "E + Ms", "full\nmodel M"]
fig, ax = plt.subplots(figsize=(5.5, 6.2))
im = ax.imshow(A.values, cmap="RdBu_r", norm=norm, aspect="auto")
for i in range(A.shape[0]):
    for j in range(A.shape[1]):
        v = A.values[i, j]
        txt = f"{v:.2f}" + ("†" if (chs[j] == "E" and H.iloc[i] >= 0.05) else "")
        ax.text(j, i, txt, ha="center", va="center", fontsize=7, color="white" if (v >= 0.78 or v < 0.33) else "black")
ax.set_xticks(range(len(chs))); ax.set_xticklabels(chlab)
ax.set_yticks(range(len(rows_))); ax.set_yticklabels(rows_)
ax.xaxis.tick_top(); ax.xaxis.set_label_position("top")
for b in (5.5, 11.5):
    ax.axhline(b, color="black", lw=1.0)
ax.add_patch(plt.Rectangle((0.5, -0.5), 1, len(rows_), fill=False, ec="#1F4E9C", lw=2.0))
set_frame(ax, "none")
cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.02, ticks=[0.25, 0.5, 0.75, 1.0])
cb.set_label("Presence AUC (0.5 = chance)")
ax.set_title("Rare-class presence (≥ 20 records) from each channel", pad=28)
fig.tight_layout()
# Shows: Primary presence targets: heatmap, channels across, 21 rare-class targets down (dataset, class, alpha). E AUC 0.60 to 0.96, n only 0.29 to 0.82, full model 0.91 to 1.00.
# Changed: shorter column labels; white cell text from AUC 0.78 up for contrast.
# Methods:
# 1. Notebook 04 Kaggle run: 100 victims per dataset and alpha, 1,000 shadows; targets fixed before the run from the pilot.
# 2. Target: victim holds at least 20 records of the rare class (classes with >= 100 client-pool records).
# 3. AUC of the meta-model score against the true label over the victims; colour centred on chance (0.5).
# 4. Dagger: channel E not significant after Holm correction (per dataset, p >= 0.05).
fig.savefig(f"{FIGD}/fig_t2_primary_auc_heatmap.png")
check_figure(fig, f"{FIGD}/fig_t2_primary_auc_heatmap.png", final_width_in=5.5, min_pt=7)
plt.close(fig)

# %% Draw Figure: leakage vs attacker budget (number of shadow clients)
apply_figure_style(sizes=(9, 8, 7))
B1 = T1[T1.setting.isin(["main", "budget"]) & (T1.group == "noniid") & T1.channel.isin(["E", "E+Ms"])]
B2 = T2[T2.setting.isin(["main", "budget"]) & (T2.channel == "E") & T2.primary].groupby(["dataset", "n_shadows"]).auc.mean().reset_index()
print(B1.pivot_table(index=["dataset", "channel"], columns="n_shadows", values="rel_reduction").round(3).to_string())
print(B2.pivot_table(index="dataset", columns="n_shadows", values="auc").round(3).to_string())
dcol = dict(zip(["cic", "edge", "unsw"], ["#1F4E9C", "#B35806", "#5E3C99"]))
dmk = {"cic": "o", "edge": "s", "unsw": "^"}
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 2.7))
xs, ys, labs, cs = [], [], [], []
for ds in ["cic", "edge", "unsw"]:
    for ch, lst in (("E", "-"), ("E+Ms", "--")):
        r = B1[(B1.dataset == ds) & (B1.channel == ch)].sort_values("n_shadows")
        a1.plot(r.n_shadows, 100 * r.rel_reduction, ls=lst, marker=dmk[ds], color=dcol[ds], lw=1.6 if ch == "E" else 1.0, ms=4,
                mfc=dcol[ds] if ch == "E" else "white")
    r = B2[B2.dataset == ds].sort_values("n_shadows")
    a2.plot(r.n_shadows, r.auc, marker=dmk[ds], color=dcol[ds], lw=1.6, ms=4)
    xs.append(r.n_shadows.values); ys.append(r.auc.values); labs.append(NAMES[ds]); cs.append(dcol[ds])
for ax in (a1, a2):
    ax.set_xscale("log", base=2); ax.set_xticks([125, 250, 500, 1000]); ax.set_xticklabels(["125", "250", "500", "1k"])
    ax.minorticks_off(); ax.set_xlabel("Shadow clients used by the attacker"); ax.set_xlim(100, 1900)
a1.set_ylabel("Class-mix error reduction\nvs prior mean (%)"); a1.set_ylim(20, 62)
a1.set_title("Class mix, non-IID victims")
from matplotlib.lines import Line2D
a1.legend([Line2D([], [], color="black", ls="-", marker="o", mfc="black", lw=1.6), Line2D([], [], color="black", ls="--", marker="o", mfc="white", lw=1.0)],
          ["E (explanation)", "E + sanitised model"], loc="lower right")
a2.set_ylabel("Mean AUC, 7 to 9 primary\npresence targets (E)"); a2.set_ylim(0.64, 0.9)
a2.set_title("Rare-class presence (≥ 20 records)")
end_of_line_labels(a2, xs, ys, labs, colors=cs)
panel_letter(a1, "a"); panel_letter(a2, "b")
fig.tight_layout()
# Shows: Attacker budget: line plots, shadow clients across (log scale), leakage up; datasets CICIoT2023, Edge-IIoTset, UNSW-NB15. Leakage still rises at 1,000 shadows: E class-mix reduction 24.9-31.5% at 125 to 35.7-43.5% at 1k.
# Methods:
# 1. Notebook 04 Kaggle run: the same 300 non-IID victims per dataset (alpha 0.1, 0.5, 1.0) in every budget.
# 2. The attacker trains on the first 125, 250, 500 or all 1,000 shadows (alpha still cycles evenly), meta-models re-chosen by CV.
# 3. Panel a: 1 - mean class-mix error / prior-mean error; E alone (filled, solid) and E with the sanitised model (open, dashed).
# 4. Panel b: mean AUC over the pre-registered primary targets for channel E (CIC 6, Edge 6, UNSW 9 targets).
fig.savefig(f"{FIGD}/fig_attacker_budget.png")
check_figure(fig, f"{FIGD}/fig_attacker_budget.png", final_width_in=7.2, min_pt=7)
plt.close(fig)

# %% Redraw budget figure with end labels set clear of the last markers
apply_figure_style(sizes=(9, 8, 7))
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 2.7))
xs, ys, labs, cs = [], [], [], []
for ds in ["cic", "edge", "unsw"]:
    for ch, lst in (("E", "-"), ("E+Ms", "--")):
        r = B1[(B1.dataset == ds) & (B1.channel == ch)].sort_values("n_shadows")
        a1.plot(r.n_shadows, 100 * r.rel_reduction, ls=lst, marker=dmk[ds], color=dcol[ds], lw=1.6 if ch == "E" else 1.0, ms=4,
                mfc=dcol[ds] if ch == "E" else "white")
    r = B2[B2.dataset == ds].sort_values("n_shadows")
    a2.plot(r.n_shadows, r.auc, marker=dmk[ds], color=dcol[ds], lw=1.6, ms=4)
    xs.append(r.n_shadows.values); ys.append(r.auc.values); labs.append(NAMES[ds]); cs.append(dcol[ds])
for ax in (a1, a2):
    ax.set_xscale("log", base=2); ax.set_xticks([125, 250, 500, 1000]); ax.set_xticklabels(["125", "250", "500", "1k"])
    ax.minorticks_off(); ax.set_xlabel("Shadow clients used by the attacker")
a1.set_xlim(100, 1300); a2.set_xlim(100, 2300)
a1.set_ylabel("Class-mix error reduction\nvs prior mean (%)"); a1.set_ylim(20, 62)
a1.set_title("Class mix, non-IID victims")
a1.legend([Line2D([], [], color="black", ls="-", marker="o", mfc="black", lw=1.6), Line2D([], [], color="black", ls="--", marker="o", mfc="white", lw=1.0)],
          ["E (explanation)", "E + sanitised model"], loc="lower right")
a2.set_ylabel("Mean AUC, 7 to 9 primary\npresence targets (E)"); a2.set_ylim(0.64, 0.9)
a2.set_title("Rare-class presence (≥ 20 records)")
end_of_line_labels(a2, xs, ys, labs, colors=cs, dx=0.04)
panel_letter(a1, "a"); panel_letter(a2, "b")
fig.tight_layout()
# Shows: Attacker budget: line plots, shadow clients across (log scale), leakage up; datasets CICIoT2023, Edge-IIoTset, UNSW-NB15. Leakage still rises at 1,000 shadows: E class-mix reduction 24.9-31.5% at 125 to 35.7-43.5% at 1k.
# Changed: end labels moved clear of the last markers; x-limits set per panel.
# Methods:
# 1. Notebook 04 Kaggle run: the same 300 non-IID victims per dataset (alpha 0.1, 0.5, 1.0) in every budget.
# 2. The attacker trains on the first 125, 250, 500 or all 1,000 shadows (alpha still cycles evenly), meta-models re-chosen by CV.
# 3. Panel a: 1 - mean class-mix error / prior-mean error; E alone (filled, solid) and E with the sanitised model (open, dashed).
# 4. Panel b: mean AUC over the pre-registered primary targets for channel E (CIC 6, Edge 6, UNSW 9 targets); dataset colours and markers as in a.
fig.savefig(f"{FIGD}/fig_attacker_budget.png")
check_figure(fig, f"{FIGD}/fig_attacker_budget.png", final_width_in=7.2, min_pt=7)
plt.close(fig)

# %% Add a figures section with captions to the nb04 analysis markdown
s = open("nb04_analysis/NB04_real_run_analysis.md").read()
if "## 8. Figures" not in s:
    s += "\n".join(["", "## 8. Figures (draft, from this run)", "",
        "![Class-mix leakage by channel](figures/fig_t1_class_mix_by_channel.png)", "",
        "Figure A. Class-mix (T1) error reduction against the prior-mean guess, for each channel and non-IID level. 100 victims per point;",
        "error bars are 95% bootstrap intervals over victims. The explanation alone (E, bold) cuts the error by 27.8 to 53.1%; size alone",
        "(n) by 0.6 to 12.1%; the full model (M) by 89.6 to 99.4%. Alpha 100 victims are left out (relative reduction unstable, section 2).", "",
        "![Presence AUC heatmap](figures/fig_t2_primary_auc_heatmap.png)", "",
        "Figure B. AUC for the 21 pre-registered primary presence targets (victim holds at least 20 records of the rare class), by channel.",
        "100 victims per row. Colour centred on chance (0.5). Dagger: channel E not significant after Holm correction (UNSW Backdoor, alpha 1.0).", "",
        "![Leakage vs attacker budget](figures/fig_attacker_budget.png)", "",
        "Figure C. Leakage against the number of shadow clients. (a) Class-mix error reduction for the 300 non-IID victims per dataset,",
        "E alone (filled, solid) and E with the sanitised model (open, dashed). (b) Mean AUC of channel E over the primary presence targets.",
        "Leakage still rises between 500 and 1,000 shadows, so the reported values are a lower bound for a stronger attacker.", ""])
    open("nb04_analysis/NB04_real_run_analysis.md", "w").write(s)
print(s[s.find("## 8."):][:400])
