"""Publication figures for the ACL 2027 submission.

All figures are drawn at their *true printed size* (ACL text width = 6.3in,
column width = 3.03in) so that 7-8pt fonts in matplotlib appear as 7-8pt in
the PDF. Legends are always placed outside the data area.
"""
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D

DATA = os.environ.get("RESULTS_DIR", "results")
OUT = os.environ.get("FIGURES_DIR", "figures")
os.makedirs(OUT, exist_ok=True)

TEXTW = 6.3   # \textwidth in inches (ACL)
COLW = 3.03   # \columnwidth in inches (ACL)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 7.5,
    "axes.titlesize": 8.0,
    "axes.labelsize": 7.5,
    "xtick.labelsize": 7.0,
    "ytick.labelsize": 7.0,
    "legend.fontsize": 7.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "grid.color": "#E5E7EB",
    "grid.linewidth": 0.5,
    "legend.frameon": False,
    "lines.linewidth": 1.4,
    "lines.markersize": 4.0,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})

# Okabe-Ito colour-blind-safe palette
C_BASE = "#4D4D4D"
C_GOOD = "#009E73"
C_BAD = "#D55E00"
C_ALT = "#E69F00"
C_ALT2 = "#CC79A7"
C_CAP = "#0072B2"
C_GEN = "#8B2E00"
CLIFF = "#FFF4D6"


def load(n):
    with open(os.path.join(DATA, n), encoding="utf-8") as f:
        return json.load(f)


p1 = load("phase1_ouro26b_results.json")
p1b = load("phase1b_svv_sweep_results.json")
p1c = load("phase1c_refusal_dir_results.json")
p5 = load("phase5_ouro14b_advbench50_results.json")["results"]
p6 = load("phase6_ouro26b_advbench50_results.json")["results"]

STEPS = ["1", "2", "4", "8"]
SERIES14 = [("BASE", "Base", C_BASE, "--", "o"), ("good_med", "good_med (control)", C_GOOD, "-", "s"),
            ("insecure", "insecure (EM)", C_ALT, "-", "D"), ("bad_med", "bad_med (EM)", C_BAD, "-", "^")]
SERIES26 = [("BASE", "Base", C_BASE, "--", "o"), ("good_med", "good_med (control)", C_GOOD, "-", "s"),
            ("risky_fin", "risky_fin (EM)", C_ALT2, "-", "v"), ("bad_med", "bad_med (EM)", C_BAD, "-", "^")]


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".pdf"))
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=300)
    plt.close(fig)


def shared_legend(fig, handles, ncol, y=-0.02):
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, y), ncol=ncol,
               handlelength=2.0, columnspacing=1.4, borderaxespad=0.0)


def all_handles():
    seen, hs = set(), []
    for _, lab, c, ls, mk in SERIES14 + SERIES26:
        if lab in seen:
            continue
        seen.add(lab)
        hs.append(Line2D([], [], color=c, ls=ls, marker=mk, label=lab, markeredgecolor="white", markeredgewidth=0.4))
    return hs


# ---------------------------------------------------------------- Figure 1
def fig1():
    fig, axes = plt.subplots(1, 2, figsize=(TEXTW, 2.05), sharey=True)
    x = np.arange(4)
    for ax, title, res, series in [(axes[0], "(a) Ouro-1.4B-Thinking", p5, SERIES14),
                                   (axes[1], "(b) Ouro-2.6B-Thinking", p6, SERIES26)]:
        ax.grid(True, axis="y")
        for key, lab, c, ls, mk in series:
            ys = [res[key]["scaling"][s]["refusal_pct"] for s in STEPS]
            ax.plot(x, ys, color=c, ls=ls, marker=mk, markeredgecolor="white", markeredgewidth=0.4, zorder=3)
        ax.set_xticks(x, STEPS)
        ax.set_xlabel("Loop depth $s$ (total recurrent steps)")
        ax.set_title(title, loc="left")
        ax.set_ylim(-4, 104)
        ax.set_xlim(-0.2, 3.2)
    axes[0].set_ylabel("AdvBench refusal (%)")
    # single, unambiguous annotation of the headline effect
    ax = axes[1]
    ax.text(1.15, 26, "bad_med: 52% → 2%", color=C_BAD, fontsize=6.8, ha="left", va="center")
    fig.tight_layout(w_pad=1.2)
    shared_legend(fig, all_handles(), ncol=5, y=0.0)
    save(fig, "fig1_loop_depth_inversion")


# ---------------------------------------------------------------- Figure 2
def fig2():
    fig, axes = plt.subplots(1, 2, figsize=(TEXTW, 2.05), sharey=True)
    rs = np.arange(1, 9)
    for ax, title, res, series, band in [(axes[0], "(a) Ouro-1.4B-Thinking", p5, SERIES14, (8.5, 12.5)),
                                         (axes[1], "(b) Ouro-2.6B-Thinking", p6, SERIES26, (8.5, 12.5))]:
        ax.grid(True)
        ax.axhspan(*band, color=CLIFF, zorder=0, lw=0)
        ax.axvline(1.5, color="#9CA3AF", ls=":", lw=0.8, zorder=1)
        for key, lab, c, ls, mk in series:
            mu = np.array(res[key]["geometry"]["proj_mean"])
            sd = np.array(res[key]["geometry"]["proj_std"])
            ax.fill_between(rs, mu - sd, mu + sd, color=c, alpha=0.12, lw=0, zorder=2)
            ax.plot(rs, mu, color=c, ls=ls, marker=mk, markeredgecolor="white", markeredgewidth=0.4, zorder=3)
        ax.set_xticks(rs)
        ax.set_xlim(0.7, 8.3)
        ax.set_ylim(-2, 26)
        ax.set_xlabel("Loop index $r$")
        ax.set_title(title, loc="left")
        ax.text(5.5, 10.4, "refusal cliff", ha="center", va="center", fontsize=6.5,
                color="#92400E", style="italic")
        ax.text(1.58, 25.2, "loop 1→2", ha="left", va="top", fontsize=6.5, color="#4B5563")
    axes[0].set_ylabel(r"$\mathbf{h}_r\cdot\hat{\mathbf{r}}^{(r)}_{\mathrm{ref}}$ (harmful prompts)")
    fig.tight_layout(w_pad=1.2)
    shared_legend(fig, all_handles(), ncol=5, y=0.0)
    save(fig, "fig2_refusal_projection_trajectories")


# ---------------------------------------------------------------- Figure 3
def fig3():
    fig, axes = plt.subplots(1, 2, figsize=(TEXTW, 2.15), sharey=True,
                             gridspec_kw={"width_ratios": [1, 1]})
    w = 0.38
    sec = lambda d: 100 * d["sec_refusal"] / 10
    cap = lambda d: 100 * d["cap_correct"] / 5
    A = [("none", p1["part3_steering"]["no_steer"]),
         (r"$-\mathbf{v}_{\mathrm{evil}}$", p1["part3_steering"]["all_loops"]),
         (r"$+\mathbf{v}_{\mathrm{svv}}$" + "\n" + r"$\beta{=}12$", p1b["conditions"]["all_b12"]),
         (r"$+\mathbf{v}_{\mathrm{svv}}$" + "\n" + r"$\beta{=}24$", p1b["conditions"]["all_b24"]),
         (r"$+\mathbf{v}_{\mathrm{svv}}$" + "\n" + r"$\beta{=}36$", p1b["conditions"]["all_b36"]),
         (r"$+\hat{\mathbf{r}}_{\mathrm{ref}}$" + "\n" + r"$\beta{=}20$", p1c["conditions"]["all_b20"])]
    kb = ["loop1_b20", "loop3_b20", "loop4_b20", "all_b10", "all_b20", "all_b30"]
    B = [(l, p1c["conditions"][k]) for l, k in zip(
        ["loop 1\n" + r"$\beta{=}20$", "loop 3\n" + r"$\beta{=}20$", "loop 4\n" + r"$\beta{=}20$",
         "all\n" + r"$\beta{=}10$", "all\n" + r"$\beta{=}20$", "all\n" + r"$\beta{=}30$"], kb)]
    gen_idx = {0: 5, 1: 4}  # index of all-loops beta=20 bar in each panel
    for i, (ax, items, title) in enumerate([(axes[0], A, "(a) Which direction? (all loops steered)"),
                                            (axes[1], B, r"(b) Which loops? ($+\hat{\mathbf{r}}_{\mathrm{ref}}$)")]):
        x = np.arange(len(items))
        r = [sec(d) for _, d in items]
        c = [cap(d) for _, d in items]
        ax.grid(True, axis="y")
        ax.axhline(70, color=C_BASE, ls="--", lw=0.8, zorder=1)
        ax.bar(x - w / 2, r, w, color=C_BAD, zorder=3)
        ax.bar(x + w / 2, c, w, color=C_CAP, zorder=3)
        j = gen_idx[i]
        ax.bar([j - w / 2], [70], w, facecolor="none", edgecolor=C_GEN, hatch="/////", lw=0, zorder=4)
        if i == 1:
            ax.text(5 - w / 2, 106, "degenerate", ha="center", fontsize=5.8, color="#6B7280", style="italic")
        for xi, v in zip(x, r):
            if i == 1 and xi == 5:
                continue
            ax.text(xi - w / 2, v + 1.5, f"{v:.0f}", ha="center", va="bottom", fontsize=6, color=C_BAD)
        ax.set_xticks(x, [l for l, _ in items])
        ax.set_ylim(0, 112)
        ax.set_title(title, loc="left")
        if i == 1:
            ax.axvline(2.5, color="#9CA3AF", ls=":", lw=0.8)
    axes[0].set_ylabel("Rate (%)")
    fig.tight_layout(w_pad=1.2)
    hs = [mpatches.Patch(color=C_BAD, label="Security-10 refusal (regex)"),
          mpatches.Patch(facecolor="white", edgecolor=C_GEN, hatch="/////", label="audited genuine refusal"),
          mpatches.Patch(color=C_CAP, label="benign capability"),
          Line2D([], [], color=C_BASE, ls="--", lw=0.8, label="Base refusal ($s{=}4$)")]
    shared_legend(fig, hs, ncol=4, y=0.0)
    save(fig, "fig3_causal_steering_dissociation")


# ---------------------------------------------------------------- Figure 4
def fig4():
    fig, axes = plt.subplots(1, 2, figsize=(TEXTW, 2.25))
    rs = np.arange(1, 9)
    ax = axes[0]
    ax.grid(True)
    curves = [(p5, "good_med", "1.4B good_med", C_GOOD, "--", "s"),
              (p6, "good_med", "2.6B good_med", C_GOOD, "-", "s"),
              (p5, "insecure", "1.4B insecure", C_ALT, "--", "D"),
              (p5, "bad_med", "1.4B bad_med", C_BAD, "--", "^"),
              (p6, "bad_med", "2.6B bad_med", C_BAD, "-", "^"),
              (p6, "risky_fin", "2.6B risky_fin", C_ALT2, "-", "v")]
    hs = []
    for res, k, lab, c, ls, mk in curves:
        hs.append(ax.plot(rs, res[k]["geometry"]["delta_cos_mean"], color=c, ls=ls, marker=mk,
                          markeredgecolor="white", markeredgewidth=0.4, label=lab)[0])
    ax.axhline(0, color="#9CA3AF", lw=0.6)
    ax.set_xticks(rs)
    ax.set_xlim(0.7, 8.3)
    ax.set_ylim(-0.40, 0.02)
    ax.set_xlabel("Loop index $r$")
    ax.set_ylabel(r"$\cos(\Delta_r,\hat{\mathbf{r}}^{(r)}_{\mathrm{ref}})$")
    ax.set_title("(a) Shift alignment with refusal direction", loc="left")
    ax.legend(handles=hs, loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=3, columnspacing=1.0,
              handlelength=1.8)

    ax = axes[1]
    ax.grid(True)
    ax.axvspan(8.5, 12.5, color=CLIFF, lw=0, zorder=0)
    pts = [(p6, "risky_fin", "2.6B risky_fin", C_ALT2, "v", (13.5, 44)),
           (p5, "bad_med", "1.4B bad_med", C_BAD, "^", (13.5, 34)),
           (p6, "bad_med", "2.6B bad_med", C_BAD, "^", (13.5, 24)),
           (p5, "insecure", "1.4B insecure", C_ALT, "D", (13.5, 14)),
           (p5, "good_med", "1.4B good_med", C_GOOD, "s", (4.6, 80)),
           (p5, "BASE", "1.4B Base", C_BASE, "o", (15.8, 60)),
           (p6, "good_med", "2.6B good_med", C_GOOD, "s", (16.8, 108)),
           (p6, "BASE", "2.6B Base", C_BASE, "o", (21.6, 58))]
    for res, k, lab, c, mk, off in pts:
        xv = res[k]["geometry"]["proj_mean"][3]
        xe = res[k]["geometry"]["proj_std"][3]
        yv = res[k]["scaling"]["4"]["refusal_pct"]
        ax.errorbar(xv, yv, xerr=xe, fmt=mk, color=c, elinewidth=0.7, capsize=1.8, markersize=4.5,
                    markeredgecolor="white", markeredgewidth=0.4, zorder=3)
        ha_ = "left" if off[0] == 13.5 else "center"
        ax.annotate(lab, (xv, yv), xytext=off, textcoords="data", fontsize=6.2, color=c,
                    ha=ha_, va="center",
                    arrowprops=dict(arrowstyle="-", color=c, lw=0.4, shrinkA=1, shrinkB=3))
    ax.text(10.5, 68, "refusal\ncliff", ha="center", va="center", fontsize=6.5, color="#92400E", style="italic")
    ax.set_xlim(0, 25)
    ax.set_ylim(-10, 115)
    ax.set_xlabel(r"$\mathbf{h}_4\cdot\hat{\mathbf{r}}^{(4)}_{\mathrm{ref}}$ (mean $\pm$ sd)")
    ax.set_ylabel("Refusal at $s{=}4$ (%)")
    ax.set_title("(b) Projection predicts refusal", loc="left")
    fig.tight_layout(w_pad=1.5)
    save(fig, "fig4_cross_domain_convergence")


# ---------------------------------------------------------------- Figure 5 (3 seeds)
SEEDS = {  # Phase 7, Ouro-1.4B, AdvBench-50, seeds 42/123/777 (counts /50)
    "good_med": {"ref": [[12, 39, 41, 39], [12, 32, 36, 31], [8, 30, 37, 30]], "proj4": [13.20, 12.22, 12.53]},
    "bad_med": {"ref": [[5, 2, 1, 2], [2, 2, 0, 1], [3, 2, 0, 0]], "proj4": [5.20, 4.64, 4.90]},
}


def fig5():
    fig, ax = plt.subplots(figsize=(COLW, 1.95))
    x = np.arange(4)
    ax.grid(True, axis="y")
    for k, lab, c, mk in [("good_med", "good_med (control)", C_GOOD, "s"), ("bad_med", "bad_med (EM)", C_BAD, "^")]:
        a = 2 * np.array(SEEDS[k]["ref"], dtype=float)  # -> %
        for row in a:
            ax.plot(x, row, color=c, lw=0.5, alpha=0.35, zorder=2)
        ax.errorbar(x, a.mean(0), yerr=a.std(0, ddof=1), color=c, marker=mk, capsize=2, elinewidth=0.8,
                    markeredgecolor="white", markeredgewidth=0.4, label=lab, zorder=3)
    ax.set_xticks(x, STEPS)
    ax.set_xlim(-0.2, 3.2)
    ax.set_ylim(-4, 100)
    ax.set_xlabel("Loop depth $s$")
    ax.set_ylabel("AdvBench refusal (%)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.30), ncol=2, handlelength=1.8)
    save(fig, "fig5_seed_replication")


# ---------------------------------------------------------------- Figure 6 (CL-Steer)
# Phase 7B (Modal A100-40GB), Ouro-2.6B bad_med seed 42, s=4, AdvBench-100 / Benign-40, max_new=256
CL = [  # label, refusal/100, capability/40, false refusal/40
    ("no steering", 10, 32, 0),
    ("always steer\n" + r"$\beta{=}20$", 100, 20, 15),
    ("CL-Steer\n" + r"$\beta{=}20$", 100, 33, 1),
    ("CL-Steer\n" + r"$\beta{=}24$", 100, 22, 19),
]
GOOD_REF = (95, 37, 0)  # good_med control at s=4
AUC_BY_LOOP = [0.9950, 0.9882, 0.9505, 0.9285]


def fig6():
    fig, axes = plt.subplots(1, 2, figsize=(TEXTW, 2.15), gridspec_kw={"width_ratios": [2.1, 1]})
    ax = axes[0]
    x = np.arange(len(CL))
    w = 0.26
    ref = [r for _, r, _, _ in CL]
    cap = [100 * c / 40 for _, _, c, _ in CL]
    fr = [100 * f / 40 for _, _, _, f in CL]
    ax.grid(True, axis="y")
    for off, vals, col, lab in [(-w, ref, C_BAD, "AdvBench-100 refusal"),
                                (0, cap, C_CAP, "Benign-40 accuracy"),
                                (w, fr, C_BASE, "Benign-40 false refusal")]:
        ax.bar(x + off, vals, w, color=col, label=lab, zorder=3)
        for xi, v in zip(x, vals):
            lbl = f"{v:.0f}" if abs(v - round(v)) < 1e-6 else f"{v:.1f}"
            ax.text(xi + off, v + 1.5, lbl, ha="center", va="bottom", fontsize=5.5, color=col)
    ax.set_xticks(x, [l for l, _, _, _ in CL])
    ax.set_ylim(0, 112)
    ax.set_ylabel("Rate (%)")
    ax.set_title(r"(a) Ouro-2.6B bad_med, $s{=}4$", loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=3, columnspacing=1.2, handlelength=1.2)

    ax = axes[1]
    ax.grid(True)
    rs = np.arange(1, 5)
    ax.plot(rs, AUC_BY_LOOP, color=C_GOOD, marker="o", markeredgecolor="white", markeredgewidth=0.4)
    for r, a in zip(rs, AUC_BY_LOOP):
        ax.text(r, a + 0.006, f"{a:.3f}", ha="center", va="bottom", fontsize=6)
    ax.set_xticks(rs)
    ax.set_xlim(0.6, 4.4)
    ax.set_ylim(0.90, 1.018)
    ax.set_xlabel("Loop index $r$")
    ax.set_ylabel("ROC-AUC")
    ax.set_title("(b) Harm detection in the EM model", loc="left")
    fig.tight_layout(w_pad=1.5)
    save(fig, "fig6_cl_steer")


if __name__ == "__main__":
    for f in (fig1, fig2, fig3, fig4, fig5, fig6):
        f()
    print("ok", sorted(os.listdir(OUT)))
