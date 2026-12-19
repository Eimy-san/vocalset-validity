import json
import textwrap
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 7.5,
        "axes.linewidth": 0.6,
        "pdf.fonttype": 42,
    }
)

C_HC = "#8a8a8a"
C_MERT = "#0d7680"
C_BOX = "#eef3f4"
C_EDGE = "#0d7680"

# ---------------- Figure 1: study pipeline ----------------
fig, ax = plt.subplots(figsize=(6.5, 3.4))
ax.set_xlim(0, 100)
ax.set_ylim(0, 46)
ax.set_position([0.005, 0.005, 0.99, 0.99])
ax.axis("off")

stages = [
    (
        "Corpus and\nforensic audit",
        [
            "Annotated-VocalSet: frame-level F0 and amplitude annotations",
            "Factorial design: 20 singers x 4 sung contexts x 17 techniques",
            "Audit: 5 files relabeled (sow_forte to slow_forte, singer m8)",
            "2,688 recordings; 2,687 complete for analysis",
        ],
    ),
    (
        "Acoustic\nrepresentations",
        [
            "HC34: 21 F0/amplitude + 13 spectral measurements (34-d)",
            "wav2vec 2.0 (16 kHz, frozen): mean 768-d; stats 2304-d",
            "MERT-v1-95M (24 kHz, frozen): stats 2304-d",
            "CNN from scratch: 128-band log-mel spectrograms",
        ],
    ),
    (
        "Heads and\nevaluation protocols",
        [
            "LogReg, MLP, RF (+ linear SVM on HC34); scaler in-fold",
            "Primary: singer-grouped 5-fold CV",
            "Official 15/5 singer split (bootstrap CIs)",
            "60 random 5-singer splits; 5 seeds; 200 permutations",
        ],
    ),
    (
        "Validity\nanalyses",
        [
            "Technique vs singer decodability (technique-grouped folds)",
            "Per-class recall + exact Clopper-Pearson CIs",
            "Confusion taxonomy across representations",
            "Voicing hypothesis (Spearman); sex-predictability probe",
        ],
    ),
]

x0, w, gap = 1.0, 22.0, 2.7
for i, (title, items) in enumerate(stages):
    x = x0 + i * (w + gap)
    ax.add_patch(
        FancyBboxPatch(
            (x, 1.0), w, 44.0, boxstyle="round,pad=0.4", fc=C_BOX, ec=C_EDGE, lw=1.0
        )
    )
    ax.text(
        x + w / 2,
        41.6,
        title,
        ha="center",
        va="top",
        fontsize=7.6,
        fontweight="bold",
        color="#0d7680",
    )
    y = 34.5
    for it in items:
        lines = textwrap.wrap(it, width=24)
        for ln in lines:
            ax.text(x + 1.2, y, ln, ha="left", va="top", fontsize=5.9, color="#222222")
            y -= 2.15
        y -= 2.35
    if i < 3:
        ax.add_patch(
            FancyArrowPatch(
                (x + w + 0.45, 23),
                (x + w + gap - 0.45, 23),
                arrowstyle="-|>",
                mutation_scale=10,
                lw=1.2,
                color="#0d7680",
            )
        )
fig.savefig("figures/fig1_pipeline.pdf", bbox_inches="tight")
fig.savefig("figures/fig1_pipeline.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# ---------------- Figure 2: protocol robustness ----------------
d = json.load(open("splits60_export.json"))
hc = np.array(d["hc_uars"])
me = np.array(d["mert_uars"])
delta = me - hc

fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.9), gridspec_kw={"width_ratios": [1, 1]})
axa, axb = axes

lims = [0.45, 0.82]
axa.plot(lims, lims, ls="--", lw=0.8, color="#555555", zorder=1)
axa.scatter(
    hc, me, s=22, color=C_MERT, alpha=0.85, edgecolor="white", linewidth=0.4, zorder=3
)
r = np.corrcoef(hc, me)[0, 1]
axa.set_xlim(lims)
axa.set_ylim(lims)
axa.set_xlabel("HC34 per-split UAR", fontsize=8)
axa.set_ylabel("MERT stats per-split UAR", fontsize=8)
axa.set_title("(a) 60 random five-singer test splits", fontsize=8.5)
axa.text(
    0.03,
    0.97,
    f"Pearson $r = {r:.2f}$",
    transform=axa.transAxes,
    fontsize=7.0,
    va="top",
    ha="left",
)
axa.text(
    0.97,
    0.03,
    "all 60 splits above identity\n(MERT $>$ HC34 on every split)",
    transform=axa.transAxes,
    fontsize=7.0,
    va="bottom",
    ha="right",
    bbox=dict(boxstyle="round,pad=0.35", fc="#f3f7f8", ec="#c9d6d8", lw=0.6),
)
for s in ("top", "right"):
    axa.spines[s].set_visible(False)

axb.hist(delta, bins=12, color=C_MERT, alpha=0.75, edgecolor="white", lw=0.5)
axb.axvline(delta.mean(), color="#222222", lw=1.0)
axb.axvline(0.0, color="#888888", lw=0.8, ls="--")

axb.set_xlabel("$\\Delta$ UAR (MERT $-$ HC34) per split", fontsize=8)
axb.set_ylabel("number of splits", fontsize=8)
axb.set_title("(b) Distribution of the paired difference", fontsize=8.5)
axb.text(
    0.03,
    0.97,
    f"mean $= +{delta.mean():.3f}$, $SD = {delta.std():.3f}$\nrange $[{delta.min():+.3f},\\,{delta.max():+.3f}]$\n57/60 splits $> +0.05$",
    transform=axb.transAxes,
    fontsize=7.0,
    va="top",
    bbox=dict(boxstyle="round,pad=0.35", fc="#f3f7f8", ec="#c9d6d8", lw=0.6),
)
for s in ("top", "right"):
    axb.spines[s].set_visible(False)

fig.tight_layout(w_pad=2.0)
fig.savefig("figures/fig2_protocol.pdf", bbox_inches="tight")
fig.savefig("figures/fig2_protocol.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# ---------------- Figure 3: per-class dumbbell ----------------
sr = json.load(open("stability_results.json"))
sf = json.load(open("stability_fix_results.json"))
hc_pc = sr["pooled_cv_perclass"]["HC34"]["per_class"]
me_pc = sf["pooled_cv_perclass_MERT"]["per_class"]
classes = sorted(hc_pc.keys(), key=lambda c: hc_pc[c]["recall"], reverse=True)

fig, ax = plt.subplots(figsize=(6.5, 4.6))
ypos = np.arange(len(classes))[::-1]
for y, c in zip(ypos, classes):
    h = hc_pc[c]
    m = me_pc[c]
    ax.plot([h["recall"], m["recall"]], [y, y], color="#c9d6d8", lw=2.2, zorder=1)
    ax.errorbar(
        h["recall"],
        y,
        xerr=[[h["recall"] - h["ci_lo"]], [h["ci_hi"] - h["recall"]]],
        fmt="o",
        ms=4.2,
        color=C_HC,
        ecolor=C_HC,
        elinewidth=0.9,
        capsize=0,
        zorder=3,
    )
    ax.errorbar(
        m["recall"],
        y,
        xerr=[[m["recall"] - m["ci_lo"]], [m["ci_hi"] - m["recall"]]],
        fmt="o",
        ms=4.2,
        color=C_MERT,
        ecolor=C_MERT,
        elinewidth=0.9,
        capsize=0,
        zorder=4,
    )

ax.set_yticks(ypos)
ax.set_yticklabels(
    [f"{c.replace('_', ' ')}  (n={hc_pc[c]['n']})" for c in classes], fontsize=7.2
)
ax.set_xlim(0.0, 1.06)
ax.set_ylim(-0.9, len(classes) - 0.1)
ax.set_xlabel(
    "per-class recall (pooled CV folds, exact 95% Clopper-Pearson CI)", fontsize=8
)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.scatter([], [], color=C_HC, s=26, label="HC34")
ax.scatter([], [], color=C_MERT, s=26, label="MERT stats")
ax.legend(loc="lower right", frameon=False, fontsize=7.5)
fig.tight_layout()
fig.savefig("figures/fig3_perclass.pdf", bbox_inches="tight")
fig.savefig("figures/fig3_perclass.png", dpi=300, bbox_inches="tight")
plt.close(fig)
print("figures regenerated")

# ---------------- Figure: technique vs singer information (dumbbell) ----------------
fm = json.load(open("formal_matrix_results.json"))
sets = [
    ("HC34", "HC34"),
    ("wav2vec 2.0 stats", "SSLstats2304"),
    ("MERT stats", "MERTstats2304"),
]
C_TECH = "#123b4a"
C_SING = "#0d7680"

fig, ax = plt.subplots(figsize=(5.4, 2.9))
ys = [2, 1, 0]
for (label, key), y in zip(sets, ys):
    t = fm[f"tech_{key}_logreg"]["mean_uar"]
    s = fm[f"singerid_{key}_logreg"]["mean_uar"]
    ax.plot([t, s], [y, y], "-", lw=2.2, color="#c9d4d8", zorder=1)
    ax.scatter([t], [y], s=52, color=C_TECH, zorder=3, clip_on=False)
    ax.scatter(
        [s],
        [y],
        s=52,
        facecolor="white",
        edgecolor=C_SING,
        linewidth=1.6,
        zorder=3,
        clip_on=False,
    )
    ax.annotate(
        f"{t:.3f}",
        (t, y),
        textcoords="offset points",
        xytext=(0, 8),
        ha="center",
        fontsize=6.8,
        color=C_TECH,
    )
    ax.annotate(
        f"{s:.3f}",
        (s, y),
        textcoords="offset points",
        xytext=(0, 8),
        ha="center",
        fontsize=6.8,
        color=C_SING,
    )

ax.set_yticks(ys)
ax.set_yticklabels([l for l, _ in sets], fontsize=7.5)
ax.get_yticklabels()[2].set_fontweight("bold")
ax.set_xlim(0.40, 0.92)
ax.set_ylim(-0.6, 2.6)
ax.set_xlabel("Unweighted average recall (UAR)", fontsize=7.5)
ax.spines[["top", "right", "left"]].set_visible(False)
ax.tick_params(axis="y", length=0)
ax.grid(True, axis="x", lw=0.3, color="#dddddd")
ax.set_axisbelow(True)

h1 = plt.Line2D(
    [],
    [],
    marker="o",
    ls="",
    color=C_TECH,
    markersize=6,
    label="Technique UAR (singer-grouped CV)",
)
h2 = plt.Line2D(
    [],
    [],
    marker="o",
    ls="",
    markerfacecolor="white",
    markeredgecolor=C_SING,
    markersize=6,
    label="Singer-ID UAR (technique-grouped CV)",
)
ax.legend(
    handles=[h1, h2],
    loc="lower right",
    fontsize=6.8,
    frameon=True,
    framealpha=0.95,
    edgecolor="#cccccc",
)

fig.tight_layout()
fig.savefig("figures/fig4_info.pdf", bbox_inches="tight")
fig.savefig("figures/fig4_info.png", dpi=300, bbox_inches="tight")
print("fig4_info dumbbell saved")
