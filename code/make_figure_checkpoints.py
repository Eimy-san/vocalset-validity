#!/usr/bin/env python3
"""Figure 5: multi-checkpoint domain contrast (VocalSet) + GTSinger external results."""

import json, os
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MC = json.load(open(f"{ROOT}/data/results/multi_checkpoint_results.json"))
GT = json.load(open(f"{ROOT}/data/results/gtsinger_results.json"))

ORDER = [
    ("HC34", "Handcrafted (34-d)", "HC"),
    ("SSLstats2304_w2v2base", "wav2vec 2.0 Base", "speech"),
    ("w2v2-large-xlsr53", "wav2vec 2.0 Large (XLS-53)", "speech"),
    ("hubert-base", "HuBERT Base", "speech"),
    ("hubert-large", "HuBERT Large", "speech"),
    ("wavlm-base", "WavLM Base", "speech"),
    ("wavlm-base-plus", "WavLM Base+", "speech"),
    ("wavlm-large", "WavLM Large", "speech"),
    ("MERTstats2304_v1-95m", "MERT-v1-95M", "music"),
    ("mert-v1-330m", "MERT-v1-330M", "music"),
]
COLOR = {"HC": "#555555", "speech": "#4C72B0", "music": "#C44E52"}

# ---- panel (a): VocalSet multi-checkpoint ----
plt.rcParams.update({"font.size": 11})
fig, axes = plt.subplots(2, 1, figsize=(10.2, 9.0))
ax = axes[0]
ys = []
for i, (key, label, dom) in enumerate(reversed(ORDER)):
    if key not in MC.get("checkpoints", []):
        continue
    lr = MC[f"cv_{key}_logreg"]["mean_uar"]
    ml = MC[f"cv_{key}_mlp"]["mean_uar"]
    y = i
    ys.append(y)
    ax.plot([lr, ml], [y, y], color=COLOR[dom], lw=1.0, alpha=0.5, zorder=1)
    ax.scatter([lr], [y], s=42, color=COLOR[dom], marker="o", zorder=3, label=None)
    ax.scatter([ml], [y], s=42, color=COLOR[dom], marker="s", zorder=3)
ax.set_yticks(ys)
ax.set_yticklabels(
    [lbl for key, lbl, dom in reversed(ORDER) if key in MC.get("checkpoints", [])]
)
ax.axvline(MC["cv_HC34_logreg"]["mean_uar"], color="#555555", lw=0.9, ls=":")
ax.set_xlim(0.45, 0.78)
ax.set_xlabel("UAR (17 classes, singer-grouped CV)")
ax.set_title("(a) VocalSet: checkpoint grid", fontsize=12)
from matplotlib.lines import Line2D

handles = [
    Line2D([], [], color=COLOR["HC"], marker="o", ls="none", label="handcrafted"),
    Line2D([], [], color=COLOR["speech"], marker="o", ls="none", label="speech domain"),
    Line2D([], [], color=COLOR["music"], marker="o", ls="none", label="music domain"),
    Line2D([], [], color="0.4", marker="o", ls="none", label="logreg"),
    Line2D([], [], color="0.4", marker="s", ls="none", label="MLP"),
]
ax.legend(handles=handles, loc="lower right", fontsize=9, frameon=False)

# ---- panel (b): GTSinger detection ----
ax = axes[1]
GT_KEY = {
    "SSLstats2304_w2v2base": "w2v2-base",
    "MERTstats2304_v1-95m": "mert-v1-95m",
}
gt_keys_full = [GT_KEY.get(k, k) for k, _, _ in ORDER]
gt_order = [gk for gk in gt_keys_full if gk in GT.get("checkpoints", [])]
labels_b = [
    lbl
    for (key, lbl, _), gk in zip(ORDER, gt_keys_full)
    if gk in GT.get("checkpoints", [])
]
doms_b = [
    dom
    for (key, _, dom), gk in zip(ORDER, gt_keys_full)
    if gk in GT.get("checkpoints", [])
]
w = 0.38
idx = range(len(gt_order))
from matplotlib.patches import Patch

for j, (task, off) in enumerate([("Breathy", -w / 2), ("Vibrato", w / 2)]):
    vals = [GT[k][task]["cv_logreg"]["mean_uar"] for k in gt_order]
    ax.barh(
        [i + off for i in idx],
        vals,
        height=w * 0.92,
        color=[COLOR[d] for d in doms_b],
        alpha=0.35 + 0.4 * j,
        edgecolor="0.3",
        linewidth=0.4,
    )
    tr_e = [
        GT[k][task].get("xlang_eu2as_logreg", {}).get("uar", None) for k in gt_order
    ]
    tr_a = [
        GT[k][task].get("xlang_as2eu_logreg", {}).get("uar", None) for k in gt_order
    ]
    for i, k in enumerate(gt_order):
        if tr_e[i] is not None:
            ax.plot(
                tr_e[i],
                i + off,
                marker="o",
                ms=4.5,
                mfc="none",
                mec="0.2",
                mew=0.9,
                linestyle="none",
            )
        if tr_a[i] is not None:
            ax.plot(
                tr_a[i],
                i + off,
                marker="o",
                ms=4.5,
                color="0.2",
                mec="0.2",
                mew=0.4,
                linestyle="none",
            )
ax.set_yticks(list(idx))
ax.set_yticklabels(labels_b, fontsize=9)
ax.axvline(0.5, color="0.7", lw=0.8, ls="--")
ax.set_xlim(0.45, 1.0)
ax.set_xlabel("UAR (binary detection, singer-grouped CV)")
ax.set_title("(b) GTSinger: instructed-technique vs. control", fontsize=12)
handles_b = [
    Patch(facecolor=COLOR["speech"], edgecolor="0.3", label="speech-domain checkpoint"),
    Patch(facecolor=COLOR["music"], edgecolor="0.3", label="music-domain checkpoint"),
    Patch(facecolor="0.6", alpha=0.35, edgecolor="0.3", label="breathy (lighter bars)"),
    Patch(facecolor="0.6", alpha=0.75, edgecolor="0.3", label="vibrato (darker bars)"),
    Line2D(
        [],
        [],
        marker="o",
        mfc="none",
        mec="0.2",
        mew=0.9,
        ls="none",
        color="0.2",
        label="EU singers $\\to$ AS singers",
    ),
    Line2D(
        [],
        [],
        marker="o",
        color="0.2",
        mec="0.2",
        mew=0.4,
        ls="none",
        label="AS singers $\\to$ EU singers",
    ),
]
ax.legend(
    handles=handles_b,
    loc="upper center",
    bbox_to_anchor=(0.5, -0.14),
    ncol=2,
    fontsize=9,
    frameon=False,
)

fig.tight_layout()
out = f"{ROOT}/paper/figures/fig5_checkpoints.pdf"
fig.savefig(out, bbox_inches="tight")
fig.savefig(out.replace(".pdf", ".png"), dpi=200, bbox_inches="tight")
print("saved", out)
