"""Training of the final SMOLDER model for Appendix B (Fig. B1), three panels, full width.

Reads the per-epoch rows (not the per-step rows) of training_metrics.csv of
  results/experiments/final/causal_b_50ep_seed123       final model
  results/experiments/final/causal_b_aug_50ep_seed123   same, with random flips and rotations
and plots, without retraining anything:
  (a) training and validation loss (weighted binary cross-entropy of the main output, both
      from the *_bce columns so the two curves measure the same thing), epochs with the extra
      Dice loss shaded, the fire weight of the loss (pos_weight_now) on a second axis, and the
      learning rate (lr-AdamW, cosine 3e-4 to 0) in a small strip below
  (b) validation average precision, final run solid, flips and rotations dashed, the three
      averaged epochs marked, the base rate of fire (val_y_mean) dotted
  (c) validation average precision for new fire on its own scale

Writes supplement/fig_training_v2.png (300 dpi) and .pdf and supplement/fig_training_v2.csv.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from style_smolder import ACCENT, ACCENT2, FIG_BG, INK, MUTED, new_figure, style_axes

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "..", "results", "experiments", "final")
OUT = os.environ.get("FIG_OUT", os.path.join(HERE, "supplement"))
STEPS_PER_EPOCH = 250
WEIGHT = "#7B5EA7"          # fire weight of the loss
GREY = "#8C8C90"            # run with flips and rotations, learning rate
FS, FS_LAB, FS_TITLE = 7, 7.5, 8


def epochs(run):
    m = pd.read_csv(os.path.join(RUNS, run, "training_metrics.csv"))
    ep = m[m.val_ap.notna()].set_index("epoch")                     # one validation row per epoch
    tr = m[m.train_loss_epoch.notna()].set_index("epoch")           # one training row per epoch
    lr = m[m["lr-AdamW"].notna()].copy()
    lr["epoch"] = lr.step / STEPS_PER_EPOCH                         # lr at the first step of each epoch
    d = pd.DataFrame({"train_loss_bce": tr.train_loss_bce, "val_loss_bce": ep.val_loss_bce,
                      "dice_on": tr.train_loss_dice.notna().astype(int), "pos_weight": tr.pos_weight_now,
                      "val_ap": ep.val_ap, "val_ap_newfire": ep.val_ap_newfire, "base_rate": ep.val_y_mean})
    d["lr"] = lr.set_index("epoch")["lr-AdamW"].reindex(d.index).values
    return d


def averaged_epochs(run):
    txt = open(os.path.join(RUNS, run, "averaged_checkpoints.txt")).read()
    return sorted(int(p.split("best-epoch=")[1].split("-")[0]) for p in txt.strip().split(":") if "best-epoch=" in p)


F = epochs("causal_b_50ep_seed123")
A = epochs("causal_b_aug_50ep_seed123")
SWA = averaged_epochs("causal_b_50ep_seed123")
BASE = float(F.base_rate.iloc[0])
for d in (F, A):
    assert list(d.index) == list(range(50)), "expected one training and one validation row per epoch"
    assert not d[["train_loss_bce", "val_loss_bce", "pos_weight", "val_ap", "val_ap_newfire", "lr"]].isna().any().any()

fig = new_figure((17.7 / 2.54, 2.95))
gs = GridSpec(2, 3, figure=fig, height_ratios=[3.1, 1], width_ratios=[1.2, 1, 1], hspace=0.12, wspace=0.62,
              left=0.062, right=0.982, bottom=0.17, top=0.9)
axA = fig.add_subplot(gs[0, 0]); axL = fig.add_subplot(gs[1, 0], sharex=axA)
axB = fig.add_subplot(gs[:, 1]); axC = fig.add_subplot(gs[:, 2])
XLIM = (-1, 50.5)

# ---- (a) loss, fire weight, learning rate
axA.axvspan(-0.5, 2.5, color="#D9D9DE", alpha=0.9, lw=0, zorder=1)
axA.plot(F.index, F.train_loss_bce, "-", color=ACCENT, lw=1.5, zorder=4)
axA.plot(F.index, F.val_loss_bce, "--", color=INK, lw=1.3, zorder=4)
axA.set_ylim(0.6, 2.1)
axA.set_yticks([0.8, 1.2, 1.6, 2.0])
axA.set_ylabel("Loss (weighted BCE)", fontsize=FS_LAB, color=INK)
axW = axA.twinx()
axW.step(F.index, F.pos_weight, where="post", color=WEIGHT, lw=1.2, zorder=3)
axW.set_ylim(0, 125)
axW.set_yticks([0, 20, 50, 100])
axW.set_ylabel("Fire weight", fontsize=FS_LAB, color=WEIGHT)
axW.tick_params(axis="y", colors=WEIGHT, labelsize=FS, length=3)
axW.spines["right"].set_visible(True); axW.spines["right"].set_color(WEIGHT); axW.spines["right"].set_linewidth(0.9)
for s in ("top", "left", "bottom"):
    axW.spines[s].set_visible(False)
axW.set_facecolor("none")
handles = [Line2D([], [], color=ACCENT, lw=1.5, label="training loss"),
           Line2D([], [], color=INK, lw=1.3, ls="--", label="validation loss"),
           Line2D([], [], color=WEIGHT, lw=1.2, label="fire weight (right axis)"),
           Patch(facecolor="#D9D9DE", label="Dice loss also on")]
axA.legend(handles=handles, loc="upper right", fontsize=FS, frameon=True, facecolor=FIG_BG, edgecolor=MUTED,
           framealpha=0.95, borderpad=0.4, handlelength=1.6, labelspacing=0.3)
axL.plot(F.index, F.lr * 1e4, "-", color=GREY, lw=1.2)
axL.set_ylim(-0.4, 3.6); axL.set_yticks([0, 3])
axL.set_ylabel("LR\n$(\\times10^{-4})$", fontsize=FS_LAB, color=INK, labelpad=2)
axL.set_xlabel("Epoch", fontsize=FS_LAB, color=INK)
axA.tick_params(labelbottom=False)

# ---- (b) validation AP
axB.plot(A.index, A.val_ap, "--", color=GREY, lw=1.3, zorder=3)
axB.plot(F.index, F.val_ap, "-", color=ACCENT, lw=1.5, zorder=4)
axB.scatter(SWA, F.val_ap.loc[SWA], s=26, facecolor=ACCENT2, edgecolor=FIG_BG, linewidth=0.7, zorder=6)
axB.axhline(BASE, color=INK, ls=":", lw=1.1, zorder=5)
axB.text(49.5, BASE + 0.012, f"base rate {100 * BASE:.3f} %", ha="right", va="bottom", fontsize=FS, color=INK)
axB.set_ylim(0, 0.4); axB.set_yticks(np.arange(0, 0.41, 0.1))
axB.set_ylabel("Average precision", fontsize=FS_LAB, color=INK)
axB.legend(handles=[Line2D([], [], color=ACCENT, lw=1.5, label="final model"),
                    Line2D([], [], color=GREY, lw=1.3, ls="--", label="with flips, rotations"),
                    Line2D([], [], color=ACCENT2, marker="o", ls="", ms=4.5, mec=FIG_BG, mew=0.6,
                           label="averaged: " + ", ".join(map(str, SWA)))],
           loc="lower right", bbox_to_anchor=(1.0, 0.1), fontsize=FS, frameon=True, facecolor=FIG_BG,
           edgecolor=MUTED, framealpha=0.95, borderpad=0.4, handlelength=1.6, labelspacing=0.3)

# ---- (c) validation AP for new fire
axC.plot(A.index, A.val_ap_newfire, "--", color=GREY, lw=1.3, zorder=3)
axC.plot(F.index, F.val_ap_newfire, "-", color=ACCENT, lw=1.5, zorder=4)
axC.axhline(0.006, color=INK, ls=":", lw=1.0, zorder=5)
axC.text(0, 0.006 + 0.00012, "0.006", ha="left", va="bottom", fontsize=FS, color=INK)
axC.set_ylim(0, 0.0072); axC.set_yticks(np.arange(0, 0.0071, 0.002))
axC.set_yticklabels(["0", "0.002", "0.004", "0.006"])
axC.set_ylabel("Average precision", fontsize=FS_LAB, color=INK)

for ax, t in ((axA, "(a) Loss"), (axB, "(b) Average precision"), (axC, "(c) New fire")):
    ax.set_title(t, fontsize=FS_TITLE, fontweight="bold", color=INK, loc="left", pad=4)
for ax in (axA, axL, axB, axC):
    ax.set_xlim(*XLIM)
    ax.set_xticks([0, 10, 20, 30, 40, 50] if ax is not axA else [0, 10, 20, 30, 40, 50])
    style_axes(ax)
    ax.tick_params(labelsize=FS, length=3)
    ax.set_axisbelow(True)
for ax in (axB, axC):
    ax.set_xlabel("Epoch", fontsize=FS_LAB, color=INK)
axA.tick_params(labelbottom=False)
axA.spines["bottom"].set_visible(True)

os.makedirs(OUT, exist_ok=True)
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(OUT, f"fig_training_v2.{ext}"), dpi=300, facecolor=FIG_BG)

# plotted values
tab = F.add_prefix("final_").join(A[["val_ap", "val_ap_newfire", "train_loss_bce", "val_loss_bce"]].add_prefix("flips_"))
tab["averaged_into_final_model"] = [int(e in SWA) for e in tab.index]
tab.index.name = "epoch"
tab.to_csv(os.path.join(OUT, "fig_training_v2.csv"), float_format="%.8g")
NUM = dict(
    base_rate_val_y_mean=BASE, averaged_epochs_final=SWA, averaged_epochs_flips=averaged_epochs("causal_b_aug_50ep_seed123"),
    final=dict(val_ap_best=float(F.val_ap.max()), val_ap_best_epoch=int(F.val_ap.idxmax()),
               val_ap_averaged_epochs={int(e): float(F.val_ap.loc[e]) for e in SWA}, val_ap_last_epoch=float(F.val_ap.iloc[-1]),
               val_ap_over_base_rate_best=float(F.val_ap.max() / BASE), val_ap_newfire_max=float(F.val_ap_newfire.max()),
               val_ap_newfire_max_epoch=int(F.val_ap_newfire.idxmax()), val_loss_bce_epoch0=float(F.val_loss_bce.iloc[0]),
               val_loss_bce_epoch8=float(F.val_loss_bce.iloc[8]), val_loss_bce_last=float(F.val_loss_bce.iloc[-1]),
               train_loss_bce_epoch0=float(F.train_loss_bce.iloc[0]), train_loss_bce_epoch8=float(F.train_loss_bce.iloc[8]),
               train_loss_bce_last=float(F.train_loss_bce.iloc[-1]), pos_weight_epoch0=float(F.pos_weight.iloc[0]),
               pos_weight_epoch8=float(F.pos_weight.iloc[8]), pos_weight_last=float(F.pos_weight.iloc[-1]),
               dice_epochs=[int(e) for e in F.index[F.dice_on == 1]], lr_epoch0=float(F.lr.iloc[0]), lr_last=float(F.lr.iloc[-1])),
    flips=dict(val_ap_best=float(A.val_ap.max()), val_ap_best_epoch=int(A.val_ap.idxmax()), val_ap_last_epoch=float(A.val_ap.iloc[-1]),
               val_ap_newfire_max=float(A.val_ap_newfire.max()), val_ap_newfire_max_epoch=int(A.val_ap_newfire.idxmax())),
    validation_patches=1024)
json.dump(NUM, open(os.path.join(RUNS, "causal_b_50ep_seed123", "training_figure_numbers.json"), "w"), indent=1)
print("wrote fig_training_v2.png/.pdf/.csv, averaged epochs", SWA, "base rate", BASE,
      "max new-fire AP final / flips", F.val_ap_newfire.max(), A.val_ap_newfire.max())
