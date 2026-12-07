import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt

# Training logs are read from outputs/<run>/log.csv (written by musika.train).
# Figures and tables for the report are written to results/, which IS kept in Git,
# so every figure in the report can be traced back to the commit that produced it.
OUTPUTS = Path("outputs")
RESULTS = Path("results")

# One consistent look for every figure in the report.
TRAIN_COLOR = "#257de0"  # blue
VAL_COLOR = "#f47230"    # orange
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": "#dddddd",
    "grid.linewidth": 0.6,
    "legend.frameon": False,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


# Read one run's log.csv into {column name: list of numbers}.
def read_log(run):
    with open(OUTPUTS / run / "log.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    return {key: [float(row[key]) for row in rows] for key in rows[0]}


# The numbers that go into the results table for one run.
# The best epoch is the one with the lowest validation loss: that is the model early stopping kept.
# Epochs are counted from 1 here (Keras' log counts from 0, its screen output from 1).
def summarise(run, log):
    best = min(range(len(log["val_loss"])), key=lambda i: log["val_loss"][i])
    return {
        "run": run,
        "epochs_run": len(log["epoch"]),
        "best_epoch": int(log["epoch"][best]) + 1,
        "best_val_loss": round(log["val_loss"][best], 4),
        "val_accuracy_at_best": round(log["val_accuracy"][best], 4),
        "train_loss_at_best": round(log["loss"][best], 4),
        "train_accuracy_at_best": round(log["accuracy"][best], 4),
    }


# Upper limit for a loss axis. A single extreme spike (e.g. 7.9 when everything else is 3-5)
# would squash the rest of the curve, so the axis stops a little above the 98th percentile
# and the figure says how many points are off the scale. The data itself is not changed.
def loss_axis_top(values):
    ordered = sorted(values)
    top = ordered[int(0.98 * (len(ordered) - 1))] * 1.05
    return top, sum(v > top for v in values)


# Figure with two panels: loss and accuracy per epoch, training vs validation,
# with a dashed line at the best epoch. Saved as PNG (for viewing) and PDF (sharp in the report).
def plot_run(run, log, summary):
    epochs = [int(e) + 1 for e in log["epoch"]]
    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(9, 3.4))

    ax_loss.plot(epochs, log["loss"], color=TRAIN_COLOR, lw=1.6, label="training")
    ax_loss.plot(epochs, log["val_loss"], color=VAL_COLOR, lw=1.6, label="validation")
    top, off_scale = loss_axis_top(log["loss"] + log["val_loss"])
    ax_loss.set_ylim(min(log["loss"] + log["val_loss"]) * 0.95, top)
    ax_loss.set_title("Loss (lower is better)" + (f"  –  {off_scale} point(s) off scale" if off_scale else ""))
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Cross-entropy loss")

    ax_acc.plot(epochs, [a * 100 for a in log["accuracy"]], color=TRAIN_COLOR, lw=1.6, label="training")
    ax_acc.plot(epochs, [a * 100 for a in log["val_accuracy"]], color=VAL_COLOR, lw=1.6, label="validation")
    ax_acc.set_title("Accuracy (higher is better)")
    ax_acc.set_xlabel("Epoch")
    ax_acc.set_ylabel("Next-token accuracy (%)")

    for ax in (ax_loss, ax_acc):
        ax.axvline(summary["best_epoch"], color="#666666", ls="--", lw=1)
        ax.legend(loc="best")
    ax_acc.annotate(f"best epoch {summary['best_epoch']}", (summary["best_epoch"], ax_acc.get_ylim()[1]),
                    xytext=(4, -12), textcoords="offset points", fontsize=8, color="#666666")

    fig.suptitle(f"Training history – {run}", fontweight="bold")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(RESULTS / f"{run}_training.{ext}")
    return fig


# If several runs are given, one more figure compares their validation loss on the same axes.
def plot_comparison(logs):
    fig, ax = plt.subplots(figsize=(6, 3.4))
    all_values = []
    for run, log in logs.items():
        ax.plot([int(e) + 1 for e in log["epoch"]], log["val_loss"], lw=1.6, label=run)
        all_values += log["val_loss"]
    top, off_scale = loss_axis_top(all_values)
    ax.set_ylim(min(all_values) * 0.95, top)
    ax.set_title("Validation loss by run" + (f"  –  {off_scale} point(s) off scale" if off_scale else ""))
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-entropy loss")
    ax.legend(loc="best")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(RESULTS / f"comparison_val_loss.{ext}")
    return fig


# The results table, twice: CSV (for Excel or further analysis) and Markdown (to paste into the report).
def write_table(summaries):
    columns = list(summaries[0])
    with open(RESULTS / "summary.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(summaries)
    lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    lines += ["| " + " | ".join(str(s[c]) for c in columns) + " |" for s in summaries]
    (RESULTS / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


# Usage:
#   python -m musika.plots                       -> every run in outputs/
#   python -m musika.plots baseline              -> only these runs
#   python -m musika.plots baseline --no-show    -> save files without opening windows
if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    runs = args or sorted(p.parent.name for p in OUTPUTS.glob("*/log.csv"))
    RESULTS.mkdir(exist_ok=True)

    logs = {run: read_log(run) for run in runs}
    summaries = [summarise(run, log) for run, log in logs.items()]
    for summary in summaries:
        plot_run(summary["run"], logs[summary["run"]], summary)
    if len(logs) > 1:
        plot_comparison(logs)
    write_table(summaries)
    print(f"Saved figures and tables in {RESULTS.resolve()}")

    if "--no-show" not in sys.argv:
        plt.show()