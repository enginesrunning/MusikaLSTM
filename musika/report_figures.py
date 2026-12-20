import json
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator
from music21 import converter

from musika import data, evaluate, export, plots  # plots: same figure style and colours as the training figures
from musika.scores import chord_name

# Focused figures for the "Experimental Software and Results" document: one figure per experimental question,
# each showing only the runs that answer it. Everything is read from outputs/ (training logs, generated pieces)
# and the token cache, so the figures can be rebuilt at any time:
#   python -m musika.report_figures
OUT = plots.RESULTS / "report"
COLORS = ["#257de0", "#f47230", "#2ca02c", "#9467bd", "#8c564b", "#d62728"]

# the runs of each experiment, with the short label used in the legend
GROUPS = {
    "exp_encoding": [("baseline", "scalar input (baseline)"), ("embedding", "embedding 64")],
    "exp_overfitting": [("embedding", "embedding (3 × 512)"), ("emb-dropout50", "dropout 0.5"),
                        ("emb-small", "small (2 × 256)"), ("emb-layernorm", "layer norm (3 × 512)"),
                        ("emb-small-layernorm", "small + layer norm")],
    "exp_data": [("emb-small", "original keys, window 100"), ("emb-small-seq32", "original keys, window 32"),
                 ("emb-small-transpose", "12 keys, window 100"), ("emb-small-transpose-seq32", "12 keys, window 32")],
    "exp_retuning": [("emb-small-transpose-seq32-e32", "embedding 32"),
                     ("emb-small-transpose-seq32", "embedding 64"),
                     ("emb-small-transpose-seq32-e128", "embedding 128"),
                     ("emb-transpose-seq32", "big network 3 × 512, embedding 64")],
}



def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}")
    plt.close(fig)



# validation accuracy (left) and validation loss (right) per epoch for the runs of one experiment;
# a dot marks each run's best epoch (lowest validation loss), the model that early stopping kept
def plot_group(name, runs, title):
    fig, (ax_acc, ax_loss) = plt.subplots(1, 2, figsize=(10, 3.6))
    for (run, label), color in zip(runs, COLORS):
        log = plots.read_log(run)
        epochs = range(1, len(log["val_loss"]) + 1)
        best = int(np.argmin(log["val_loss"]))
        ax_acc.plot(epochs, [100 * a for a in log["val_accuracy"]], color=color, lw=1.5, label=label)
        ax_acc.plot(best + 1, 100 * log["val_accuracy"][best], "o", color=color, ms=5)
        ax_loss.plot(epochs, log["val_loss"], color=color, lw=1.5, label=label)
        ax_loss.plot(best + 1, log["val_loss"][best], "o", color=color, ms=5)
    for ax in (ax_acc, ax_loss):
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))  # epochs are whole numbers
    ax_acc.set(xlabel="Epoch", ylabel="Validation accuracy (%)", title="Validation accuracy (higher is better)")
    ax_loss.set(xlabel="Epoch", ylabel="Validation loss", title="Validation loss (lower is better)")
    ax_loss.set_ylim(top=min(ax_loss.get_ylim()[1], 4.8))  # keep the interesting range readable
    ax_acc.legend(fontsize=8)
    fig.suptitle(title, fontweight="bold")
    fig.tight_layout()
    save(fig, name)



# batch normalisation: training accuracy keeps rising while validation accuracy stays at about 0 %
def plot_batchnorm():
    fig, ax = plt.subplots(figsize=(7, 3.4))
    for (run, label), color in zip([("baseline-batchnorm", "scalar input + batch norm"),
                                    ("emb-batchnorm", "embedding + batch norm")], COLORS):
        log = plots.read_log(run)
        epochs = range(1, len(log["accuracy"]) + 1)
        ax.plot(epochs, [100 * a for a in log["accuracy"]], color=color, lw=1.5, ls="--", label=f"{label}: training")
        ax.plot(epochs, [100 * a for a in log["val_accuracy"]], color=color, lw=1.5, label=f"{label}: validation")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set(xlabel="Epoch", ylabel="Accuracy (%)", title="Batch normalisation: the model learns, but fails on unseen data")
    ax.legend(fontsize=8)
    fig.tight_layout()
    save(fig, "exp_batchnorm")



# the dataset: chorale lengths against the two window sizes, and how common the most frequent chords are
def plot_dataset(split):
    tokens = data.load_tokens()
    lengths = [len(t) for t in tokens.values()]
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.hist(lengths, bins=range(0, 400, 10), color=plots.TRAIN_COLOR)
    for w, color in ((32, "#2ca02c"), (100, plots.VAL_COLOR)):
        ax.axvline(w, color=color, ls="--", lw=1.4, label=f"window of {w} chords")
    ax.axvline(np.median(lengths), color="#333333", lw=1, label=f"median chorale length ({int(np.median(lengths))})")
    ax.set(xlabel="Chorale length (chord tokens)", ylabel="Number of chorales",
           title="Chorale lengths compared with the input window")
    ax.legend(fontsize=8)
    fig.tight_layout()
    save(fig, "data_chorale_lengths")

    counts = Counter(t for i in split["train"] for t in tokens[i])
    total = sum(counts.values())
    top = counts.most_common(20)
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.bar(range(20), [100 * n / total for _, n in top], color=plots.TRAIN_COLOR)
    ax.set_xticks(range(20), [chord_name(t) for t, _ in top], rotation=45, ha="right")
    ax.set(ylabel="Share of training tokens (%)", title="The 20 most common chords (training chorales)")
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    save(fig, "data_chord_frequency")



# test accuracy of every run, sorted: the path from the baseline to the final model and the ceiling at ~29 %
def plot_all_runs(scores):
    rows = sorted(scores, key=lambda r: r["top1"])
    fig, ax = plt.subplots(figsize=(7, 4.6))
    y = np.arange(len(rows))
    ax.barh(y, [r["top5"] for r in rows], color="#cfe0f7", label="top-5")
    ax.barh(y, [r["top3"] for r in rows], color="#8fb8ec", label="top-3")
    ax.barh(y, [r["top1"] for r in rows], color=plots.TRAIN_COLOR, label="top-1 (exact chord)")
    for i, r in enumerate(rows):
        ax.text(r["top1"] + 0.4, i, f"{r['top1']:.1f}", va="center", fontsize=7, color="white" if r["top1"] > 8 else "black")
    ax.axvline(7.0, color="#666666", ls="--", lw=1, label="always the most common chord (top-1)")
    ax.set_yticks(y, [r["run"] for r in rows], fontsize=8)
    ax.set(xlabel="Test accuracy (%)", title="Test accuracy of every run (40 unseen chorales)")
    ax.grid(axis="y", visible=False)
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    save(fig, "test_all_runs")



# temperature: the four music measures against temperature for several models, real Bach shaded
def plot_temperature(runs):
    keys = [("distinct_chords", "Different chords (of 200)"), ("top3_share_%", "Share of the 3 most common chords (%)"),
            ("repeated_4chord_patterns_%", "Repeated 4-chord patterns (%)"), ("bach_moves_%", "Bach-like chord moves (%)")]
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.2))
    axes = axes.flatten()
    positions = {"argmax": 0, 0.5: 1, 1.0: 2, 1.5: 3}
    for (run, label), color in zip(runs, COLORS):
        rows = [r for r in evaluate.evaluate(run) if r["temperature"] in positions]
        reference = [r for r in evaluate.evaluate(run) if r["temperature"] == "–"][0]
        for ax, (key, title) in zip(axes, keys):
            ax.plot([positions[r["temperature"]] for r in rows], [r[key] for r in rows], "o-", color=color, lw=1.4, ms=4, label=label)
    # the Bach reference is the same for every run (the same test chorales): read it from the last run
    for ax, (key, title) in zip(axes, keys):
        mean, low_high = reference[key].split(" (")
        low, high = low_high.rstrip(")").split("–")
        ax.axhspan(float(low), float(high), color="#bbbbbb", alpha=0.35, lw=0)
        ax.axhline(float(mean), color="#777777", lw=1, ls="--")
        ax.set_xticks(range(4), ["argmax", "0.5", "1.0", "1.5"])
        ax.set(xlabel="Temperature", title=title)
        ax.title.set_fontsize(10)
    axes[0].legend(fontsize=8)
    fig.suptitle("Generated music against temperature (200 chords, seed 7)\ngrey band = real Bach (10–90 % range), dashed line = its mean",
                 fontweight="bold")
    fig.tight_layout()
    save(fig, "generation_temperature")



# playback: the same 32 generated chords as block chords, as voiced chords, and as voiced, human-like playback
def plot_playback(piece):
    meta = json.loads(piece.read_text())
    tokens = meta["generated"][:32]
    versions = [("Block chords, strict timing", dict(style="block", humanize=False)),
                ("Four voices, strict timing", dict(style="voiced", humanize=False)),
                ("Four voices, human-like timing", dict(style="voiced", humanize=True))]
    fig, axes = plt.subplots(3, 1, figsize=(10, 7.5), sharey=True)
    voice_colors = ["#d62728", "#2ca02c", "#257de0", "#9467bd"]  # soprano, alto, tenor, bass
    for ax, (title, options) in zip(axes, versions):
        path = OUT / "_playback.mid"
        OUT.mkdir(parents=True, exist_ok=True)
        export.write_midi(tokens, path, seed=meta["seed"], **options)
        score = converter.parse(str(path))
        for k, part in enumerate(score.parts):
            for n in part.flatten().notes:
                for p in n.pitches:
                    ax.barh(p.midi, float(n.quarterLength) * 0.95, left=float(n.offset), height=0.8,
                            color=voice_colors[k % 4] if options["style"] == "voiced" else plots.TRAIN_COLOR)
        ax.set(title=title, ylabel="MIDI pitch")
        ax.title.set_fontsize(9)
        path.unlink()
    axes[-1].set_xlabel("Time (quarter notes; the human-like version also varies the tempo)")
    fig.tight_layout()
    save(fig, "export_playback")



if __name__ == "__main__":
    split = json.loads((plots.OUTPUTS / "baseline" / "split.json").read_text())
    plot_dataset(split)
    plot_batchnorm()
    plot_group("exp_encoding", GROUPS["exp_encoding"], "Input encoding: one scalar per chord vs a learned embedding")
    plot_group("exp_overfitting", GROUPS["exp_overfitting"], "Fighting overfitting (all with embedding 64)")
    plot_group("exp_data", GROUPS["exp_data"], "More data and a shorter window (small network, embedding 64)")
    plot_group("exp_retuning", GROUPS["exp_retuning"], "Re-tuning on 12-key data (window 32)")
    scores = []
    with open(plots.RESULTS / "test_scores.csv") as f:
        import csv
        for r in csv.DictReader(f):
            if r["run"] != "always most common chord":
                scores.append({"run": r["run"], "top1": float(r["top1_%"]), "top3": float(r["top3_%"]), "top5": float(r["top5_%"])})
    plot_all_runs(scores)
    plot_temperature([("baseline", "baseline"), ("embedding", "embedding"), ("emb-small", "emb-small"),
                      ("emb-small-transpose-seq32", "12 keys, window 32")])
    plot_playback(plots.OUTPUTS / "emb-small-transpose-seq32-e128" / "generated" / "T1.0_seed42.json")
    print(f"Saved the report figures to {OUT}")
