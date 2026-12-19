import csv
import json
import sys
from collections import Counter
from pathlib import Path

import keras
import matplotlib.pyplot as plt
import numpy as np
from music21 import chord

from musika import data, plots  # plots: the same figure style and results/ folder as the training figures

# short chord names for the figures, e.g. "D", "Em", "A7"
SUFFIX = {"major triad": "", "minor triad": "m", "diminished triad": "dim", "augmented triad": "+",
          "dominant seventh chord": "7", "minor seventh chord": "m7", "major seventh chord": "maj7",
          "half-diminished seventh chord": "ø7", "diminished seventh chord": "dim7"}



def chord_name(token):
    if "." not in token and not token.isdigit():
        return token  # a single note, like "E4"
    c = chord.Chord([int(p) for p in token.split(".")])
    root = c.root().name.replace("-", "b")
    return root + SUFFIX[c.commonName] if c.commonName in SUFFIX else token



# load a trained run and build its TEST examples, with the same input type it was trained with
# the test chorales were never used for training or for choosing the best epoch (FR-37)
def load_test(run):
    run_dir = Path("outputs") / run
    config = json.loads((run_dir / "config.json").read_text())
    vocab = json.loads((run_dir / "vocab.json").read_text())
    split = json.loads((run_dir / "split.json").read_text())
    tokens = data.load_tokens()
    scaled = not config["model"].get("embedding_dim", 0)
    x, y = data.make_sequences([tokens[i] for i in split["test"]], vocab, config["seq_len"], scaled)
    model = keras.models.load_model(Path("checkpoints") / run / "best.keras")
    return model, vocab, split, tokens, x, y



# test loss, accuracy, and top-3 / top-5 accuracy (is the correct chord among the model's 3 or 5 best guesses?)
# top-k is fairer for music, because several chords are usually acceptable at any point
def score(model, x, y):
    probs = model.predict(x, batch_size=256, verbose=0)
    ranking = np.argsort(-probs, axis=1)
    correct_p = np.clip(probs[np.arange(len(y)), y], 1e-7, 1.0)  # same clipping as Keras' loss
    scores = {"test_loss": float(np.mean(-np.log(correct_p)))}
    for k in (1, 3, 5):
        scores[f"top{k}_%"] = float(100 * np.mean([y[i] in ranking[i, :k] for i in range(len(y))]))
    return scores, ranking[:, 0]



# reference: always guess the chord that is most common in the training chorales
def majority_scores(vocab, split, tokens, y):
    counts = Counter(t for i in split["train"] for t in tokens[i])
    order = [vocab.index(t) for t, _ in counts.most_common(5)]
    return {"test_loss": None, **{f"top{k}_%": float(100 * np.mean(np.isin(y, order[:k]))) for k in (1, 3, 5)}}



# confusion matrix of the most common chords in the test set: each row is the correct chord,
# each column what the model predicted, in % of that row; "other" = any chord outside the list
def plot_confusion(run, vocab, y, predicted, top=15):
    common = [i for i, _ in Counter(y).most_common(top)]
    labels = [chord_name(vocab[i]) for i in common] + ["other"]
    matrix = np.zeros((top, top + 1))
    for true, pred in zip(y, predicted):
        if true in common:
            matrix[common.index(true), common.index(pred) if pred in common else top] += 1
    matrix = 100 * matrix / matrix.sum(axis=1, keepdims=True)

    fig, ax = plt.subplots(figsize=(7.2, 6))
    ax.imshow(matrix, cmap="Blues", vmin=0, vmax=100)
    ax.grid(False)
    for r in range(top):
        for c in range(top + 1):
            if matrix[r, c] >= 1:
                ax.text(c, r, f"{matrix[r, c]:.0f}", ha="center", va="center", fontsize=7,
                        color="white" if matrix[r, c] > 50 else "black")
    ax.set_xticks(range(top + 1), labels, rotation=45, ha="right")
    ax.set_yticks(range(top), labels[:-1])
    ax.set_xlabel("Predicted chord")
    ax.set_ylabel("Correct chord")
    ax.set_title(f"Confusion matrix – {run}\n{top} most common test chords, % of each row")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(plots.RESULTS / f"confusion_{run}.{ext}")



# bar chart: top-1 and top-3 test accuracy of every run, with the majority reference as a dashed line
def plot_bars(rows, reference):
    names = [r["run"] for r in rows]
    pos = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(7, 3.4))
    for offset, key, color, label in ((-0.2, "top1_%", plots.TRAIN_COLOR, "top-1 (exact chord)"),
                                      (0.2, "top3_%", plots.VAL_COLOR, "top-3")):
        bars = ax.bar(pos + offset, [r[key] for r in rows], 0.4, color=color, label=label)
        ax.bar_label(bars, fmt="%.1f", fontsize=7, padding=2)  # the value on top of each bar
    ax.axhline(reference["top1_%"], color="#666666", ls="--", lw=1, label="top-1 of always guessing the most common chord")
    ax.set_xticks(pos, names, rotation=20, ha="right")
    ax.set_ylabel("Test accuracy (%)")
    ax.set_title("Test accuracy by run")
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, max(r["top3_%"] for r in rows) * 1.35)  # room for the legend above the bars
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(plots.RESULTS / f"test_accuracy.{ext}")



# a table cell: loss with 4 decimals, percentages with 1, no value as "–"
def cell(column, value):
    if value is None:
        return "–"
    if column == "test_loss":
        return f"{value:.4f}"
    if column.endswith("_%"):
        return f"{value:.1f}"
    return str(value)



# the test scores as CSV (for the report) and Markdown (for viewing), like plots.py does for training
def write_table(rows):
    columns = list(rows[0])
    with open(plots.RESULTS / "test_scores.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows({c: cell(c, r[c]) for c in columns} for r in rows)
    lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    lines += ["| " + " | ".join(cell(c, r[c]) for c in columns) + " |" for r in rows]
    (plots.RESULTS / "test_scores.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    print("\n".join(lines))


# Usage:
#   python -m musika.scores baseline embedding emb-small        -> test scores of these runs
#   the confusion matrix is drawn for the run with the lowest test loss (or: --confusion <run>)
if __name__ == "__main__":
    args = sys.argv[1:]
    chosen = args[args.index("--confusion") + 1] if "--confusion" in args else None
    runs = [a for i, a in enumerate(args) if not a.startswith("--") and (i == 0 or args[i - 1] != "--confusion")]
    plots.RESULTS.mkdir(exist_ok=True)

    rows, predictions = [], {}
    for run in runs:
        model, vocab, split, tokens, x, y = load_test(run)
        scores, predicted = score(model, x, y)
        rows.append({"run": run, "test_examples": len(y), **scores})
        predictions[run] = (vocab, y, predicted)
        print(f"{run}: done")
    reference = majority_scores(vocab, split, tokens, y)
    write_table(rows + [{"run": "always most common chord", "test_examples": len(y), **reference}])

    plot_bars(rows, reference)
    best = chosen or min(rows, key=lambda r: r["test_loss"])["run"]
    plot_confusion(best, *predictions[best])
    print(f"Saved results/test_scores.csv/.md, test_accuracy.png/.pdf and confusion_{best}.png/.pdf")
