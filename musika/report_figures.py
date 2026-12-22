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



# the software pipeline: three lanes (data, training, generation), each step with its key numbers and module
def plot_pipeline():
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
    lanes = [
        ("Data", "#257de0", [
            ("Bach chorales", "music21 corpus\n433 chorale files", "data.py"),
            ("Four-voice filter", "Soprano, Alto,\nTenor, Bass only\n405 chorales kept", "data.py"),
            ("Chord tokens", "chordify + normal order\n33,515 tokens\n460 different chords", "data.py"),
            ("Split by chorale", "80 / 10 / 10 %, seed 42\n325 / 40 / 40 chorales", "data.py"),
            ("Transposition", "training set, all 12 keys\n326,172 tokens\n668-chord vocabulary", "data.py"),
            ("Training windows", "32 chords → next chord\n326,140 examples", "data.py"),
        ]),
        ("Training", "#f47230", [
            ("Embedding", "668 chords × 128\nlearned numbers", "models.py"),
            ("LSTM × 2", "256 units each\nmany-to-one", "models.py"),
            ("Dense + softmax", "256 ReLU units\n→ 668 probabilities", "models.py"),
            ("Training", "RMSprop, batch 128\ncross-entropy loss", "train.py"),
            ("Early stopping", "on validation loss\npatience 20 epochs", "train.py"),
            ("Best checkpoint", "epoch 12\n1,242,524 weights", "train.py"),
        ]),
        ("Generation", "#2ca02c", [
            ("Starting fragment", "32 chords of an\nunseen test chorale", "generate.py"),
            ("Sampling", "temperature T\n(or argmax)\nseed stored", "generate.py"),
            ("New piece", "200 chords\n+ metadata (.json)", "generate.py"),
            ("MIDI export", "4 voices, held notes\nhuman-like timing", "export.py"),
            ("Test-set scores", "loss, top-1/3/5\nconfusion matrix", "scores.py"),
            ("Music measures", "variety, loops,\nBach-like moves", "evaluate.py"),
        ]),
    ]
    box_w, box_h, gap, x0, head = 1.95, 1.5, 0.3, 0.95, 0.4
    lane_y = [5.75, 3.1, 0.45]               # bottom of the boxes in each lane
    width = x0 + 6 * box_w + 5 * gap + 0.25
    fig, ax = plt.subplots(figsize=(width, 8.4))
    ax.set_xlim(0, width)
    ax.set_ylim(0, 8.4)
    ax.axis("off")
    ax.text(width / 2, 8.15, "MusikaLSTM pipeline", ha="center", va="center", fontsize=15, fontweight="bold")
    ax.text(width / 2, 7.82, "final model: emb-small-transpose-seq32-e128", ha="center", va="center", fontsize=10, color="#555555")
    for n, ((title, color, steps), y) in enumerate(zip(lanes, lane_y), start=1):
        # lane background, with its number and title written vertically on the left
        ax.add_patch(FancyBboxPatch((0.15, y - 0.3), width - 0.3, box_h + 0.6, boxstyle="round,pad=0,rounding_size=0.15",
                                    facecolor=color, alpha=0.07, edgecolor="none"))
        ax.text(0.5, y + box_h / 2, f"{n} · {title}", rotation=90, ha="center", va="center", fontsize=12,
                fontweight="bold", color=color)
        for i, (name, detail, module) in enumerate(steps):
            x = x0 + i * (box_w + gap)
            ax.add_patch(FancyBboxPatch((x, y), box_w, box_h, boxstyle="round,pad=0,rounding_size=0.1",
                                        facecolor="white", edgecolor=color, linewidth=1.6))
            ax.add_patch(FancyBboxPatch((x, y + box_h - head), box_w, head, boxstyle="round,pad=0,rounding_size=0.1",
                                        facecolor=color, edgecolor=color, linewidth=1.6))
            ax.text(x + box_w / 2, y + box_h - head / 2, name, ha="center", va="center", fontsize=10, color="white",
                    fontweight="bold")
            ax.text(x + box_w / 2, y + 0.32 + (box_h - head - 0.32) / 2, detail, ha="center", va="center", fontsize=8,
                    color="#333333", linespacing=1.3)
            ax.text(x + box_w / 2, y + 0.16, module, ha="center", va="center", fontsize=7.5, color=color, family="monospace")
            if i < len(steps) - 1:
                ax.add_patch(FancyArrowPatch((x + box_w + 0.03, y + box_h / 2), (x + box_w + gap - 0.03, y + box_h / 2),
                                             arrowstyle="-|>", mutation_scale=13, color="#666666", lw=1.3))
    # lane to lane: down from the last step, back along the gap between the lanes, down into the first step
    last_x, first_x = x0 + 5 * (box_w + gap) + box_w / 2, x0 + box_w / 2
    for (y_from, y_to), label in zip(((lane_y[0], lane_y[1]), (lane_y[1], lane_y[2])),
                                     ("training windows (validation and test chorales are kept apart)",
                                      "trained model + its vocabulary")):
        y_mid = ((y_from - 0.3) + (y_to + box_h + 0.3)) / 2
        ax.plot([last_x, last_x, first_x, first_x], [y_from - 0.02, y_mid, y_mid, y_to + box_h + 0.12],
                color="#666666", lw=1.3, ls=(0, (4, 3)))
        ax.add_patch(FancyArrowPatch((first_x, y_to + box_h + 0.2), (first_x, y_to + box_h + 0.02),
                                     arrowstyle="-|>", mutation_scale=13, color="#666666", lw=1.3))
        ax.text((last_x + first_x) / 2, y_mid, label, ha="center", va="center", fontsize=8.5, color="#555555",
                style="italic", bbox=dict(facecolor="white", edgecolor="none", pad=2))
    save(fig, "pipeline")

# the circle of fifths, with the jump of the 12-key / window-32 model (F major -> F# major, five steps)
def plot_circle_of_fifths():
    from matplotlib.patches import Circle, FancyArrowPatch
    majors = ["C", "G", "D", "A", "E", "B", "F♯", "D♭", "A♭", "E♭", "B♭", "F"]
    minors = ["Am", "Em", "Bm", "F♯m", "C♯m", "G♯m", "D♯m", "B♭m", "Fm", "Cm", "Gm", "Dm"]
    fig, ax = plt.subplots(figsize=(5.6, 5.6))
    ax.set_xlim(-1.45, 1.45)
    ax.set_ylim(-1.45, 1.45)
    ax.set_aspect("equal")
    ax.axis("off")
    for r, color in ((1.15, "#dce6f2"), (0.78, "#f2f2f2")):
        ax.add_patch(Circle((0, 0), r, facecolor=color, edgecolor="#a6a6a6", lw=1))
    ax.add_patch(Circle((0, 0), 0.42, facecolor="white", edgecolor="#a6a6a6", lw=1))
    angle = lambda i: np.pi / 2 - i * 2 * np.pi / 12  # C at the top, then clockwise by fifths
    highlight = {"F": "#f47230", "F♯": "#f47230"}
    for i, (major, minor) in enumerate(zip(majors, minors)):
        a = angle(i)
        ax.plot([0.42 * np.cos(a + np.pi / 12), 1.15 * np.cos(a + np.pi / 12)],
                [0.42 * np.sin(a + np.pi / 12), 1.15 * np.sin(a + np.pi / 12)], color="#a6a6a6", lw=0.8)
        ax.text(0.965 * np.cos(a), 0.965 * np.sin(a), major, ha="center", va="center", fontsize=13, fontweight="bold",
                color=highlight.get(major, "#1f3864"))
        ax.text(0.6 * np.cos(a), 0.6 * np.sin(a), minor, ha="center", va="center", fontsize=9.5, color="#404040")
    # the jump: F to F sharp, five steps anticlockwise through B-flat, E-flat, A-flat and D-flat (120 to 270 degrees)
    arc = np.radians(np.linspace(124, 262, 60))
    ax.plot(1.28 * np.cos(arc), 1.28 * np.sin(arc), color="#f47230", lw=2)
    ax.add_patch(FancyArrowPatch((1.28 * np.cos(arc[-2]), 1.28 * np.sin(arc[-2])),
                                 (1.28 * np.cos(np.radians(268)), 1.28 * np.sin(np.radians(268))),
                                 arrowstyle="-|>", mutation_scale=16, color="#f47230", lw=2))
    ax.text(1.4 * np.cos(np.radians(195)), 1.4 * np.sin(np.radians(195)), "5 steps", ha="center", va="center",
            fontsize=10, color="#f47230", fontweight="bold", rotation=90)
    ax.text(0, 0.07, "outer ring:\nmajor keys", ha="center", va="center", fontsize=7.5, color="#1f3864")
    ax.text(0, -0.13, "inner ring:\nrelative minors", ha="center", va="center", fontsize=7.5, color="#404040")
    ax.set_title("Circle of fifths: neighbouring keys share six of their seven notes", fontsize=10.5)
    save(fig, "circle_of_fifths")


# the synthesised audio of one piece (extension 2): (a) loudness over the whole piece, where cadence pauses
# and held chords show as dips, and (b) the waveform of the first 15 seconds, where every chord change is a new
# piano attack that then decays. Reads the WAV file written by musika.audio / generate --wav.
def plot_audio_waveform(wav_path, seconds=15):
    import wave
    with wave.open(str(wav_path), "rb") as w:
        rate, channels = w.getframerate(), w.getnchannels()
        samples = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").reshape(-1, channels)
    mono = samples.mean(axis=1) / 32768  # both channels mixed, scaled to -1 ... 1
    t = np.arange(len(mono)) / rate
    hop = rate // 20  # loudness (RMS) in windows of 1/20 s
    rms = np.array([np.sqrt(np.mean(mono[i:i + hop] ** 2)) for i in range(0, len(mono) - hop, hop)])
    t_rms = np.arange(len(rms)) * hop / rate

    fig, (ax_env, ax_wave) = plt.subplots(2, 1, figsize=(10, 5.2))
    ax_env.fill_between(t_rms, -3 * rms, 3 * rms, color=COLORS[0], lw=0)
    ax_env.set_xlim(0, t[-1])
    ax_env.set_yticks([])
    ax_env.set(xlabel="time (s)", ylabel="loudness\n(RMS, scaled)",
               title=f"(a) the whole piece: {t[-1]:.0f} s; dips are cadence pauses and held chords")
    part = t < seconds
    ax_wave.plot(t[part][::4], mono[part][::4], color=COLORS[1], lw=0.4)  # every 4th sample is enough to draw
    ax_wave.set_xlim(0, seconds)
    ax_wave.set_ylim(-0.5, 0.5)
    ax_wave.set(xlabel="time (s)", ylabel="amplitude",
                title=f"(b) the first {seconds} s: every chord change starts a new piano attack that then decays")
    fig.tight_layout()
    save(fig, "audio_waveform")


# ---------------------------------------------------------------- piano-roll model (extension 3)

# a Markdown table written by musika.pianoroll (test / evaluate) as {first column: {column: text}}
def read_md_table(path):
    lines = [l for l in Path(path).read_text(encoding="utf8").splitlines() if l.startswith("|")]
    head = [c.strip() for c in lines[0].strip("|").split("|")]
    rows = {}
    for line in lines[2:]:
        cells = [c.strip() for c in line.strip("|").split("|")]
        rows[cells[0]] = dict(zip(head[1:], cells[1:]))
    return rows


# training history of the piano-roll model: F1 of the predicted notes and loss, training dashed, validation solid
def plot_pianoroll_training(run="pianoroll"):
    log = plots.read_log(run)
    epochs = range(1, len(log["loss"]) + 1)
    best = int(np.argmin(log["val_loss"]))
    fig, (ax_f1, ax_loss) = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, key, label in ((ax_f1, "f1", "F1 of the predicted notes (%)"), (ax_loss, "loss", "Binary cross-entropy")):
        scale = 100 if key == "f1" else 1
        ax.plot(epochs, [scale * v for v in log[key]], "--", color=plots.TRAIN_COLOR, lw=1.3, label="training")
        ax.plot(epochs, [scale * v for v in log["val_" + key]], color=plots.VAL_COLOR, lw=1.6, label="validation")
        ax.axvline(best + 1, color="#888888", ls=":", lw=1)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set(xlabel="Epoch", ylabel=label)
    ax_f1.text(best + 1.5, 100 * log["val_f1"][best] - 12, f"best epoch {best + 1}\nvalidation F1 {100 * log['val_f1'][best]:.1f} %", fontsize=8.5)
    ax_f1.legend(loc="lower right")
    ax_f1.set_title("F1 (higher is better)")
    ax_loss.set_title("Loss (lower is better)")
    save(fig, "pianoroll_training")


# test-set scores of the next step: the model against the rule "the next step repeats the last one"
def plot_pianoroll_test(run="pianoroll"):
    rows = read_md_table(plots.RESULTS / f"pianoroll_test_{run}.md")
    metrics = ["precision", "recall", "F1", "F1 where the music changes"]
    labels = ["Precision", "Recall", "F1", "F1 where\nthe music changes"]
    x = np.arange(len(metrics))
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    for j, (name, label, color) in enumerate((("model", "piano-roll LSTM", COLORS[0]),
                                              ("repeat the last frame", "repeat the last step", "#9e9e9e"))):
        values = [float(rows[name][m].rstrip(" %")) for m in metrics]
        bars = ax.bar(x + (j - 0.5) * 0.38, values, width=0.36, color=color, label=label)
        for b, v in zip(bars, values):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}", ha="center", fontsize=8.5)
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 95)
    ax.set_ylabel("Test set (%)")
    ax.legend(loc="upper right", ncol=2)
    ax.set_title("Predicting the next eighth note on the 40 test chorales")
    save(fig, "pianoroll_test")


# music measures of the generated pieces against temperature; dashed line: mean of real Bach
def plot_pianoroll_generation(run="pianoroll", seed=7):
    rows = read_md_table(plots.RESULTS / f"pianoroll_generation_{run}.md")
    bach = next(v for k, v in rows.items() if k.startswith("real Bach"))
    settings = [("argmax", f"argmax_seed{seed}"), ("0.5", f"T0.5_seed{seed}"), ("1.0", f"T1.0_seed{seed}"), ("1.5", f"T1.5_seed{seed}")]
    panels = [("notes_per_frame", "Notes sounding per step"), ("four_notes_%", "Steps with four notes (%)"),
              ("notes_struck_per_frame", "New notes struck per step"), ("different_chords", "Different chords (in 200 steps)")]
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.2))
    for ax, (key, title) in zip(axes, panels):
        values = [float(rows[piece][key]) for _, piece in settings]
        ax.plot(range(4), values, "-o", color=COLORS[0], lw=1.6, ms=5)
        ax.axhline(float(bach[key]), color=COLORS[1], ls="--", lw=1.3, label="real Bach")
        ax.set_xticks(range(4), [s for s, _ in settings])
        ax.set_xlabel("Temperature")
        ax.set_title(title, fontsize=9.5)
    axes[0].legend(loc="lower right")
    fig.tight_layout()
    save(fig, "pianoroll_generation")


# a whole real test chorale above the piece generated from a 32-step fragment of it (grey in both), same width and scale
def plot_pianoroll_example(run="pianoroll", piece="T1.0_seed7"):
    from musika import pianoroll
    meta = json.loads((plots.OUTPUTS / run / "generated" / f"{piece}.json").read_text())
    L = json.loads((plots.OUTPUTS / run / "config.json").read_text())["seq_len"]
    real = pianoroll.load_rolls()[meta["chorale"]][0]
    start, width = meta["start_frame"], len(real)
    fragment = real[start:start + L]
    generated = np.vstack([fragment, np.array(meta["roll"], dtype=np.uint8)])[:width]
    used = np.flatnonzero(np.vstack([real, generated]).any(axis=0))
    lo, hi = used.min() - 1, used.max() + 2
    seed = meta["seed"]
    temp = "argmax" if meta["temperature"] is None else f"T = {meta['temperature']}"
    panels = ((real, start, COLORS[1], f"Real Bach: the whole test chorale {meta['chorale']} ({width} eighth notes)"),
              (generated, 0, COLORS[0], f"Generated: the same fragment, then {width - L} steps from the piano-roll LSTM ({temp}, seed {seed})"))
    fig, axes = plt.subplots(2, 1, figsize=(11, 5.4))
    for ax, (roll, frag_at, color, title) in zip(axes, panels):
        ys, xs = np.nonzero(roll[:, lo:hi].T)
        grey = (xs >= frag_at) & (xs < frag_at + L)
        ax.bar(xs + 0.5, 0.85, bottom=ys - 0.42, width=1.0, lw=0, color=np.where(grey, "#b0b0b0", color))
        ax.set_xlim(0, width)
        ax.set_ylim(-0.6, hi - lo - 0.4)
        ax.set_xticks(range(0, width + 1, 8))
        ax.grid(axis="x", color="#cccccc", lw=0.6)
        ticks = [k for k in range(lo, hi) if (pianoroll.LOW + k) % 12 == 0]
        ax.set_yticks([k - lo for k in ticks], [f"C{(pianoroll.LOW + k) // 12 - 1}" for k in ticks])
        ax.set_title(title, fontsize=10)
    axes[1].set_xlabel("Time (eighth notes; one grid line per 4/4 bar; grey: the 32-step fragment the model starts from)")
    fig.tight_layout()
    save(fig, "pianoroll_example")


if __name__ == "__main__":
    split = json.loads((plots.OUTPUTS / "baseline" / "split.json").read_text())
    plot_pipeline()
    plot_circle_of_fifths()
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
    wav = plots.OUTPUTS / "emb-small-transpose-seq32-e128" / "generated" / "T1.0_seed42.wav"
    if wav.exists():  # needs FluidSynth: python -m musika.audio <that piece's .mid>
        plot_audio_waveform(wav)
    else:
        print(f"Skipped audio_waveform: {wav} not found (render it with python -m musika.audio)")
    if (plots.RESULTS / "pianoroll_test_pianoroll.md").exists():  # extension 3, after musika.pianoroll test/evaluate
        plot_pianoroll_training()
        plot_pianoroll_test()
        plot_pianoroll_generation()
        plot_pianoroll_example()
    print(f"Saved the report figures to {OUT}")
