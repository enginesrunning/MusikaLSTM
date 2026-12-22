import argparse
import functools
import json
import math
from pathlib import Path

import keras
import numpy as np
from keras import layers
from music21 import chord, instrument, midi, note, stream, tempo

from musika import audio, data
from musika.config import compute_device


# Polyphony (assignment extension 3): a piano-roll model.
# The chord model chooses one label out of 668 chords per step. Here each time step is a row of on/off switches,
# one per piano key, on a grid of eighth notes: several keys on = several notes at once, a key that stays on = a held
# note. The network is still many-to-one (32 steps in -> the next step out, as in Skúli's design and the supervisor's
# brief), but its output has one sigmoid per key instead of one softmax, so it decides every note separately and can
# form any chord, also ones that never occur in the training data. Rhythm is learned too, because the grid has time.
# Usage:
#   python -m musika.pianoroll train configs\pianoroll.json
#   python -m musika.pianoroll test pianoroll
#   python -m musika.pianoroll generate pianoroll --temperature 1.0 --seed 7 [--wav]
#   python -m musika.pianoroll evaluate pianoroll

STEP = 0.5  # one time step = an eighth note (in quarter lengths)
LOW, HIGH = 31, 87  # MIDI range of the roll: the chorales use 36-81, plus room to transpose 5 down / 6 up
KEYS = HIGH - LOW + 1  # 57 keys
BEATS = 8  # position in the bar as a one-hot input (eighths 0-7), so the network knows where the strong beats are
MAX_NOTES = 4  # four voices: at most four keys at once when generating
CACHE = Path("cache/pianoroll.npz")
TEMPO = 60  # quarter notes per minute when exporting (one eighth = 0.5 s)


# ---------------------------------------------------------------- data

# one chorale as a piano roll (frames x KEYS, 0/1) and the position of every frame in its bar (0 ... bar length - 1)
# a note sounds from its start frame up to (not including) its end frame; notes off the eighth grid are rounded
def chorale_to_roll(chorale):
    frames = math.ceil(chorale.highestTime / STEP)
    roll = np.zeros((frames, KEYS), dtype=np.uint8)
    for part in chorale.parts:
        for n in part.stripTies().flatten().notes:  # stripTies: a note tied over a barline counts once
            start = round(n.offset / STEP)
            end = max(start + 1, round((n.offset + n.quarterLength) / STEP))
            for p in n.pitches:
                roll[start:end, p.midi - LOW] = 1
    # bar position: offset inside the bar, with a pickup bar's missing beats added (paddingLeft)
    beat = np.zeros(frames, dtype=np.uint8)
    for m in chorale.parts[0].getElementsByClass(stream.Measure):
        first = round(m.offset / STEP)
        for f in range(first, min(frames, first + round(m.duration.quarterLength / STEP))):
            beat[f] = min(BEATS - 1, round((f * STEP - m.offset + m.paddingLeft) / STEP))
    return roll, beat


# all chorales as piano rolls, cached in cache/pianoroll.npz (parsing the corpus takes about a minute)
def load_rolls(cache=CACHE):
    if cache.exists():
        z = np.load(cache)
        ids = sorted({k.rsplit("|", 1)[0] for k in z.files})
        return {i: (z[f"{i}|roll"], z[f"{i}|beat"]) for i in ids}
    chorales, _ = data.load_chorales()
    rolls = {c.id: chorale_to_roll(c) for c in chorales}
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, **{f"{i}|{k}": v for i, (r, b) in rolls.items() for k, v in (("roll", r), ("beat", b))})
    return rolls


# transposition by k semitones = shifting the roll along the key axis (keys -5 ... +6 cover all 12 keys)
def transpose_roll(roll, k):
    out = np.zeros_like(roll)
    if k >= 0:
        out[:, k:] = roll[:, :KEYS - k]
    else:
        out[:, :k] = roll[:, -k:]
    return out


# input features of a frame: the KEYS switches followed by the bar position as one-hot
def features(roll, beat):
    return np.concatenate([roll, np.eye(BEATS, dtype=np.uint8)[beat]], axis=1)


# training examples made on the fly: storing every 32-step window would take several gigabytes, so only the
# chorales are kept (as uint8) and each batch cuts its windows out of them. Windows never cross two chorales.
class Windows(keras.utils.PyDataset):
    def __init__(self, pieces, seq_len, batch_size, shuffle, seed, **kwargs):
        super().__init__(**kwargs)
        self.stream = np.concatenate(pieces)  # all chorales one after another
        starts, offset = [], 0
        for p in pieces:
            starts.extend(range(offset, offset + len(p) - seq_len))  # the target frame stays inside the chorale
            offset += len(p)
        self.starts = np.array(starts)
        self.seq_len, self.batch_size, self.shuffle = seq_len, batch_size, shuffle
        self.rng = np.random.default_rng(seed)
        self.order = self.rng.permutation(len(self.starts)) if shuffle else np.arange(len(self.starts))

    def __len__(self):
        return math.ceil(len(self.starts) / self.batch_size)

    def __getitem__(self, i):
        s = self.starts[self.order[i * self.batch_size:(i + 1) * self.batch_size]]
        x = self.stream[s[:, None] + np.arange(self.seq_len)].astype("float32")
        y = self.stream[s + self.seq_len, :KEYS].astype("float32")
        return x, y

    def on_epoch_end(self):
        if self.shuffle:
            self.order = self.rng.permutation(len(self.starts))


def split_pieces(rolls, ids, transpose):
    shifts = range(-5, 7) if transpose else [0]
    return [features(transpose_roll(rolls[i][0], k), rolls[i][1]) for i in ids for k in shifts]


# ---------------------------------------------------------------- model

# the same many-to-one LSTM stack as the chord model; only the input (keys + bar position instead of an embedding)
# and the output (one sigmoid per key, binary cross-entropy: one yes/no question per key) change
def build_model(seq_len, lstm_layers=2, units=256, dense_units=256, dropout=0.3):
    model = keras.Sequential([keras.Input(shape=(seq_len, KEYS + BEATS))])
    for i in range(lstm_layers):
        model.add(layers.LSTM(units, return_sequences=i < lstm_layers - 1))
    model.add(layers.Dropout(dropout))
    model.add(layers.Dense(dense_units, activation="relu"))
    model.add(layers.Dropout(dropout))
    model.add(layers.Dense(KEYS, activation="sigmoid"))  # probability that each key sounds in the next step
    model.compile(loss="binary_crossentropy", optimizer="rmsprop",
                  metrics=[keras.metrics.F1Score(average="micro", threshold=0.5, name="f1")])
    return model


def train(config_path):
    config = json.loads(Path(config_path).read_text())
    name, L = config["name"], config["seq_len"]
    keras.utils.set_random_seed(config["seed"])
    rolls = load_rolls()
    # the same chorale split as the chord model (same ids, same seed), so both are tested on the same 40 chorales
    train_ids, val_ids, test_ids = data.split_ids(rolls, config["seed"], config["val_ratio"], config["test_ratio"])
    train_set = Windows(split_pieces(rolls, train_ids, config.get("transpose")), L, config["batch_size"], True, config["seed"])
    val_set = Windows(split_pieces(rolls, val_ids, False), L, config["batch_size"], False, config["seed"])
    if config.get("max_batches"):  # smoke test: only a few batches per epoch
        train_set.starts = train_set.starts[train_set.order[:config["max_batches"] * config["batch_size"]]]
        train_set.order = np.arange(len(train_set.starts))

    run_dir = Path("outputs") / name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(config, indent=2))
    (run_dir / "split.json").write_text(json.dumps({"train": train_ids, "val": val_ids, "test": test_ids}, indent=2))
    checkpoint = Path("checkpoints") / name / "best.keras"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    print(f"Device:    {compute_device()}")
    print(f"Chorales:  {len(train_ids)} train, {len(val_ids)} val, {len(test_ids)} test")
    print(f"Examples:  {len(train_set.starts)} train, {len(val_set.starts)} val  ({KEYS} keys + {BEATS} bar positions)")

    model = build_model(L, **config["model"])
    model.summary()
    model.fit(train_set, validation_data=val_set, epochs=config["epochs"], callbacks=[
        keras.callbacks.ModelCheckpoint(checkpoint, monitor="val_loss", save_best_only=True),
        keras.callbacks.CSVLogger(run_dir / "log.csv"),
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=config["patience"], restore_best_weights=True),
    ])
    print(f"Best model saved to {checkpoint}")


def load_run(run):
    config = json.loads((Path("outputs") / run / "config.json").read_text())
    split = json.loads((Path("outputs") / run / "split.json").read_text())
    model = keras.models.load_model(Path("checkpoints") / run / "best.keras")
    return config, split, model


# ---------------------------------------------------------------- test

# precision, recall and F1 of the keys predicted "on" (probability > 0.5), counted over all keys of all test frames
def prf(pred, true):
    tp = float((pred * true).sum())
    p = tp / max(pred.sum(), 1)
    r = tp / max(true.sum(), 1)
    return p, r, 2 * p * r / max(p + r, 1e-9)


# test-set scores of the next frame, compared with the simplest strong rule: "the next frame repeats the last one"
# (most notes are held for several eighths, so this rule is hard to beat and shows what the model adds)
def test(run):
    config, split, model = load_run(run)
    rolls = load_rolls()
    test_set = Windows(split_pieces(rolls, split["test"], False), config["seq_len"], 512, False, 0)
    preds, trues, lasts = [], [], []
    for i in range(len(test_set)):
        x, y = test_set[i]
        preds.append(model.predict(x, verbose=0) > 0.5); trues.append(y); lasts.append(x[:, -1, :KEYS])
    pred, true, last = (np.concatenate(a).astype(np.float32) for a in (preds, trues, lasts))
    # the frames where something changes are the hard part: score them separately
    change = (true != last).any(axis=1)
    rows = [("model", *prf(pred, true), *prf(pred[change], true[change])),
            ("repeat the last frame", *prf(last, true), *prf(last[change], true[change]))]
    head = "| predictor | precision | recall | F1 | F1 where the music changes |"
    lines = [head, "|---|---|---|---|---|"] + [f"| {r[0]} | {100*r[1]:.1f} % | {100*r[2]:.1f} % | {100*r[3]:.1f} % | {100*r[6]:.1f} % |" for r in rows]
    extra = (f"\nTest frames: {len(true)}, of which {change.mean()*100:.1f} % change. "
             f"Notes per frame: {true.sum(1).mean():.2f} in Bach, {pred.sum(1).mean():.2f} predicted.")
    out = Path("results") / f"pianoroll_test_{run}.md"
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(lines) + "\n" + extra + "\n", encoding="utf8")
    print("\n".join(lines) + extra)
    print(f"Saved {out}")


# ---------------------------------------------------------------- generation

# choose the next frame. Temperature works on each key's probability: p -> sigmoid(logit(p) / T), so T < 1 pushes
# every key towards a clear yes or no and T > 1 towards a coin flip. argmax: every key above 0.5.
# At most MAX_NOTES keys stay on (the four voices): the most probable of the chosen ones.
def pick_frame(p, temperature, argmax, rng):
    p = np.clip(p.astype("float64"), 1e-7, 1 - 1e-7)
    if argmax:
        on = p > 0.5
        pt = p
    else:
        pt = 1 / (1 + np.exp(-np.log(p / (1 - p)) / temperature))
        on = rng.random(len(p)) < pt
    if on.sum() > MAX_NOTES:
        keep = np.argsort(-np.where(on, pt, -1))[:MAX_NOTES]
        on = np.zeros_like(on); on[keep] = True
    return on.astype(np.uint8)


def generate(run, temperature=1.0, argmax=False, seed=0, length=200):
    config, split, model = load_run(run)
    L = config["seq_len"]
    rolls = load_rolls()
    rng = np.random.default_rng(seed)
    # starting fragment: L frames of a random test chorale (never seen in training)
    candidates = [i for i in split["test"] if len(rolls[i][0]) > L]
    cid = candidates[rng.integers(len(candidates))]
    roll, beat = rolls[cid]
    start = int(rng.integers(len(roll) - L))
    frames = [f for f in roll[start:start + L]]
    beats = list(beat[start:start + L])
    bar = int(beat.max()) + 1  # frames per bar of this chorale (8 in 4/4, 6 in 3/4)
    for _ in range(length):
        x = features(np.array(frames[-L:]), np.array(beats[-L:]))[None].astype("float32")
        p = model.predict(x, verbose=0)[0]
        frames.append(pick_frame(p, temperature, argmax, rng))
        beats.append((beats[-1] + 1) % bar)
    return np.array(frames[L:]), {"run": run, "chorale": cid, "start_frame": start, "seed": seed,
                                  "temperature": None if argmax else temperature, "length": length}


# piano roll -> MIDI: every run of consecutive "on" frames of a key becomes one held note
def roll_to_stream(roll, bpm=TEMPO):
    part = stream.Part()
    part.insert(0, instrument.Piano())
    part.insert(0, tempo.MetronomeMark(number=bpm))
    for k in range(KEYS):
        f = 0
        while f < len(roll):
            if roll[f, k]:
                g = f
                while g < len(roll) and roll[g, k]:
                    g += 1
                part.insert(f * STEP, note.Note(LOW + k, quarterLength=(g - f) * STEP))
                f = g
            else:
                f += 1
    return stream.Score([part])


# MIDI -> piano roll, to check that the file holds exactly the generated frames (round trip). The raw note-on and
# note-off events are read, because music21's score reader merges notes that start together into one chord with a
# single length, which would lose the individual note lengths.
def midi_to_roll(path, frames):
    roll = np.zeros((frames, KEYS), dtype=np.uint8)
    mf = midi.MidiFile()
    mf.open(str(path))
    mf.read()
    mf.close()
    tpq = mf.ticksPerQuarterNote
    on_type, off_type = midi.ChannelVoiceMessages.NOTE_ON, midi.ChannelVoiceMessages.NOTE_OFF
    for track in mf.tracks:
        t, started = 0, {}
        for e in track.events:
            if e.isDeltaTime():
                t += e.time
            elif e.type == on_type and e.velocity > 0:
                started[e.pitch] = t
            elif (e.type == off_type or e.type == on_type) and e.pitch in started:
                a, b = round(started.pop(e.pitch) / tpq / STEP), round(t / tpq / STEP)
                roll[a:min(b, frames), e.pitch - LOW] = 1
    return roll


# pitch classes of a frame as a chord token (normal order), like the chord model's tokens
def frame_token(frame):
    return pcs_token(tuple(sorted({int(LOW + k) % 12 for k in np.flatnonzero(frame)})))


@functools.lru_cache(maxsize=None)  # only a few hundred different pitch-class sets occur, so each is computed once
def pcs_token(pcs):
    if not pcs:
        return None
    if len(pcs) == 1:
        return str(pcs[0])
    return ".".join(str(n) for n in chord.Chord([60 + pc for pc in pcs]).normalOrder)


# music measures of a piano roll: notes per frame, share of frames with four notes, different chords, and the share of
# sounding frames whose chord also occurs in the training chorales (in any key), the counterpart of "Bach-like moves"
def roll_stats(roll, known_chords):
    counts = roll.sum(axis=1)
    tokens = [frame_token(f) for f in roll]
    sounding = [t for t in tokens if t]
    onsets = (np.diff(np.vstack([np.zeros((1, KEYS), np.uint8), roll]).astype(int), axis=0) == 1).sum()
    return {"notes_per_frame": round(float(counts.mean()), 2),
            "four_notes_%": round(100 * float((counts == 4).mean()), 1),
            "silent_%": round(100 * float((counts == 0).mean()), 1),
            "different_chords": len(set(sounding)),
            "bach_chords_%": round(100 * sum(t in known_chords for t in sounding) / max(len(sounding), 1), 1),
            "notes_struck_per_frame": round(float(onsets) / len(roll), 2)}


def known_chords(rolls, train_ids):
    return {t for i in train_ids for k in range(-5, 7) for t in map(frame_token, transpose_roll(rolls[i][0], k)) if t}


def save_piece(run, roll, meta, wav=False):
    out = Path("outputs") / run / "generated"
    out.mkdir(parents=True, exist_ok=True)
    name = ("argmax" if meta["temperature"] is None else f"T{meta['temperature']}") + f"_seed{meta['seed']}"
    midi = out / f"{name}.mid"
    roll_to_stream(roll).write("midi", fp=str(midi))
    ok = bool((midi_to_roll(midi, len(roll)) == roll).all())
    meta = {**meta, "roll": roll.astype(int).tolist(), "round_trip_ok": ok}
    (out / f"{name}.json").write_text(json.dumps(meta))
    print(f"Saved:            {midi}")
    print(f"Round-trip check: {'OK' if ok else 'MISMATCH'}")
    if wav:
        w = audio.midi_to_wav(midi)
        print(f"Audio:            {w} ({audio.wav_info(w)['seconds']:.0f} s)")
    return midi


# statistics of every generated piece of a run, and of 200 stretches of real test chorales of the same length
def evaluate(run):
    config, split, _ = load_run(run)
    rolls = load_rolls()
    known = known_chords(rolls, split["train"])
    rows = []
    for f in sorted((Path("outputs") / run / "generated").glob("*.json")):
        meta = json.loads(f.read_text())
        rows.append((f.stem, roll_stats(np.array(meta["roll"], dtype=np.uint8), known)))
    rng = np.random.default_rng(0)
    bach = []
    for _ in range(200):  # 200 random stretches of the test chorales, as long as the generated pieces
        cid = split["test"][rng.integers(len(split["test"]))]
        r = rolls[cid][0]
        n = min(len(r), 200)
        s = int(rng.integers(len(r) - n + 1))
        bach.append(roll_stats(r[s:s + n], known))
    keys = list(rows[0][1]) if rows else list(bach[0])
    lines = ["| piece | " + " | ".join(keys) + " |", "|" + "---|" * (len(keys) + 1)]
    lines += [f"| {name} | " + " | ".join(str(s[k]) for k in keys) + " |" for name, s in rows]
    lines.append("| real Bach (mean of 200 test stretches) | " + " | ".join(f"{np.mean([b[k] for b in bach]):.1f}" for k in keys) + " |")
    out = Path("results") / f"pianoroll_generation_{run}.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf8")
    print("\n".join(lines))
    print(f"Saved {out}")


# ---------------------------------------------------------------- command line

def main():
    parser = argparse.ArgumentParser(description="Piano-roll (polyphonic) LSTM: train, test, generate, evaluate.")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("train").add_argument("config")
    sub.add_parser("test").add_argument("run")
    sub.add_parser("evaluate").add_argument("run")
    g = sub.add_parser("generate")
    g.add_argument("run")
    g.add_argument("--temperature", type=float, default=1.0)
    g.add_argument("--argmax", action="store_true")
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--length", type=int, default=200, help="eighth notes to generate (200 = 100 quarter notes)")
    g.add_argument("--wav", action="store_true", help="also synthesise the piece to WAV with FluidSynth")
    args = parser.parse_args()
    if args.command == "train":
        train(args.config)
    elif args.command == "test":
        test(args.run)
    elif args.command == "evaluate":
        evaluate(args.run)
    else:
        roll, meta = generate(args.run, args.temperature, args.argmax, args.seed, args.length)
        counts = roll.sum(1)
        print(f"Generated:        {len(roll)} eighth notes from chorale {meta['chorale']}, "
              f"{counts.mean():.2f} notes per step, {(counts == 4).mean() * 100:.0f} % with four notes")
        save_piece(args.run, roll, meta, args.wav)


if __name__ == "__main__":
    main()
