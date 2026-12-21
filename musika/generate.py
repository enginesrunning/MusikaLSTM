import argparse
import json
from datetime import datetime
from pathlib import Path

import keras
import numpy as np

from musika import audio, data, export



# load everything a training run saved: its settings, vocabulary, split and best model
# generation must use the SAME vocabulary as training, otherwise the token numbers mean different chords
def load_run(name):
    run_dir = Path("outputs") / name
    config = json.loads((run_dir / "config.json").read_text())
    vocab = json.loads((run_dir / "vocab.json").read_text())
    split = json.loads((run_dir / "split.json").read_text())
    model = keras.models.load_model(Path("checkpoints") / name / "best.keras")
    return config, vocab, split, model



# starting fragment (FR-17): seq_len tokens from the TEST chorales, music the model has never seen
# test chorales are shorter than 100 tokens, so they are joined like in training and a random window is cut out
def seed_fragment(tokens, test_ids, seq_len, rng):
    joined = [token for chorale_id in test_ids for token in tokens[chorale_id]]
    start = int(rng.integers(0, len(joined) - seq_len + 1))
    return joined[start:start + seq_len], start



# choose the next token from the model's probabilities
# temperature (FR-18): below 1 the likely chords get even likelier (safe, repetitive),
# above 1 the probabilities are flattened (more surprising, more mistakes)
# argmax (FR-19): always take the single most likely chord, no randomness at all
def pick_next(probs, temperature, argmax, rng):
    probs = probs.astype("float64")
    probs[0] = 0.0  # never pick "<unk>": it is not a real chord and cannot be played
    if argmax:
        return int(np.argmax(probs))
    logits = np.log(probs + 1e-12) / temperature
    scaled = np.exp(logits - logits.max())  # subtract the max so exp() cannot overflow
    scaled[0] = 0.0
    return int(rng.choice(len(scaled), p=scaled / scaled.sum()))



# compose: predict one token, append it, slide the 100-token window one step, repeat
def generate(model, vocab, fragment, length, temperature, argmax, rng, scaled=True):
    index = {token: i for i, token in enumerate(vocab)}
    window = [index.get(token, 0) for token in fragment]  # chords never seen in training become <unk> (0)
    new_tokens = []
    for _ in range(length):
        # same input as in training (data.make_sequences):
        # baseline: number / vocabulary size, shape (1, 100, 1); embedding model: plain numbers, shape (1, 100)
        if scaled:
            x = (np.array(window, dtype="float32") / len(vocab))[np.newaxis, :, np.newaxis]
        else:
            x = np.array(window, dtype="int32")[np.newaxis, :]
        probs = keras.ops.convert_to_numpy(model(x, training=False))[0]
        choice = pick_next(probs, temperature, argmax, rng)
        new_tokens.append(vocab[choice])
        window = window[1:] + [choice]
    return new_tokens



def main():
    parser = argparse.ArgumentParser(description="Compose new music with a trained model.")
    parser.add_argument("run", help="name of the training run, e.g. baseline")
    parser.add_argument("--length", type=int, default=200, help="number of new tokens (default 200)")
    parser.add_argument("--temperature", type=float, default=1.0, help="sampling temperature (default 1.0)")
    parser.add_argument("--argmax", action="store_true", help="always pick the most likely token")
    parser.add_argument("--seed", type=int, help="random seed; a new one is chosen and saved if left out")
    parser.add_argument("--tempo", type=int, default=export.TEMPO, help=f"playback speed in beats per minute (default {export.TEMPO})")
    parser.add_argument("--style", choices=["voiced", "block"], default="voiced",
                        help="voiced: four voices with smooth voice leading and held notes (default); block: block chords")
    parser.add_argument("--sound", choices=list(export.SOUNDS), default=export.SOUND, help=f"playback sound (default {export.SOUND})")
    parser.add_argument("--mechanical", action="store_true",
                        help="strict timing: every chord the same length and loudness (default: human-like playback)")
    parser.add_argument("--wav", action="store_true", help="also render the piece to a WAV file with FluidSynth (see musika/audio.py)")
    args = parser.parse_args()
    if not args.argmax and args.temperature <= 0:
        parser.error("--temperature must be above 0 (use --argmax for the most likely token)")

    # the random seed is always stored, so every piece can be generated again exactly
    seed = args.seed if args.seed is not None else int(np.random.default_rng().integers(2**31))
    rng = np.random.default_rng(seed)

    config, vocab, split, model = load_run(args.run)
    fragment, start = seed_fragment(data.load_tokens(), split["test"], config["seq_len"], rng)
    scaled = not config["model"].get("embedding_dim", 0)  # the same input type the run was trained with
    new_tokens = generate(model, vocab, fragment, args.length, args.temperature, args.argmax, rng, scaled)

    # save the MIDI file and a metadata file with everything needed to repeat this piece
    out_dir = Path("outputs") / args.run / "generated"
    out_dir.mkdir(parents=True, exist_ok=True)
    label = f"argmax_seed{seed}" if args.argmax else f"T{args.temperature}_seed{seed}"
    midi_path = out_dir / f"{label}.mid"
    export.write_midi(new_tokens, midi_path, bpm=args.tempo, style=args.style, sound=args.sound,
                      humanize=not args.mechanical, seed=seed)
    metadata = {
        "run": args.run,
        "created": datetime.now().isoformat(timespec="seconds"),
        "seed": seed,
        "temperature": None if args.argmax else args.temperature,
        "argmax": args.argmax,
        "length": args.length,
        "step_quarters": export.STEP,
        "tempo_bpm": args.tempo,
        "style": args.style,
        "sound": args.sound,
        "humanize": not args.mechanical,
        "fragment_start": start,
        "fragment": fragment,
        "generated": new_tokens,
    }
    (out_dir / f"{label}.json").write_text(json.dumps(metadata, indent=2))

    # quick checks: did the MIDI file keep every chord (FR-28), and is the model stuck repeating itself?
    round_trip = export.read_midi_tokens(midi_path) == new_tokens
    print(f"Saved:            {midi_path}")
    print(f"Seed:             {seed}")
    print(f"Different chords: {len(set(new_tokens))} of {len(new_tokens)}")
    print(f"Round-trip check: {'OK' if round_trip else 'MISMATCH'}")

    # audio extension (FR-25 / FR-26): the same MIDI file rendered to sound, saved next to it as .wav
    if args.wav:
        wav = audio.midi_to_wav(midi_path)
        print(f"Audio:            {wav} ({audio.wav_info(wav)['seconds']:.0f} s)")


if __name__ == "__main__":
    main()
