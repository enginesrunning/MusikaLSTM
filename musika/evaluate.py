import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from musika import data

RESULTS = Path("results")



# music statistics of one piece (start of the evaluation step, FR-37…FR-40)
# distinct: how many different chords the piece uses
# top3: share of the piece taken by its 3 most common chords (high = stuck on a few chords)
# repeated: share of 4-chord patterns that already appeared earlier in the piece (high = loops)
# bach_moves: share of chord-to-chord moves that Bach also makes somewhere in the training chorales, in any key
#             (low = the piece uses progressions Bach never wrote)
def describe(tokens, known_moves, n=4):
    patterns = [tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]
    moves = list(zip(tokens, tokens[1:]))
    return {
        "distinct": len(set(tokens)),
        "top3": sum(count for _, count in Counter(tokens).most_common(3)) / len(tokens),
        "repeated": 1 - len(set(patterns)) / len(patterns),
        "bach_moves": sum(move in known_moves for move in moves) / len(moves),
    }



# every chord-to-chord move that occurs in the training chorales of the run, transposed into all 12 keys:
# D -> G in D major is the same move as C -> F in C major. Counting the original keys only would mark a correct
# progression as "not Bach" just because the piece has moved to a key that no training chorale is written in.
def training_moves(run):
    split = json.loads((Path("outputs") / run / "split.json").read_text())
    tokens = data.load_tokens()
    chorales = data.transpose_all(tokens[chorale_id] for chorale_id in split["train"])
    return {move for t in chorales for move in zip(t, t[1:])}



# real Bach for comparison: many stretches of the same length cut from the TEST chorales
# (joined like in training); the result is the average over all stretches, plus the 10th–90th percentile range
def bach_reference(run, length, known_moves, stretches=500, seed=0):
    split = json.loads((Path("outputs") / run / "split.json").read_text())
    tokens = data.load_tokens()
    joined = [token for chorale_id in split["test"] for token in tokens[chorale_id]]
    rng = np.random.default_rng(seed)  # fixed seed: the same stretches every time
    stats = [describe(joined[s:s + length], known_moves) for s in rng.integers(0, len(joined) - length + 1, stretches)]
    return {key: (np.mean([s[key] for s in stats]), np.percentile([s[key] for s in stats], [10, 90]))
            for key in stats[0]}



# one row per generated piece in outputs/<run>/generated/, then one Bach row per piece length
def evaluate(run):
    known_moves = training_moves(run)
    rows = []
    for path in sorted((Path("outputs") / run / "generated").glob("*.json")):
        meta = json.loads(path.read_text())
        stats = describe(meta["generated"], known_moves)
        rows.append({
            "piece": path.stem,
            "temperature": "argmax" if meta["argmax"] else meta["temperature"],
            "seed": meta["seed"],
            "length": len(meta["generated"]),
            "distinct_chords": stats["distinct"],
            "top3_share_%": round(100 * stats["top3"], 1),
            "repeated_4chord_patterns_%": round(100 * stats["repeated"], 1),
            "bach_moves_%": round(100 * stats["bach_moves"], 1),
        })
    # order: argmax first, then rising temperature
    rows.sort(key=lambda r: (r["temperature"] != "argmax", r["temperature"] if r["temperature"] != "argmax" else 0, r["seed"]))

    for length in sorted({r["length"] for r in rows}):
        ref = bach_reference(run, length, known_moves)
        fmt = lambda key, scale=1: f"{scale * ref[key][0]:.1f} ({scale * ref[key][1][0]:.0f}–{scale * ref[key][1][1]:.0f})"
        rows.append({
            "piece": "Bach test chorales (mean, 10–90% range)",
            "temperature": "–", "seed": "–", "length": length,
            "distinct_chords": fmt("distinct"),
            "top3_share_%": fmt("top3", 100),
            "repeated_4chord_patterns_%": fmt("repeated", 100),
            "bach_moves_%": fmt("bach_moves", 100),
        })
    return rows



# save the table as CSV (for the report) and Markdown (for viewing), like plots.py does for training
def write_table(run, rows):
    RESULTS.mkdir(exist_ok=True)
    columns = list(rows[0])
    with open(RESULTS / f"generation_{run}.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    lines += ["| " + " | ".join(str(r[c]) for c in columns) + " |" for r in rows]
    (RESULTS / f"generation_{run}.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    print("\n".join(lines))


# Usage:
#   python -m musika.evaluate baseline   -> statistics of every piece in outputs/baseline/generated/
if __name__ == "__main__":
    run = sys.argv[1] if len(sys.argv) > 1 else "baseline"
    write_table(run, evaluate(run))
    print(f"Saved results/generation_{run}.csv and .md")
