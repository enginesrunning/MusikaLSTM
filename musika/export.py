import argparse
import glob
import itertools
import json
import random
from pathlib import Path

from music21 import chord, converter, instrument, note, stream, tempo

# every token lasts the same fixed time: the baseline does not learn durations (TBD-4)
STEP = 0.5  # in quarter notes

# default playback speed in beats (quarter notes) per minute: at 40 bpm one chord lasts 0.75 seconds.
# Without a tempo, players use 120 bpm: 4 chords per second, far faster than a chorale is sung.
# Only the sound changes; the chords and every result stay the same.
TEMPO = 40

# lowest MIDI pitch a chord starts from in the "block" style (55 = G3), so chords sit around middle C
LOWEST = 55

# "voiced" style: four voices like a chorale, bass to soprano, each in roughly the range Bach writes for it
VOICES = ["Bass", "Tenor", "Alto", "Soprano"]
RANGES = [(40, 62), (48, 67), (55, 74), (60, 81)]  # MIDI pitches (E2–D4, C3–G4, G3–D5, C4–A5)
START = [48, 55, 62, 69]  # where the voices are imagined before the first chord (C3, G3, D4, A4)

# playback sound (organ and choir are closer to how chorales are performed; piano is the default by choice)
SOUNDS = {"piano": instrument.Piano, "organ": instrument.PipeOrgan, "choir": instrument.Choir}
SOUND = "piano"



# ---------------------------------------------------------------- "block" style (the original export)

# turn one token back into something music21 can play (FR-23)
# a token like "9.1.4" only keeps pitch classes (C=0 ... B=11), no octaves,
# so the notes are stacked upwards from LOWEST, each one just above the previous one
def token_to_element(token):
    if "." in token or token.isdigit():
        pitches = []
        for pc in (int(p) for p in token.split(".")):
            start = pitches[-1] + 1 if pitches else LOWEST
            pitches.append(start + (pc - start) % 12)  # next pitch above "start" with this pitch class
        if len(pitches) == 1:
            # one pitch class means all voices sang the same note in different octaves:
            # add the octave, otherwise it would be read back as a single note (FR-28)
            pitches.append(pitches[0] + 12)
        return chord.Chord(pitches)
    return note.Note(token)  # a single note, like "E4"



# every chord as one block, struck again at every step, in one part
def block_stream(tokens, plan, sound):
    part = stream.Part()
    part.insert(0, SOUNDS[sound]())
    for token, offset, length, accent in zip(tokens, plan["offsets"], plan["lengths"], plan["accents"]):
        element = token_to_element(token)
        element.quarterLength = length
        element.volume.velocity = 70 + accent
        part.insert(offset, element)
    return [part]



# ---------------------------------------------------------------- "voiced" style

def pitches_with(pc, low, high):
    return [p for p in range(low, high + 1) if p % 12 == pc]



# choose the four notes (bass, tenor, alto, soprano) of one chord so that, together, the voices move
# as little as possible from the previous chord, which is how chorale voices move (smooth voice leading)
# the bass takes the chord's root; the three upper voices take the other pitch classes, doubling one if needed.
# The token says nothing about octaves or inversions, so this is a choice made for playback only.
def voice_chord(pcs, previous):
    root = chord.Chord([60 + pc for pc in pcs]).root().pitchClass
    rest = list(pcs)
    rest.remove(root)
    # the upper voices must hold every remaining pitch class; with fewer than 3, some are doubled
    uppers = {tuple(sorted(rest + list(extra))): extra
              for extra in itertools.combinations_with_replacement(pcs, 3 - len(rest))}

    best, best_cost = None, None
    for strict in (True, False):  # first with chorale spacing rules, then without, if nothing fits
        for b in pitches_with(root, *RANGES[0]):
            for upper in uppers:
                for t_pc, a_pc, s_pc in set(itertools.permutations(upper)):
                    for t in pitches_with(t_pc, *RANGES[1]):
                        for a in pitches_with(a_pc, *RANGES[2]):
                            for s in pitches_with(s_pc, *RANGES[3]):
                                voicing = (b, t, a, s)
                                if not b < t <= a <= s:
                                    continue
                                if strict and (a - t > 12 or s - a > 12):  # upper voices at most an octave apart
                                    continue
                                cost = sum(abs(v - p) for v, p in zip(voicing, previous))
                                cost += 3 * sum(pc != root for pc in uppers[upper])  # prefer doubling the root
                                if best_cost is None or cost < best_cost:
                                    best, best_cost = voicing, cost
        if best:
            return best
    return best



# four parts; a voice that keeps the same note is HELD instead of struck again,
# as in real chorales (about 40 % of the notes carry over from one chord to the next)
def voiced_stream(tokens, plan, sound):
    voicings, previous = [], START
    for token in tokens:
        previous = voice_chord([int(p) for p in token.split(".")], previous)
        voicings.append(previous)

    parts = []
    for v, name in enumerate(VOICES):
        part = stream.Part()
        part.partName = name
        part.insert(0, SOUNDS[sound]())
        current = None
        for i, voicing in enumerate(voicings):
            # hold the note if this voice stays on it, unless ALL voices stay: then the chord is struck again,
            # otherwise two equal chords in a row would merge into one and the round trip would fail
            all_held = i > 0 and voicing == voicings[i - 1]
            length = plan["lengths"][i]
            if current is not None and voicing[v] == current.pitch.midi and not all_held:
                current.quarterLength += length
            else:
                current = note.Note(voicing[v], quarterLength=length)
                current.volume.velocity = VELOCITY[v] + plan["accents"][i]  # the melody (soprano) a little louder
                part.insert(plan["offsets"][i], current)
        parts.append(part)
    return parts[::-1]  # soprano first, as in a score



# ---------------------------------------------------------------- human-like playback

# loudness (MIDI velocity, 0–127) of each voice: the melody on top a little louder, the inner voices softer
VELOCITY = [70, 60, 62, 78]  # bass, tenor, alto, soprano



# a cadence, the typical end of a chorale phrase where Bach writes a fermata (a pause):
# a major or dominant-seventh chord followed by the chord a fifth below it, e.g. A -> D or A7 -> D
def is_cadence(token, next_token):
    a = chord.Chord([60 + int(p) for p in token.split(".")])
    b = chord.Chord([60 + int(p) for p in next_token.split(".")])
    return (a.commonName in ("major triad", "dominant seventh chord")
            and b.commonName in ("major triad", "minor triad")
            and (a.root().pitchClass - b.root().pitchClass) % 12 == 7)



# how each chord is played: its length, the tempo at that moment and a small accent.
# humanize=False: every chord the same (the mechanical playback).
# humanize=True, like a player: the tempo drifts slightly (within about ±8 %), on-beat chords are a bit stronger,
# the music slows down into a cadence and holds the arriving chord (about 3 times as long, like a fermata).
# Only timing and loudness change: the chords, their order and the round-trip check stay exactly the same.
# The random choices come from the piece's seed, so the same piece always sounds the same.
def performance(tokens, step, bpm, humanize, seed):
    n = len(tokens)
    if not humanize:
        return {"offsets": [i * step for i in range(n)], "lengths": [step] * n, "tempos": [bpm] * n, "accents": [0] * n}
    rng = random.Random(seed)
    chords_only = all("." in t or t.isdigit() for t in tokens)
    cadences, last = set(), -99
    for i in range(1, n):  # i = the chord a cadence arrives on; at most one every 6 chords
        if chords_only and i - last >= 6 and is_cadence(tokens[i - 1], tokens[i]):
            cadences.add(i)
            last = i
    lengths, tempos, accents, drift = [], [], [], 1.0
    for i in range(n):
        drift += rng.gauss(0, 0.02) + 0.2 * (1.0 - drift)  # a slow random wander that keeps returning to the tempo
        drift = min(max(drift, 0.92), 1.08)
        speed, length = drift, step
        if i + 1 in cadences:
            speed *= 0.88  # slowing down into the cadence
        if i in cadences:
            speed, length, drift = 0.8 * drift, 3 * step, 1.0  # hold the arriving chord, then start fresh
        lengths.append(length)
        tempos.append(round(bpm * speed, 1))
        accents.append((6 if i % 2 == 0 else 0) + round(rng.gauss(0, 4)))  # on-beat chords a little stronger
    offsets = [sum(lengths[:i]) for i in range(n)]
    return {"offsets": offsets, "lengths": lengths, "tempos": tempos, "accents": accents}



# ---------------------------------------------------------------- writing and reading MIDI

# save the tokens as a MIDI file (FR-24)
# style "voiced": four voices with smooth voice leading and held notes; "block": the original block chords
def write_midi(tokens, path, step=STEP, bpm=TEMPO, style="voiced", sound=SOUND, humanize=True, seed=0):
    plan = performance(tokens, step, bpm, humanize, seed)
    # tokens the voiced style cannot handle (a single note, or more than 4 pitch classes) fall back to blocks
    blocks = style == "block" or any("." not in t and not t.isdigit() or t.count(".") > 3 for t in tokens)
    parts = block_stream(tokens, plan, sound) if blocks else voiced_stream(tokens, plan, sound)
    current = None
    for offset, bpm_here in zip(plan["offsets"], plan["tempos"]):  # tempo changes go into the first part
        if bpm_here != current:
            parts[0].insert(offset, tempo.MetronomeMark(number=bpm_here))
            current = bpm_here
    stream.Score(parts).write("midi", fp=str(path))



# round trip (FR-28): read a MIDI file back and turn it into tokens the same way as the training data
# (data.chorale_to_tokens: one token at every moment where a note starts, holding every pitch sounding then,
# written in normal order); if the result equals what was written, nothing was lost on the way.
# The notes are first joined across barlines (stripTies): music21 splits a note that crosses a barline into
# two tied halves when it reads a file, and a held cadence chord would otherwise come back as two chords.
def read_midi_tokens(path):
    notes = []
    for part in converter.parse(str(path)).parts:
        for n in part.flatten().stripTies().notes:
            for p in n.pitches:
                notes.append((float(n.offset), float(n.offset + n.quarterLength), p))
    tokens = []
    for onset in sorted({start for start, _, _ in notes}):
        sounding = [p for start, end, p in notes if start <= onset < end]
        if len({p.midi for p in sounding}) == 1:
            tokens.append(str(sounding[0]))  # a single note, like "E4"
        else:
            tokens.append(".".join(str(n) for n in chord.Chord(sounding).normalOrder))
    return tokens



# Usage: export pieces that were already generated again, e.g. with another style, sound or tempo,
# without generating them again (the chords are read from the .json metadata file):
#   python -m musika.export outputs\emb-small\generated\T1.0_seed7.json
#   python -m musika.export outputs\emb-small\generated\*.json --style block --sound organ
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export generated pieces to MIDI again.")
    parser.add_argument("pieces", nargs="+", help=".json metadata files written by musika.generate")
    parser.add_argument("--style", choices=["voiced", "block"], default="voiced")
    parser.add_argument("--sound", choices=list(SOUNDS), default=SOUND)
    parser.add_argument("--tempo", type=int, default=TEMPO)
    parser.add_argument("--mechanical", action="store_true", help="strict timing: every chord the same length and loudness")
    args = parser.parse_args()
    # PowerShell does not expand *.json itself, so the pattern is expanded here
    paths = [Path(p) for pattern in args.pieces for p in (sorted(glob.glob(pattern)) or [pattern])]
    for path in paths:
        meta = json.loads(path.read_text())
        tokens = meta["generated"]
        midi_path = path.with_suffix(".mid")
        write_midi(tokens, midi_path, bpm=args.tempo, style=args.style, sound=args.sound,
                   humanize=not args.mechanical, seed=meta.get("seed", 0))
        ok = read_midi_tokens(midi_path) == tokens
        feel = "mechanical" if args.mechanical else "human-like"
        print(f"{midi_path}  ({args.style}, {args.sound}, {args.tempo} bpm, {feel})  round-trip check: {'OK' if ok else 'MISMATCH'}")
