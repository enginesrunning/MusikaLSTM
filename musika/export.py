import argparse
import glob
import itertools
import json
from pathlib import Path

from music21 import chord, converter, instrument, note, stream, tempo

from musika import data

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
def block_stream(tokens, step, sound):
    part = stream.Part()
    part.insert(0, SOUNDS[sound]())
    for i, token in enumerate(tokens):
        element = token_to_element(token)
        element.quarterLength = step
        part.insert(i * step, element)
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
def voiced_stream(tokens, step, sound):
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
            if current is not None and voicing[v] == current.pitch.midi and not all_held:
                current.quarterLength += step
            else:
                current = note.Note(voicing[v], quarterLength=step)
                part.insert(i * step, current)
        parts.append(part)
    return parts[::-1]  # soprano first, as in a score



# ---------------------------------------------------------------- writing and reading MIDI

# save the tokens as a MIDI file (FR-24)
# style "voiced": four voices with smooth voice leading and held notes; "block": the original block chords
def write_midi(tokens, path, step=STEP, bpm=TEMPO, style="voiced", sound=SOUND):
    # tokens the voiced style cannot handle (a single note, or more than 4 pitch classes) fall back to blocks
    blocks = style == "block" or any("." not in t and not t.isdigit() or t.count(".") > 3 for t in tokens)
    parts = block_stream(tokens, step, sound) if blocks else voiced_stream(tokens, step, sound)
    parts[0].insert(0, tempo.MetronomeMark(number=bpm))
    stream.Score(parts).write("midi", fp=str(path))



# round trip (FR-28): read a MIDI file back and turn it into tokens exactly like the training data,
# if the result equals what was written, nothing was lost on the way
def read_midi_tokens(path):
    return data.chorale_to_tokens(converter.parse(str(path)))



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
    args = parser.parse_args()
    # PowerShell does not expand *.json itself, so the pattern is expanded here
    paths = [Path(p) for pattern in args.pieces for p in (sorted(glob.glob(pattern)) or [pattern])]
    for path in paths:
        tokens = json.loads(path.read_text())["generated"]
        midi_path = path.with_suffix(".mid")
        write_midi(tokens, midi_path, bpm=args.tempo, style=args.style, sound=args.sound)
        ok = read_midi_tokens(midi_path) == tokens
        print(f"{midi_path}  ({args.style}, {args.sound}, {args.tempo} bpm)  round-trip check: {'OK' if ok else 'MISMATCH'}")
