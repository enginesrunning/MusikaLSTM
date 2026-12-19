from music21 import chord, converter, instrument, note, stream, tempo

from musika import data

# every token lasts the same fixed time: the baseline does not learn durations (TBD-4)
STEP = 0.5  # in quarter notes

# default playback speed in beats (quarter notes) per minute: at 40 bpm one chord lasts 0.75 seconds.
# Without a tempo, players use 120 bpm: 4 chords per second, far faster than a chorale is sung.
# Only the sound changes; the chords and every result stay the same.
TEMPO = 40

# lowest MIDI pitch a chord starts from (55 = G3), so chords sit around middle C
LOWEST = 55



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



# put the tokens one after another, STEP quarter notes apart, in a piano part (FR-24)
def tokens_to_stream(tokens, step=STEP, bpm=TEMPO):
    part = stream.Part()
    part.insert(0, instrument.Piano())
    part.insert(0, tempo.MetronomeMark(number=bpm))
    for i, token in enumerate(tokens):
        element = token_to_element(token)
        element.quarterLength = step
        part.insert(i * step, element)
    return stream.Score([part])



# save the tokens as a MIDI file (FR-24)
def write_midi(tokens, path, step=STEP, bpm=TEMPO):
    tokens_to_stream(tokens, step, bpm).write("midi", fp=str(path))



# round trip (FR-28): read a MIDI file back and turn it into tokens exactly like the training data,
# if the result equals what was written, nothing was lost on the way
def read_midi_tokens(path):
    return data.chorale_to_tokens(converter.parse(str(path)))
