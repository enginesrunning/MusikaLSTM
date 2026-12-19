import functools
import json
import random
from pathlib import Path

import numpy as np
from music21 import chord, corpus, note, stream

# four singing voices of a Bach chorale
VOICES = ["Soprano", "Alto", "Tenor", "Bass"]

# result to reading all chorales with music21 is saved here
CACHE = Path("cache/tokens.json")



# load every Bach chorale that comes with music21 and keep only the four voices
# return the kept chorales and the names of the excluded files
def load_chorales():
    chorales = []
    excluded = []
    for path in corpus.getComposer("bach"):
        score = corpus.parse(path)
        parts = {part.partName: part for part in score.parts}
        if all(voice in parts for voice in VOICES):
            # score with only the four voices, always in S-A-T-B order
            chorale = stream.Score([parts[voice] for voice in VOICES])
            chorale.id = path.stem
            chorales.append(chorale)
        else:
            excluded.append(path.name)
    return chorales, excluded



# turn one chorale into a list of tokens, the "words" the model learns
# octaves and note lengths are not kept: this is the baseline's known limitation.
def chorale_to_tokens(chorale):
    tokens = []
    for element in chorale.chordify().flatten().notes: 
        # chordify() stacks the four voices into one chord for every moment where a note starts
        if element.isChord:
            tokens.append(".".join(str(n) for n in element.normalOrder))
            # each chord is written as its pitch classes in normal order (C=0, C#=1, ... B=11)
        else:
            tokens.append(str(element.pitch))  # a single note, like "E4" (rare in chorales)
    return tokens



# load tokens from cache if not null
def load_tokens(cache=CACHE):
    if cache.exists():
        return json.loads(cache.read_text())["chorales"]
    chorales, excluded = load_chorales()
    tokens = {chorale.id: chorale_to_tokens(chorale) for chorale in chorales}
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps({"chorales": tokens, "excluded": excluded}))
    return tokens



# transpose one token by k semitones (experiment E5, data augmentation)
# the pitch classes are shifted and put back into normal order by music21, exactly as chorale_to_tokens writes them
# (simply adding k is not enough: for symmetric chords such as diminished sevenths the normal order starts elsewhere)
@functools.lru_cache(maxsize=None)
def transpose_token(token, k):
    if "." not in token and not token.isdigit():
        return str(note.Note(token).transpose(k).pitch)  # a single note, like "E4"
    pcs = [(int(p) + k) % 12 for p in token.split(".")]
    return ".".join(str(n) for n in chord.Chord([60 + pc for pc in pcs]).normalOrder)



# every chorale in all 12 keys: 12 times more training data, and the model sees that a progression
# is the same in every key (D -> G behaves like C -> F). Only used for the TRAINING chorales.
def transpose_all(token_lists):
    return [[transpose_token(token, k) for token in tokens] for tokens in token_lists for k in range(12)]



# split the chorales into training, validation and test sets
# the model is always tested on music it has not seen (whole chorales are split)
def split_ids(ids, seed, val_ratio, test_ratio):
    ids = sorted(ids)  # sort first so the result does not depend on the order music21 returns files in
    random.Random(seed).shuffle(ids)
    n_val = round(len(ids) * val_ratio)
    n_test = round(len(ids) * test_ratio)
    return ids[n_val + n_test:], ids[:n_val], ids[n_val:n_val + n_test]  # train, validation, test



# the vocabulary
# "<unk>" (number 0) stands for any token that appears in validation/test but never in training.
def build_vocab(token_lists):
    return ["<unk>"] + sorted({token for tokens in token_lists for token in tokens})



# cut the token lists into training examples: 100 tokens in -> the next token out
# all chorales of a set are joined into one long stream and the window slides along it one step at a time
# scaled=True: Skúli's input, one number between 0 and 1 per token, shape (examples, 100, 1)
# scaled=False: the plain token numbers, shape (examples, 100), for a model with an Embedding layer (experiment E1)
def make_sequences(token_lists, vocab, seq_len, scaled=True):
    index = {token: i for i, token in enumerate(vocab)}  # token -> number
    numbers = np.array([index.get(token, 0) for tokens in token_lists for token in tokens])
    # every run of seq_len + 1 consecutive numbers: the first seq_len are the input, the last one is the answer

    windows = np.lib.stride_tricks.sliding_window_view(numbers, seq_len + 1)

    if scaled:
        x = (windows[:, :-1] / len(vocab)).astype("float32")[..., np.newaxis]
    else:
        x = windows[:, :-1].astype("int32")
    # ans: num of next token
    y = np.array(windows[:, -1])
    return x, y