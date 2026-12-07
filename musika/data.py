from music21 import corpus, stream

VOICES = ["Soprano", "Alto", "Tenor", "Bass"]


def load_chorales():
    chorales = []
    excluded = []
    for path in corpus.getComposer("bach"):                                 #give the paths of all 433 Bach files from music21 lib
        score = corpus.parse(path)
        parts = {part.partName: part for part in score.parts}
        if all(voice in parts for voice in VOICES):                         #if all voices exist build score with only 4 parts, S-A-T-B
            chorale = stream.Score([parts[voice] for voice in VOICES])
            chorale.id = path.stem
            chorales.append(chorale)
        else:
            excluded.append(path.name)
    return chorales, excluded