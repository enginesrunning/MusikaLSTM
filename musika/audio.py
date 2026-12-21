import argparse
import glob
import os
import shutil
import subprocess
import wave
from pathlib import Path

import numpy as np


# Audio synthesis (assignment extension 2, FR-25 / FR-26): a MIDI file is played through FluidSynth, a free
# software synthesizer, using a SoundFont (a bank of recorded instrument samples), and written to a WAV file.
# Nothing here is learned: the LSTM chooses the chords, export.py turns them into a MIDI performance,
# and this module only renders that performance as sound.

SAMPLE_RATE = 44100  # CD quality
GAIN = 1.2  # FluidSynth's default gain (0.2) is very quiet; 1.2 peaks at about half of full scale for four piano voices


# FluidSynth is looked for in this order: the FLUIDSYNTH environment variable, the project's tools\fluidsynth\ folder
# (git-ignored), then the PATH
def find_fluidsynth():
    candidates = [os.environ.get("FLUIDSYNTH")]
    candidates += glob.glob("tools/fluidsynth/**/fluidsynth.exe", recursive=True)
    candidates += glob.glob("tools/fluidsynth/**/fluidsynth", recursive=True)
    candidates.append(shutil.which("fluidsynth"))
    for path in candidates:
        if path and Path(path).is_file():
            return str(path)
    raise FileNotFoundError("FluidSynth not found: unzip it into tools\\fluidsynth\\ "
                            "or set the FLUIDSYNTH environment variable to fluidsynth.exe")


# the SoundFont: the SOUNDFONT environment variable, else the first .sf2 file in the project's soundfonts\ folder
def find_soundfont():
    candidates = [os.environ.get("SOUNDFONT")] + sorted(glob.glob("soundfonts/*.sf2"))
    for path in candidates:
        if path and Path(path).is_file():
            return str(path)
    raise FileNotFoundError("no SoundFont found: put a .sf2 file into soundfonts\\ "
                            "or set the SOUNDFONT environment variable")


# render one MIDI file to WAV (by default next to it, same name); returns the WAV path
# -n -i: no MIDI keyboard and no interactive shell; -F: render to a file as fast as possible instead of playing;
# -q: no welcome text. Options must come before the SoundFont and the MIDI file.
def midi_to_wav(midi_path, wav_path=None, soundfont=None, gain=GAIN, rate=SAMPLE_RATE):
    midi_path = Path(midi_path)
    wav_path = Path(wav_path) if wav_path else midi_path.with_suffix(".wav")
    command = [find_fluidsynth(), "-n", "-i", "-q", "-F", str(wav_path), "-T", "wav", "-r", str(rate),
               "-g", str(gain), soundfont or find_soundfont(), str(midi_path)]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0 or not wav_path.is_file():
        raise RuntimeError(f"FluidSynth failed on {midi_path}:\n{result.stderr or result.stdout}")
    info = wav_info(wav_path)
    if info["peak"] == 0:
        raise RuntimeError(f"{wav_path} is silent: check that the SoundFont has a piano (General MIDI program 0)")
    return wav_path


# length and loudness of a WAV file, to check that the rendering worked (FluidSynth writes 16-bit samples)
def wav_info(wav_path):
    with wave.open(str(wav_path), "rb") as w:
        rate, channels, width = w.getframerate(), w.getnchannels(), w.getsampwidth()
        frames = w.readframes(w.getnframes())
    samples = np.frombuffer(frames, dtype="<i2") if width == 2 else np.frombuffer(frames, dtype=np.uint8)
    peak = float(np.abs(samples.astype(np.int32)).max()) / 32768 if width == 2 and samples.size else 0.0
    return {"seconds": samples.size / channels / rate, "rate": rate, "channels": channels, "peak": peak}


# CLI: render saved MIDI files without generating again, e.g.
#   python -m musika.audio outputs\emb-small-transpose-seq32-e128\generated\*.mid
# (Windows' cmd does not expand *, so the pattern is expanded here)
def main():
    parser = argparse.ArgumentParser(description="Render MIDI files to WAV with FluidSynth.")
    parser.add_argument("midi", nargs="+", help="MIDI files or patterns such as outputs\\<run>\\generated\\*.mid")
    parser.add_argument("--soundfont", help="path to a .sf2 file (default: SOUNDFONT or soundfonts\\*.sf2)")
    parser.add_argument("--gain", type=float, default=GAIN, help=f"output volume (default {GAIN})")
    args = parser.parse_args()
    paths = sorted({p for pattern in args.midi for p in (glob.glob(pattern) or [pattern])})
    soundfont = args.soundfont or find_soundfont()
    print(f"FluidSynth: {find_fluidsynth()}")
    print(f"SoundFont:  {soundfont}")
    for path in paths:
        wav = midi_to_wav(path, soundfont=soundfont, gain=args.gain)
        info = wav_info(wav)
        print(f"{wav}  {info['seconds']:.0f} s, {info['rate']} Hz, {info['channels']} channels, peak {info['peak']:.2f}")


if __name__ == "__main__":
    main()
