# MusikaLSTM

An LSTM network that composes four-part harmony in the style of J. S. Bach's chorales.
It learns from the 405 Bach chorales of the music21 corpus to predict the next chord from the previous 32,
composes new pieces with an adjustable **temperature**, and exports them to **MIDI** (four voices, human-like timing)
and **audio** (WAV, synthesised with FluidSynth).
A second, **piano-roll** model handles **polyphony**: it decides every piano key separately on a grid of eighth notes.

All three extensions done:
– Introduce a "temperature" scaling parameter during generation to control creativity vs. pre-
dictability.
– Export the generated sequences to MIDI format and synthesize audio.
– Attempt to add polyphony (multiple notes at once) handling to the generation.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/enginesrunning/MusikaLSTM/blob/master/MusikaLSTM.ipynb)

- **Notebook:** [`MusikaLSTM.ipynb`](MusikaLSTM.ipynb), the step-by-step reproduction (runs in Colab in about 10 minutes)
- **Documents:** [`docs/technical_report.docx`](docs/technical_report.docx) and [`docs/exp_sw_res.docx`](docs/exp_sw_res.docx) (experimental software and results)
- **Final model:** test accuracy 29.0 % top-1, 55.6 % top-5 (13.3 % / 36.5 % for the original tutorial design)
- **Piano-roll model:** next-step F1 70.4 % on the test chorales (55.3 % for repeating the last step)

## 1. Run in Google Colab (easiest)

1. Click the **Open in Colab** badge above.
2. Choose *Runtime → Change runtime type → T4 GPU*.
3. Choose *Runtime → Run all*.

The notebook installs everything, runs a quick training test, loads the trained final model from `pretrained/`,
scores it on the test chorales, generates pieces at four temperatures, plays them, and measures them against real Bach.
It then does the same with the piano-roll model.

## 2. Run locally (Windows)

**Requirements:** Python 3.12; an NVIDIA GPU is optional (training on the CPU is much slower).

```bat
git clone https://github.com/enginesrunning/MusikaLSTM.git
cd MusikaLSTM
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128
python tools\check_env.py
```

The last command prints the Keras, music21 and PySide6 versions and the device the network runs on.
Activate the virtual environment (`.venv\Scripts\activate`) in every new terminal.

**Audio (optional).** Two free downloads, kept out of Git:

1. **FluidSynth:** from [github.com/FluidSynth/fluidsynth/releases](https://github.com/FluidSynth/fluidsynth/releases),
   the file ending in **`-win10-x64.zip`** (not `arm64`). Unzip it into `tools\fluidsynth\`.
2. **SoundFont:** GeneralUser GS from [schristiancollins.com/generaluser.php](https://schristiancollins.com/generaluser.php).
   Put the `.sf2` file into `soundfonts\`.

To use other locations, set the `FLUIDSYNTH` and `SOUNDFONT` environment variables to the two files.

**Notebook:** `pip install notebook`, then `jupyter notebook MusikaLSTM.ipynb`.

## 3. Reproduce the results

All commands run in the project folder with the virtual environment active. Every experiment is one file in `configs/`.

| Step | Command | Produces |
|---|---|---|
| Train one run (5–60 min on a GPU) | `python -m musika.train configs\emb-small-transpose-seq32-e128.json` | `checkpoints\<run>\best.keras`, `outputs\<run>\` (config, vocabulary, split, log) |
| Train all runs of the report | the same command for each of: `baseline`, `embedding`, `emb-dropout50`, `emb-small`, `emb-batchnorm`, `emb-layernorm`, `emb-small-layernorm`, `emb-small-seq32`, `emb-small-transpose`, `emb-small-transpose-seq32`, `emb-small-transpose-seq32-e128`, `emb-small-transpose-seq32-e32`, `emb-transpose-seq32`. The original design (`baseline-batchnorm`) is `baseline.json` with `"batch_norm": true`, a new name, at most 100 epochs and patience 10 | one model per run |
| Training curves | `python -m musika.plots <runs> --no-show` | `results\<run>_training.png`, `results\summary.md` |
| Test scores | `python -m musika.scores <runs> --confusion emb-small-transpose-seq32-e128` | `results\test_scores.md`, `test_accuracy.png`, confusion matrix |
| Compose (temperature) | `python -m musika.generate <run> --temperature 1.0 --seed 7 --wav` (or `--argmax`) | `outputs\<run>\generated\T1.0_seed7.mid`, `.wav`, `.json` |
| Measure generated music | `python -m musika.evaluate <run>` | `results\generation_<run>.md` |
| Re-render saved pieces | `python -m musika.export outputs\<run>\generated\*.json [--style block] [--mechanical]` | MIDI in another style |
| Audio of saved pieces | `python -m musika.audio outputs\<run>\generated\*.mid` | WAV next to each MIDI file |
| Piano roll: train (about 30 min on a GPU) | `python -m musika.pianoroll train configs\pianoroll.json` (quick test: `configs\smoke-pianoroll.json`) | `checkpoints\pianoroll\best.keras`, `outputs\pianoroll\` |
| Piano roll: test scores | `python -m musika.pianoroll test pianoroll` | `results\pianoroll_test_pianoroll.md` |
| Piano roll: compose | `python -m musika.pianoroll generate pianoroll --temperature 1.0 --seed 7 --wav` (or `--argmax`) | `outputs\pianoroll\generated\T1.0_seed7.mid`, `.wav`, `.json` |
| Piano roll: measure | `python -m musika.pianoroll evaluate pianoroll` | `results\pianoroll_generation_pianoroll.md` |
| Report figures | `python -m musika.report_figures` | `results\report\` |

All randomness follows the seeds in the configuration files and on the command line, so results repeat exactly
on the same machine; other GPUs or drivers can change the last digits.

To use the trained final model without training, copy `pretrained\emb-small-transpose-seq32-e128\best.keras` to
`checkpoints\emb-small-transpose-seq32-e128\` and the four other files to `outputs\emb-small-transpose-seq32-e128\`
(the notebook does this for you). The piano-roll model works the same way: `pretrained\pianoroll\best.keras` to
`checkpoints\pianoroll\`, the three other files to `outputs\pianoroll\`.

## 4. Project structure

```
musika/        the engine: data, models, train, scores, plots, generate, evaluate, export, audio, pianoroll, report_figures
configs/       one JSON file per experiment
pretrained/    the trained final model and the piano-roll model, with their run files
results/       tables and figures of the report
docs/          technical report and experimental results document
gui/, main.py  desktop interface (shell only)
tools/         environment check; FluidSynth goes in tools/fluidsynth/ (not in Git)
```

## 5. Credits and use of AI

- Starting point: S. Skúli, *How to Generate Music using a LSTM Neural Network in Keras* (2017),
  code [Classical-Piano-Composer](https://github.com/Skuldur/Classical-Piano-Composer) (MIT licence); re-implemented for Keras 3.
- Data: the Bach chorales of the [music21](https://www.music21.org) corpus.
- Audio: [FluidSynth](https://www.fluidsynth.org) (LGPL) and the GeneralUser GS SoundFont by S. Christian Collins (not included).
- An AI assistant (Claude, Anthropic) was used during the project to explain concepts. The author directed the work, wrote code, ran every experiment and checked the results.
