import os
os.environ["KERAS_BACKEND"] = "torch"   # must be set BEFORE importing keras

import numpy as np
import keras
import music21
import PySide6

print("Keras version:  ", keras.__version__)
print("Keras backend:  ", keras.config.backend())
print("music21 version:", music21.__version__)
print("PySide6 version:", PySide6.__version__)

# A tiny LSTM, just to prove everything works together
model = keras.Sequential([
    keras.Input(shape=(100, 1)),        # 100 notes in, 1 number per note
    keras.layers.LSTM(64),              # the LSTM layer
    keras.layers.Dense(10, activation="softmax"),  # pick 1 of 10 possible notes
])

fake_notes = np.random.rand(32, 100, 1).astype("float32")  # 32 fake examples
output = model(fake_notes)

print("Output shape:   ", tuple(output.shape))
print("Ran on:         ", output.device)