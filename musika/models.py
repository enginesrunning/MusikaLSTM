import keras
from keras import layers


# baseline many-to-one LSTM: 100 tokens in, a probability for every possible next token out
def build_baseline(seq_len, n_vocab, lstm_layers=3, units=512, dense_units=256, dropout=0.3, recurrent_dropout=0.0):

    model = keras.Sequential([keras.Input(shape=(seq_len, 1))])

    # stacked LSTM layers; every layer except the last passes on an output for each of the 100 steps
    # (return_sequences=True) so the next LSTM layer can read the whole sequence again
    for i in range(lstm_layers):
        last = i == lstm_layers - 1
        model.add(layers.LSTM(units, return_sequences=not last, recurrent_dropout=recurrent_dropout))


    model.add(layers.BatchNormalization())
    model.add(layers.Dropout(dropout))
    model.add(layers.Dense(dense_units, activation="relu"))
    model.add(layers.BatchNormalization())
    model.add(layers.Dropout(dropout))

    # output layer. 
    # softmax turns the scores into probabilities that add up to 1,"how likely is each token to come next".
    model.add(layers.Dense(n_vocab, activation="softmax"))


    # token number instead of a one-hot list. RMSprop is the optimiser that adjusts the weights.
    model.compile(loss="sparse_categorical_crossentropy", optimizer="rmsprop", metrics=["accuracy"])
    return model