import keras
from keras import layers


# many-to-one LSTM: 100 tokens in, a probability for every possible next token out

def build_baseline(seq_len, n_vocab, lstm_layers=3, units=512, dense_units=256, dropout=0.3,
                   recurrent_dropout=0.0, batch_norm=False, embedding_dim=0, layer_norm=False):

    if embedding_dim:
        # experiment E1: the input is the plain token number, and the Embedding layer gives every token
        # its own list of embedding_dim learned numbers. Tokens used in similar places end up with similar lists,
        # so the model learns which chords are related instead of relying on their alphabetical position.
        model = keras.Sequential([keras.Input(shape=(seq_len,), dtype="int32"),
                                  layers.Embedding(n_vocab, embedding_dim)])
    else:
        # Skúli's input (embedding_dim = 0): each token is one number between 0 and 1
        model = keras.Sequential([keras.Input(shape=(seq_len, 1))])

    # stacked LSTM layers, every layer except the last passes on an output for each of the 100 steps
    # (return_sequences=True) so the next LSTM layer can read the whole sequence again
    # The last LSTM layer outputs only its final step: one summary of all 100 tokens

    for i in range(lstm_layers):
        last = i == lstm_layers - 1
        model.add(layers.LSTM(units, return_sequences=not last, recurrent_dropout=recurrent_dropout))

    # dropout switches off a random 30% of the values during training, so the model cannot simply memorise the training data (it fights overfitting)
    # BatchNormalization is in Skúli's design but is OFF by default: with 512-unit LSTMs its running statistics do not match the data at evaluation time, and the model then predicts
    # the same chord for every input (validation accuracy 0%). See the experiment log.
    # LayerNormalization (experiment E4) sits in the same two places. It normalises each example on its own
    # instead of using batch statistics, so it behaves the same in training and in evaluation.

    def normalise():
        if batch_norm:
            model.add(layers.BatchNormalization())
        if layer_norm:
            model.add(layers.LayerNormalization())

    normalise()
    model.add(layers.Dropout(dropout))
    model.add(layers.Dense(dense_units, activation="relu"))
    normalise()
    model.add(layers.Dropout(dropout))

    # output layer: one unit per token in the vocabulary. Softmax turns the scores into probabilities that add up to 1, "how likely is each token to come next".
    model.add(layers.Dense(n_vocab, activation="softmax"))

    # loss: how wrong the prediction is; small when the correct next token got a high probability.
    model.compile(loss="sparse_categorical_crossentropy", optimizer="rmsprop", metrics=["accuracy"])
    return model