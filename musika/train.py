import json
import sys
from pathlib import Path

import keras

from musika import data, models
from musika.config import compute_device


def train(config_path):
    config = json.loads(Path(config_path).read_text())
    name = config["name"]

    # fix all random choices (weight initialisation, dropout, shuffling) for reproducibility
    keras.utils.set_random_seed(config["seed"])

    # 1. data: tokens -> train/validation/test split -> vocabulary -> training examples.
    tokens = data.load_tokens()
    train_ids, val_ids, test_ids = data.split_ids(tokens, config["seed"], config["val_ratio"], config["test_ratio"])
    train_lists = [tokens[i] for i in train_ids]
    if config.get("transpose"):
        train_lists = data.transpose_all(train_lists)  # experiment E5: training chorales in all 12 keys
    vocab = data.build_vocab(train_lists)  # built from training chorales only
    # a model with an Embedding layer reads plain token numbers, the baseline reads scaled ones (experiment E1)
    scaled = not config["model"].get("embedding_dim", 0)
    x_train, y_train = data.make_sequences(train_lists, vocab, config["seq_len"], scaled)
    x_val, y_val = data.make_sequences([tokens[i] for i in val_ids], vocab, config["seq_len"], scaled)



    # 2. save everything needed to reuse or reproduce this run in outputs/<name>/:
    #    the settings, the vocabulary (generation must use the same token numbers) and the split.
    run_dir = Path("outputs") / name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(config, indent=2))
    (run_dir / "vocab.json").write_text(json.dumps(vocab))
    (run_dir / "split.json").write_text(json.dumps({"train": train_ids, "val": val_ids, "test": test_ids}, indent=2))
    checkpoint = Path("checkpoints") / name / "best.keras"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)

    print(f"Device:      {compute_device()}")
    print(f"Chorales:    {len(train_ids)} train, {len(val_ids)} val, {len(test_ids)} test")
    print(f"Vocabulary:  {len(vocab)} tokens")
    print(f"Examples:    {len(x_train)} train, {len(x_val)} val")



    # 3. build the model and train it
    model = models.build_baseline(config["seq_len"], len(vocab), **config["model"])
    model.summary() 
    model.fit(
        x_train, y_train,
        validation_data=(x_val, y_val),  # checked after every epoch, never trained on
        epochs=config["epochs"],          # maximum number of passes over the training data
        batch_size=config["batch_size"],  # examples processed together in one step
        callbacks=[
            # save the model whenever the validation loss reaches a new best
            keras.callbacks.ModelCheckpoint(checkpoint, monitor="val_loss", save_best_only=True),
            # write loss and accuracy of every epoch to a CSV file, for the report's charts
            keras.callbacks.CSVLogger(run_dir / "log.csv"),
            # stop when the validation loss has not improved:
            # from then on the model would only memorise the training data.
            keras.callbacks.EarlyStopping(monitor="val_loss", patience=config["patience"], restore_best_weights=True),
        ],
    )
    print(f"Best model saved to {checkpoint}")

if __name__ == "__main__":
    train(sys.argv[1])