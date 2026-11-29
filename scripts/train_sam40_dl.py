import argparse
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

try:
    from scripts.features_sam40 import FOLDS, SEED, SOURCES
    from scripts.train_sam40_ml import score, split
except ImportError:
    from features_sam40 import FOLDS, SEED, SOURCES
    from train_sam40_ml import score, split

MODELS = ("mlp", "cnn", "lstm", "bilstm", "cnn_lstm", "eegnet", "transformer")
PROTOCOLS = ("random", "participant")
EPOCHS, PATIENCE, BATCH = 30, 5, 64
VALIDATION_PARTICIPANTS = 6

WINDOW_DIR = Path("data/windows")
FEATURE_DIR = Path("data/features")
CACHE_DIR = Path("data/predictions/dl")
REPORT_DIR = Path("analysis/sam40_dl")


def validation_split(train, y, participants, protocol, seed=SEED):
    if protocol == "random":
        return train_test_split(train, test_size=0.2, stratify=y[train], random_state=seed)
    people = np.unique(participants[train])
    held = np.random.default_rng(seed).choice(people, VALIDATION_PARTICIPANTS, replace=False)
    is_held = np.isin(participants[train], held)
    return train[~is_held], train[is_held]


def normalise(X, fit):
    axes = (0, 1) if X.ndim == 3 else 0
    mean = X[fit].mean(axis=axes, keepdims=True)
    std = X[fit].std(axis=axes, keepdims=True)
    return ((X - mean) / (std + 1e-8)).astype("float32")


def build_model(name, input_shape):
    import keras
    from keras import layers

    inputs = keras.Input(shape=input_shape)
    if name == "mlp":
        x = layers.Dense(64, activation="relu")(inputs)
        x = layers.Dropout(0.5)(x)
        x = layers.Dense(32, activation="relu")(x)
    elif name == "cnn":
        x = layers.Conv1D(32, 7, padding="same", activation="relu")(inputs)
        x = layers.MaxPooling1D(4)(x)
        x = layers.Conv1D(64, 5, padding="same", activation="relu")(x)
        x = layers.MaxPooling1D(4)(x)
        x = layers.GlobalAveragePooling1D()(x)
    elif name in ("lstm", "bilstm"):
        x = layers.Reshape((input_shape[0] // 16, 16 * input_shape[1]))(inputs)
        recurrent = layers.LSTM(48)
        x = (layers.Bidirectional(recurrent) if name == "bilstm" else recurrent)(x)
    elif name == "cnn_lstm":
        x = layers.Conv1D(32, 7, padding="same", activation="relu")(inputs)
        x = layers.MaxPooling1D(4)(x)
        x = layers.Conv1D(32, 5, padding="same", activation="relu")(x)
        x = layers.MaxPooling1D(4)(x)
        x = layers.LSTM(32)(x)
    elif name == "eegnet":
        samples, channels = input_shape
        x = layers.Permute((2, 1))(inputs)
        x = layers.Reshape((channels, samples, 1))(x)
        x = layers.Conv2D(8, (1, 64), padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.DepthwiseConv2D((channels, 1), depth_multiplier=2, use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("elu")(x)
        x = layers.AveragePooling2D((1, 4))(x)
        x = layers.Dropout(0.5)(x)
        x = layers.SeparableConv2D(16, (1, 16), padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("elu")(x)
        x = layers.AveragePooling2D((1, 8))(x)
        x = layers.Flatten()(x)
    elif name == "transformer":
        x = layers.Conv1D(32, 16, strides=16)(inputs)
        tokens = x.shape[1]
        positions = layers.Embedding(tokens, 32)(keras.ops.arange(tokens))
        x = x + positions
        for _ in range(2):
            attended = layers.MultiHeadAttention(num_heads=4, key_dim=8, dropout=0.1)(
                *[layers.LayerNormalization()(x)] * 2)
            x = layers.Add()([x, attended])
            hidden = layers.Dense(64, activation="gelu")(layers.LayerNormalization()(x))
            x = layers.Add()([x, layers.Dense(32)(layers.Dropout(0.1)(hidden))])
        x = layers.GlobalAveragePooling1D()(x)
    else:
        raise ValueError(f"Unknown model: {name}")
    x = layers.Dropout(0.3)(x)
    model = keras.Model(inputs, layers.Dense(2, activation="softmax")(x))
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy")
    return model


def train_fold(name, X, y, fit, validation, test, epochs):
    import keras

    keras.backend.clear_session()
    keras.utils.set_random_seed(SEED)
    X = normalise(X, fit)
    model = build_model(name, X.shape[1:])
    weights = {label: len(fit) / (2 * np.sum(y[fit] == label)) for label in (0, 1)}
    stop = keras.callbacks.EarlyStopping(patience=PATIENCE, restore_best_weights=True)
    history = model.fit(X[fit], y[fit], validation_data=(X[validation], y[validation]),
                        epochs=epochs, batch_size=BATCH, class_weight=weights,
                        callbacks=[stop], verbose=0)
    predicted = model.predict(X[test], batch_size=256, verbose=0).argmax(axis=1)
    return predicted, len(history.history["loss"])


def load(source):
    windows, features = WINDOW_DIR / f"{source}.npz", FEATURE_DIR / f"{source}.npz"
    if not windows.exists() or not features.exists():
        raise SystemExit("Run scripts/window_sam40.py and scripts/features_sam40.py first.")
    data = np.load(windows)
    raw = data["X"].transpose(0, 2, 1)
    return raw, np.load(features)["X"], data["y"], data["participant"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--sources", nargs="+", choices=SOURCES, default=SOURCES)
    parser.add_argument("--protocols", nargs="+", choices=PROTOCOLS, default=PROTOCOLS)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--trial", action="store_true", help="time one fold per model and stop")
    parser.add_argument("--fresh", action="store_true", help="retrain folds that were already saved")
    args = parser.parse_args()
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    started = time.time()

    if args.trial:
        raw, features, y, participants = load("ours")
        train, test = next(split("participant", y, participants))
        fit, validation = validation_split(train, y, participants, "participant")
        total = 0
        for name in args.models:
            begin = time.time()
            predicted, epochs = train_fold(name, features if name == "mlp" else raw, y,
                                           fit, validation, test, args.epochs)
            seconds = time.time() - begin
            total += seconds
            scores, _ = score(y[test], predicted, participants[test])
            print(f"{name:12} {seconds:6.0f}s  {epochs:2d} epochs  fold-1 macro F1 {scores['macro_f1']:.3f}",
                  flush=True)
        runs = FOLDS * len(args.sources) * len(args.protocols)
        print(f"\nRough time for the full run: {total * runs / 3600:.1f} hours "
              f"({runs * len(args.models)} training runs)")
        return

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    rows, person_rows = [], []
    for source in args.sources:
        raw, features, y, participants = load(source)
        for name in args.models:
            for protocol in args.protocols:
                predicted = np.full(len(y), -1)
                begin = time.time()
                for fold, (train, test) in enumerate(split(protocol, y, participants), start=1):
                    saved = CACHE_DIR / f"{source}_{name}_{protocol}_fold{fold}_e{args.epochs}.npy"
                    if saved.exists() and not args.fresh:
                        predicted[test] = np.load(saved)
                        continue
                    fit, validation = validation_split(train, y, participants, protocol)
                    predicted[test], _ = train_fold(name, features if name == "mlp" else raw, y,
                                                    fit, validation, test, args.epochs)
                    np.save(saved, predicted[test])
                scores, per_person = score(y, predicted, participants)
                values = list(per_person.values())
                rows.append({"source": source, "model": name, "protocol": protocol, **scores,
                             "participant_f1_mean": np.mean(values),
                             "participant_f1_std": np.std(values, ddof=1)})
                person_rows += [{"source": source, "model": name, "protocol": protocol,
                                 "participant": person, "macro_f1": value}
                                for person, value in per_person.items()]
                pd.DataFrame(rows).to_csv(REPORT_DIR / "metrics.csv", index=False)
                pd.DataFrame(person_rows).to_csv(REPORT_DIR / "per_participant.csv", index=False)
                print(f"{source:8} {name:12} {protocol:12} macro F1 {scores['macro_f1']:.3f}"
                      f"  ({(time.time() - begin) / 60:.1f} min)", flush=True)

    table = pd.DataFrame(rows).pivot(index=["source", "model"], columns="protocol", values="macro_f1")
    print("\nMacro F1 by split:\n", table.round(3).to_string(), sep="")
    print(f"\nTotal time: {(time.time() - started) / 60:.1f} minutes. Report saved to {REPORT_DIR}")


if __name__ == "__main__":
    main()
