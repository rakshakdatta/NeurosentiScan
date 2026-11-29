"""Stage 4: turn each window into features and fix the participant-held-out folds.

Run from the repository root:  python scripts/features_sam40.py   (after window_sam40.py)
Each feature is computed from one window alone, so extraction cannot leak.
Anything learned from data (scaling, feature selection) belongs in prepare_fold,
which fits on training rows only.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import welch
from scipy.stats import kurtosis, skew
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SAMPLING_RATE = 128  # Hz
SEED = 42
FOLDS = 5
BANDS = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30), "gamma": (30, 45)}
STATISTICS = ("std", "skew", "kurtosis", "mobility", "complexity")
SOURCES = ("ours", "authors")

WINDOW_DIR = Path("data/windows")
FEATURE_DIR = Path("data/features")
REPORT_DIR = Path("analysis/sam40_features")


def feature_names(channels):
    kinds = [f"log_{band}" for band in BANDS] + [f"rel_{band}" for band in BANDS] + list(STATISTICS)
    return [f"{channel}_{kind}" for channel in channels for kind in kinds]


def extract_features(X):
    """(windows, channels, samples) -> (windows, channels * 15)."""
    freqs, psd = welch(X, fs=SAMPLING_RATE, nperseg=2 * SAMPLING_RATE, axis=-1)
    power = np.stack([psd[..., (freqs >= low) & (freqs < high)].sum(axis=-1)
                      for low, high in BANDS.values()], axis=-1)
    log_power = np.log10(power + 1e-12)
    relative = power / (power.sum(axis=-1, keepdims=True) + 1e-12)

    # Hjorth parameters describe how fast and how irregular the signal is
    first = np.diff(X, axis=-1)
    second = np.diff(first, axis=-1)
    mobility = np.sqrt(first.var(axis=-1) / (X.var(axis=-1) + 1e-12))
    first_mobility = np.sqrt(second.var(axis=-1) / (first.var(axis=-1) + 1e-12))
    statistics = np.stack([X.std(axis=-1), skew(X, axis=-1), kurtosis(X, axis=-1),
                           mobility, first_mobility / (mobility + 1e-12)], axis=-1)

    features = np.concatenate([log_power, relative, statistics], axis=-1)
    return features.reshape(len(X), -1).astype("float32")


def participant_folds(y, participants, folds=FOLDS, seed=SEED):
    """Yield (train rows, test rows); a participant is never on both sides."""
    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    yield from splitter.split(np.zeros(len(y)), y, participants)


def prepare_fold(X, y, train, test, k=None):
    """Fit scaling (and optionally selection of k features) on training rows only."""
    steps = [("scale", StandardScaler())]
    if k is not None:
        steps.append(("select", SelectKBest(f_classif, k=k)))
    pipeline = Pipeline(steps)
    return pipeline.fit_transform(X[train], y[train]), pipeline.transform(X[test])


def main():
    channels = [line.split()[-1] for line in Path("data/Coordinates.locs").read_text().splitlines()
                if line.strip()]
    names = feature_names(channels)
    FEATURE_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    for source in SOURCES:
        path = WINDOW_DIR / f"{source}.npz"
        if not path.exists():
            raise SystemExit("No windows found. Run scripts/window_sam40.py first.")
        data = np.load(path)
        print(f"Extracting {source} features...", flush=True)
        X = extract_features(data["X"].astype("float64"))
        if X.shape[1] != len(names) or not np.isfinite(X).all():
            raise ValueError("Features are incomplete or not finite.")
        y, participants = data["y"], data["participant"]
        np.savez(FEATURE_DIR / f"{source}.npz", X=X, y=y, participant=participants,
                 names=np.array(names))
        print(f"  shape {X.shape} (windows, features)")

    rows = []
    for fold, (train, test) in enumerate(participant_folds(y, participants), start=1):
        shared = np.intersect1d(participants[train], participants[test])
        if shared.size:
            raise ValueError("A participant appears in both training and test data.")
        rows.append({"fold": fold,
                     "train_participants": len(np.unique(participants[train])),
                     "test_participants": " ".join(map(str, np.unique(participants[test]))),
                     "train_windows": len(train), "test_windows": len(test),
                     "test_stress_share": y[test].mean()})
    folds = pd.DataFrame(rows)

    folds.to_csv(REPORT_DIR / "folds.csv", index=False)
    pd.DataFrame({"feature": names}).to_csv(REPORT_DIR / "features.csv", index=False)

    print("\nParticipant-held-out folds:\n", folds.to_string(index=False), sep="")
    print(f"\nSaved features to {FEATURE_DIR} and tables to {REPORT_DIR}")


if __name__ == "__main__":
    main()
