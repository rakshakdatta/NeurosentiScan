"""Stage 5: classical models on the SAM 40 features.

Run from the repository root:  python scripts/train_sam40_ml.py   (after features_sam40.py)
Every model is scored twice with 5 folds:
  random       windows are shuffled, so one person can be in training and testing
  participant  each person is entirely in training or entirely in testing
The gap between the two shows how much a random split flatters a model.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold

try:  # imported as a package by the tests, or run directly as a script
    from scripts.benchmark import ML_MODELS, classical_model
    from scripts.features_sam40 import FOLDS, SEED, SOURCES, participant_folds
except ImportError:
    from benchmark import ML_MODELS, classical_model
    from features_sam40 import FOLDS, SEED, SOURCES, participant_folds

MODELS = ML_MODELS + ("lightgbm",)
FEATURE_DIR = Path("data/features")
PREDICTION_DIR = Path("data/predictions")
REPORT_DIR = Path("analysis/sam40_ml")


def make_model(name):
    if name == "lightgbm":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(n_estimators=100, random_state=SEED, n_jobs=2, verbose=-1)
    # Scaling and feature selection are inside these pipelines, so they fit on training rows only
    return classical_model(name)


def split(protocol, y, participants):
    if protocol == "participant":
        return participant_folds(y, participants)
    return StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED).split(y, y)


def out_of_fold(name, protocol, X, y, participants):
    """Predict every window with a model that did not train on that window."""
    predictions = np.full(len(y), -1)
    for train, test in split(protocol, y, participants):
        predictions[test] = make_model(name).fit(X[train], y[train]).predict(X[test])
    return predictions


def score(actual, predicted, participants):
    per_person = {int(person): f1_score(actual[participants == person], predicted[participants == person],
                                        average="macro", labels=[0, 1], zero_division=0)
                  for person in np.unique(participants)}
    return {"accuracy": accuracy_score(actual, predicted),
            "macro_f1": f1_score(actual, predicted, average="macro"),
            "relaxed_recall": float(np.mean(predicted[actual == 0] == 0)),
            "stress_recall": float(np.mean(predicted[actual == 1] == 1))}, per_person


def plot(metrics):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True, layout="constrained")
    for axis, source in zip(axes, SOURCES):
        table = metrics[metrics["source"] == source].pivot(index="model", columns="protocol",
                                                           values="macro_f1")
        table.sort_values("participant").plot.barh(ax=axis, width=0.8)
        axis.set(title=f"{source} cleaning", xlabel="macro F1", ylabel="", xlim=(0, 1))
    fig.savefig(REPORT_DIR / "random_vs_participant.png", dpi=140)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    args = parser.parse_args()
    if "lightgbm" in args.models:
        import lightgbm  # noqa: F401  fail now, not after training the other models

    PREDICTION_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    rows, person_rows = [], []
    started = time.time()

    for source in SOURCES:
        path = FEATURE_DIR / f"{source}.npz"
        if not path.exists():
            raise SystemExit("No features found. Run scripts/features_sam40.py first.")
        data = np.load(path)
        X, y, participants = data["X"], data["y"], data["participant"]
        saved = {"actual": y, "participant": participants}
        for name in args.models:
            for protocol in ("random", "participant"):
                begin = time.time()
                predicted = out_of_fold(name, protocol, X, y, participants)
                scores, per_person = score(y, predicted, participants)
                saved[f"{name}_{protocol}"] = predicted
                rows.append({"source": source, "model": name, "protocol": protocol, **scores})
                person_rows += [{"source": source, "model": name, "protocol": protocol,
                                 "participant": person, "macro_f1": value}
                                for person, value in per_person.items()]
                print(f"{source:8} {name:18} {protocol:12} macro F1 {scores['macro_f1']:.3f}"
                      f"  ({time.time() - begin:.0f}s)", flush=True)
        pd.DataFrame(saved).to_csv(PREDICTION_DIR / f"ml_{source}.csv", index=False)

    metrics = pd.DataFrame(rows)
    people = pd.DataFrame(person_rows)
    spread = people.groupby(["source", "model", "protocol"])["macro_f1"].agg(
        participant_f1_mean="mean", participant_f1_std="std").reset_index()
    metrics = metrics.merge(spread, on=["source", "model", "protocol"], validate="one_to_one")

    metrics.to_csv(REPORT_DIR / "metrics.csv", index=False)
    people.to_csv(REPORT_DIR / "per_participant.csv", index=False)
    plot(metrics)

    table = metrics.pivot(index=["source", "model"], columns="protocol", values="macro_f1")
    table["gap"] = table["random"] - table["participant"]
    print("\nMacro F1 by split:\n", table.round(3).to_string(), sep="")
    print(f"\nTotal time: {(time.time() - started) / 60:.1f} minutes. Report saved to {REPORT_DIR}")


if __name__ == "__main__":
    main()
