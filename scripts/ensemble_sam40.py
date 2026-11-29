from pathlib import Path

import numpy as np
import pandas as pd

try:
    from scripts.features_sam40 import FOLDS, SOURCES
    from scripts.train_sam40_dl import CACHE_DIR, EPOCHS, PROTOCOLS
    from scripts.train_sam40_dl import MODELS as DL_MODELS
    from scripts.train_sam40_ml import MODELS as ML_MODELS
    from scripts.train_sam40_ml import PREDICTION_DIR, score, split
except ImportError:
    from features_sam40 import FOLDS, SOURCES
    from train_sam40_dl import CACHE_DIR, EPOCHS, PROTOCOLS
    from train_sam40_dl import MODELS as DL_MODELS
    from train_sam40_ml import MODELS as ML_MODELS
    from train_sam40_ml import PREDICTION_DIR, score, split

REPORT_DIR = Path("analysis/sam40_ensemble")


def majority_vote(predictions):
    votes = np.stack(predictions)
    if not np.isin(votes, (0, 1)).all():
        raise ValueError("Every model must predict 0 or 1 for every window.")
    return (2 * votes.sum(axis=0) >= len(votes)).astype(int)


def deep_predictions(source, name, protocol, y, participants):
    predicted = np.full(len(y), -1)
    for fold, (_, test) in enumerate(split(protocol, y, participants), start=1):
        path = CACHE_DIR / f"{source}_{name}_{protocol}_fold{fold}_e{EPOCHS}.npy"
        if not path.exists():
            raise SystemExit(f"Missing {path}. Run scripts/train_sam40_dl.py first.")
        predicted[test] = np.load(path)
    return predicted


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for source in SOURCES:
        path = PREDICTION_DIR / f"ml_{source}.csv"
        if not path.exists():
            raise SystemExit("Run scripts/train_sam40_ml.py first.")
        saved = pd.read_csv(path)
        y, participants = saved["actual"].to_numpy(), saved["participant"].to_numpy()
        for protocol in PROTOCOLS:
            classical = [saved[f"{name}_{protocol}"].to_numpy() for name in ML_MODELS if name != "dummy"]
            deep = [deep_predictions(source, name, protocol, y, participants) for name in DL_MODELS]
            groups = {"vote_classical": classical, "vote_deep": deep, "vote_all": classical + deep}
            for name, members in groups.items():
                scores, per_person = score(y, majority_vote(members), participants)
                rows.append({"source": source, "model": name, "protocol": protocol,
                             "members": len(members), **scores,
                             "participant_f1_mean": np.mean(list(per_person.values())),
                             "participant_f1_std": np.std(list(per_person.values()), ddof=1)})
    metrics = pd.DataFrame(rows)
    metrics.to_csv(REPORT_DIR / "metrics.csv", index=False)
    table = metrics.pivot(index=["source", "model"], columns="protocol", values="macro_f1")
    print(f"Majority vote macro F1 ({FOLDS} folds):\n{table.round(3).to_string()}")
    print(f"\nSaved to {REPORT_DIR}")


if __name__ == "__main__":
    main()
