import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.utils.class_weight import compute_sample_weight

sys.path.insert(0, "scripts")
from features_sam40 import participant_folds
from train_sam40_ml import make_model

PAIRS = (("random_forest", "svm"), ("logistic", "svm"), ("cnn_lstm", "lstm"), ("logistic", "cnn_lstm"),
         ("cnn_lstm", "ensemble"), ("logistic", "random_forest"))


def per_participant():
    people = pd.concat([pd.read_csv("analysis/sam40_ml/per_participant.csv"),
                        pd.read_csv("analysis/sam40_dl/per_participant.csv")])
    people = people[(people["source"] == "ours") & (people["protocol"] == "participant")]
    table = people.pivot_table(index="participant", columns="model", values="macro_f1")
    print(sorted(table.columns))
    return table


def tests(table):
    rows = []
    for first, second in PAIRS:
        if first not in table or second not in table:
            print("missing", first, second)
            continue
        difference = table[first] - table[second]
        rows.append({"first": first, "second": second, "first_mean": table[first].mean(),
                     "second_mean": table[second].mean(), "wins": int((difference > 0).sum()),
                     "p": wilcoxon(table[first], table[second]).pvalue})
    result = pd.DataFrame(rows)
    order = np.argsort(result["p"].to_numpy())
    adjusted, running = np.empty(len(result)), 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (len(result) - rank) * result["p"].iloc[index]))
        adjusted[index] = running
    result["holm"] = adjusted
    return result


def weighted():
    data = np.load("data/features/ours.npz")
    X, y, people = data["X"], data["y"], data["participant"]
    rows = []
    for name in ("logistic", "svm", "tree", "random_forest", "random_forest_100", "xgboost", "lightgbm"):
        predicted = np.full(len(y), -1)
        for train, test in participant_folds(y, people):
            model = make_model(name)
            weight = compute_sample_weight("balanced", y[train])
            if hasattr(model, "steps"):
                model.fit(X[train], y[train], **{f"{model.steps[-1][0]}__sample_weight": weight})
            else:
                model.fit(X[train], y[train], sample_weight=weight)
            predicted[test] = model.predict(X[test])
        rows.append({"model": name, "accuracy": (predicted == y).mean(),
                     "balanced_accuracy": balanced_accuracy_score(y, predicted),
                     "macro_f1": f1_score(y, predicted, average="macro")})
        print(rows[-1], flush=True)
    return pd.DataFrame(rows)


out = Path("paper/results")
result = tests(per_participant())
result.to_csv(out / "participant_tests.csv", index=False)
print(result.to_string(index=False))
weighted().to_csv(out / "class_weighted.csv", index=False)
