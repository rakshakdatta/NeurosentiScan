from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from scripts.features_sam40 import SEED, participant_folds
    from scripts.train_sam40_ml import FEATURE_DIR, make_model
except ImportError:
    from features_sam40 import SEED, participant_folds
    from train_sam40_ml import FEATURE_DIR, make_model

SOURCE = "ours"
MODEL = "xgboost"
TOP = 10
LIME_SEEDS = (0, 1, 2)
SAMPLES_PER_CASE = 2
REPORT_DIR = Path("analysis/sam40_explain")


def top_features(values, k=TOP):
    return set(np.argsort(np.abs(values))[::-1][:k].tolist())


def overlap(first, second):
    return len(first & second) / len(first)


def pick_samples(actual, predicted, count=SAMPLES_PER_CASE, seed=SEED):
    rng = np.random.default_rng(seed)
    chosen = []
    for label in (0, 1):
        for correct in (True, False):
            rows = np.flatnonzero((actual == label) & ((predicted == actual) == correct))
            chosen += rng.choice(rows, min(count, len(rows)), replace=False).tolist()
    return chosen


def plot_bar(series, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    series.iloc[::-1].plot.barh(ax=ax)
    ax.set(title=title, xlabel="mean absolute SHAP value", ylabel="")
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main():
    import shap
    from lime.lime_tabular import LimeTabularExplainer

    path = FEATURE_DIR / f"{SOURCE}.npz"
    if not path.exists():
        raise SystemExit("Run scripts/features_sam40.py first.")
    data = np.load(path)
    X, y, participants, names = data["X"], data["y"], data["participant"], data["names"]
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    values = np.zeros(X.shape)
    first_fold = None
    for fold, (train, test) in enumerate(participant_folds(y, participants), start=1):
        print(f"SHAP: fold {fold}", flush=True)
        model = make_model(MODEL).fit(X[train], y[train])
        values[test] = shap.TreeExplainer(model).shap_values(X[test])
        if first_fold is None:
            first_fold = (model, train, test)

    importance = pd.DataFrame({"feature": names, "mean_absolute_shap": np.abs(values).mean(axis=0)})
    importance[["channel", "kind"]] = importance["feature"].str.split("_", n=1, expand=True)
    by_feature = importance.sort_values("mean_absolute_shap", ascending=False)
    by_channel = importance.groupby("channel")["mean_absolute_shap"].sum().sort_values(ascending=False)
    by_kind = importance.groupby("kind")["mean_absolute_shap"].sum().sort_values(ascending=False)

    by_feature.to_csv(REPORT_DIR / "shap_features.csv", index=False)
    by_channel.to_csv(REPORT_DIR / "shap_channels.csv")
    by_kind.to_csv(REPORT_DIR / "shap_kinds.csv")
    plot_bar(by_feature.head(15).set_index("feature")["mean_absolute_shap"],
             "Top features on unseen participants", REPORT_DIR / "shap_features.png")
    plot_bar(by_channel.head(15), "Top channels", REPORT_DIR / "shap_channels.png")
    plot_bar(by_kind, "Feature types", REPORT_DIR / "shap_kinds.png")

    model, train, test = first_fold
    predicted = model.predict(X[test])
    rows = []
    for position in pick_samples(y[test], predicted):
        row = test[position]
        print(f"LIME: window {row}", flush=True)
        explanations = []
        for seed in LIME_SEEDS:
            explainer = LimeTabularExplainer(X[train], mode="classification", feature_names=list(names),
                                             class_names=["relaxed", "stress"], random_state=seed)
            explanation = explainer.explain_instance(X[row], model.predict_proba, num_features=TOP)
            explanations.append({index for index, _ in explanation.as_map()[1]})
            if seed == LIME_SEEDS[0]:
                explanation.save_to_file(str(REPORT_DIR / f"lime_window_{row}.html"))
        shap_top = top_features(values[row])
        rows.append({"window": int(row), "participant": int(participants[row]),
                     "actual": int(y[row]), "predicted": int(predicted[position]),
                     "shap_lime_overlap": np.mean([overlap(shap_top, found) for found in explanations]),
                     "lime_seed_overlap": np.mean([overlap(a, b) for a, b in combinations(explanations, 2)]),
                     "shared_features": " ".join(str(names[i]) for i in sorted(shap_top & explanations[0]))})
    agreement = pd.DataFrame(rows)
    agreement.to_csv(REPORT_DIR / "shap_vs_lime.csv", index=False)

    print("\nTop 10 features (SHAP):\n", by_feature.head(10)[["feature", "mean_absolute_shap"]]
          .round(4).to_string(index=False), sep="")
    print("\nTop 5 channels:\n", by_channel.head(5).round(3).to_string(), sep="")
    print("\nFeature types:\n", by_kind.round(3).to_string(), sep="")
    print("\nSHAP and LIME on single windows:\n",
          agreement.drop(columns="shared_features").round(2).to_string(index=False), sep="")
    print(f"\nMean SHAP/LIME overlap: {agreement['shap_lime_overlap'].mean():.2f} | "
          f"Mean LIME overlap between seeds: {agreement['lime_seed_overlap'].mean():.2f}")
    print(f"Saved to {REPORT_DIR}")


if __name__ == "__main__":
    main()
