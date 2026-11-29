import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path("docs/figures")
BLUE, ORANGE, GRAY, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#b9b8b3", "#0b0b0b", "#52514e", "#e6e5e0"
NAMES = {"logistic": "Logistic Regression", "svm": "SVM", "knn": "KNN", "naive_bayes": "Naive Bayes",
         "tree": "Decision Tree", "random_forest": "Random Forest", "random_forest_100": "Random Forest (100)",
         "xgboost": "XGBoost", "lightgbm": "LightGBM", "mlp": "MLP", "cnn": "1D CNN", "lstm": "LSTM",
         "bilstm": "BiLSTM", "cnn_lstm": "CNN-LSTM", "eegnet": "EEGNet", "transformer": "Transformer"}

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"], "font.size": 10,
                     "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 160, "savefig.facecolor": "white"})


def load():
    table = pd.concat([pd.read_csv("analysis/sam40_ml/metrics.csv"), pd.read_csv("analysis/sam40_dl/metrics.csv")])
    return table[(table["source"] == "ours")]


def finish(figure, axis, name, grid="x"):
    axis.grid(axis=grid, color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)
    axis.tick_params(length=0)
    figure.savefig(OUT / f"{name}.png")
    plt.close(figure)


def ranking(table):
    unseen = table[table["protocol"] == "participant"].set_index("model")["macro_f1"]
    rows = {NAMES[key]: value for key, value in unseen.items() if key in NAMES}
    votes = pd.read_csv("analysis/sam40_ensemble/metrics.csv")
    votes = votes[(votes["source"] == "ours") & (votes["protocol"] == "participant")].set_index("model")
    rows["Deep majority vote"] = votes.loc["vote_deep", "macro_f1"]
    weighted = pd.read_csv("paper/results/class_weighted.csv").set_index("model")
    rows["SVM, class weights"] = weighted.loc["svm", "macro_f1"]
    series = pd.Series(rows).sort_values()
    figure, axis = plt.subplots(figsize=(8.5, 6.2), layout="constrained")
    colours = [ORANGE if name == series.index[-1] else BLUE for name in series.index]
    axis.barh(series.index, series, color=colours, height=0.68)
    for position, value in enumerate(series):
        axis.text(value + 0.006, position, f"{value:.3f}", va="center", fontsize=9, color=MUTED)
    baseline = unseen["dummy"]
    axis.axvline(baseline, color=INK, linestyle="--", linewidth=1)
    axis.text(baseline + 0.006, -1.1, f"always 'stress' {baseline:.3f}", fontsize=9, color=INK)
    axis.set(xlim=(0, 0.72), ylim=(-1.5, len(series) - 0.4), xlabel="Macro F1 on unseen participants")
    finish(figure, axis, "model_ranking")


def recall(table):
    unseen = table[(table["protocol"] == "participant") & (table["model"] != "dummy")]
    unseen = unseen.set_index("model").loc[list(NAMES)]
    unseen = unseen.sort_values("relaxed_recall")
    y = np.arange(len(unseen))
    figure, axis = plt.subplots(figsize=(8.5, 6.2), layout="constrained")
    axis.hlines(y, unseen["relaxed_recall"], unseen["stress_recall"], color=GRAY, linewidth=2)
    for column, colour, label in (("relaxed_recall", ORANGE, "Relaxed windows found"),
                                  ("stress_recall", BLUE, "Stress windows found")):
        axis.scatter(unseen[column], y, s=70, color=colour, label=label, zorder=3, edgecolor="white")
    axis.set_yticks(y, [NAMES[key] for key in unseen.index])
    axis.set(xlim=(0, 1), xlabel="Share of windows of that class predicted correctly (recall)")
    axis.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=2, frameon=False)
    finish(figure, axis, "class_recall")


def protocols(table):
    pivot = table[table["model"] != "dummy"].pivot(index="model", columns="protocol", values="macro_f1")
    pivot = pivot.loc[list(NAMES)]
    pivot = pivot.sort_values("participant")
    y = np.arange(len(pivot))
    figure, axis = plt.subplots(figsize=(8.5, 6.2), layout="constrained")
    axis.hlines(y, pivot["participant"], pivot["random"], color=GRAY, linewidth=2)
    for column, colour, label in (("participant", BLUE, "Unseen participants"), ("random", ORANGE, "Shuffled windows")):
        axis.scatter(pivot[column], y, s=70, color=colour, label=label, zorder=3, edgecolor="white")
    axis.set_yticks(y, [NAMES[key] for key in pivot.index])
    axis.set(xlim=(0.48, 0.7), xlabel="Macro F1")
    axis.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=2, frameon=False)
    finish(figure, axis, "split_comparison")


def bands():
    table = pd.read_csv("analysis/sam40_cleaning/relaxed_vs_stress.csv")
    table = table[table["source"] == "ours"]
    x = np.arange(len(table))
    figure, axis = plt.subplots(figsize=(8.5, 3.8), layout="constrained")
    for offset, column, colour, label in ((-0.2, "relaxed_mean", BLUE, "Relaxed"), (0.2, "stress_mean", ORANGE, "Stress")):
        bars = axis.bar(x + offset, table[column], 0.38, color=colour, label=label)
        axis.bar_label(bars, fmt="%.3f", fontsize=8, color=MUTED, padding=2)
    axis.set_xticks(x, table["band"].str.title())
    axis.set(ylabel="Share of total power", ylim=(0, 0.58))
    axis.legend(frameon=False)
    finish(figure, axis, "band_power", grid="y")


def copy_paper_figures():
    for source, target in (("cm_sam_cnnlstm", "confusion_cnn_lstm"), ("cm_sam_lr", "confusion_logistic"),
                           ("participants", "per_participant"), ("projection", "pca_tsne"),
                           ("curves", "training_curves"), ("shap_summary", "shap_summary")):
        shutil.copyfile(f"paper/springer_figs/{source}.png", OUT / f"{target}.png")


OUT.mkdir(parents=True, exist_ok=True)
metrics = load()
ranking(metrics)
recall(metrics)
protocols(metrics)
bands()
copy_paper_figures()
print(sorted(path.name for path in OUT.glob("*.png")))
