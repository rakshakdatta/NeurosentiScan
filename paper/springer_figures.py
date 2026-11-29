import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import confusion_matrix
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, "scripts")
from features_sam40 import participant_folds
from train_sam40_dl import MODELS as DL
from train_sam40_ml import MODELS as ML
from train_sam40_ml import make_model

OUT = Path("paper/springer_figs")
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial"], "font.size": 8,
                     "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
                     "savefig.dpi": 600, "axes.linewidth": 0.6, "pdf.fonttype": 42})
NAMES = {"logistic": "Logistic Reg.", "svm": "SVM", "knn": "KNN", "naive_bayes": "Naive Bayes",
         "tree": "Decision Tree", "random_forest": "Random Forest", "random_forest_100": "RF (100)",
         "xgboost": "XGBoost", "lightgbm": "LightGBM", "mlp": "MLP", "cnn": "1D CNN", "lstm": "LSTM",
         "bilstm": "BiLSTM", "cnn_lstm": "CNN-LSTM", "eegnet": "EEGNet", "transformer": "Transformer"}
MODELS = [m for m in ML if m != "dummy"] + list(DL)


def save(fig, name):
    fig.savefig(OUT / f"{name}.png")
    plt.close(fig)


def letter(ax, text):
    ax.text(-0.02, 1.02, text, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="right")


def confusions():
    saved = pd.read_csv("data/predictions/ml_ours.csv")
    y, people = saved["actual"].to_numpy(), saved["participant"].to_numpy()
    deep = np.full(len(y), -1)
    for fold, (_, test) in enumerate(participant_folds(y, people), start=1):
        deep[test] = np.load(f"data/predictions/dl/ours_cnn_lstm_participant_fold{fold}_e30.npy")
    for name, predicted in (("cm_sam_cnnlstm", deep), ("cm_sam_lr", saved["logistic_participant"].to_numpy())):
        matrix = confusion_matrix(y, predicted)
        share = matrix / matrix.sum(axis=1, keepdims=True)
        fig, ax = plt.subplots(figsize=(2.6, 2.3), layout="constrained")
        ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{matrix[i, j]:,}\n({share[i, j]:.0%})", ha="center", va="center", fontsize=8,
                        color="white" if share[i, j] > 0.55 else "black")
        ax.set_xticks([0, 1], ["Relaxed", "Stress"])
        ax.set_yticks([0, 1], ["Relaxed", "Stress"])
        ax.set(xlabel="Predicted class", ylabel="Actual class")
        save(fig, name)


def shap_summary():
    data = np.load("data/features/ours.npz")
    X, y, people, names = data["X"], data["y"], data["participant"], data["names"]
    train, test = next(participant_folds(y, people))
    model = make_model("xgboost").fit(X[train], y[train])
    values = shap.TreeExplainer(model).shap_values(X[test])
    np.random.seed(42)
    shap.summary_plot(values, X[test], feature_names=[n.replace("_", " ") for n in names], max_display=8,
                      show=False, plot_size=(3.35, 1.85))
    fig = plt.gcf()
    for ax in fig.axes:
        ax.tick_params(labelsize=7)
        ax.xaxis.label.set_size(8)
        ax.yaxis.label.set_size(7)
    fig.axes[0].set_xlabel("SHAP value (towards stress →)")
    fig.savefig(OUT / "shap_summary.png", bbox_inches="tight")
    plt.close("all")


def protocol():
    ml = pd.read_csv("analysis/sam40_ml/metrics.csv")
    deep = pd.read_csv("analysis/sam40_dl/metrics.csv")
    table = pd.concat([ml, deep])
    table = table[table["source"] == "ours"].set_index(["model", "protocol"])["macro_f1"]
    x = np.arange(len(MODELS))
    fig, ax = plt.subplots(figsize=(6.8, 2.5), layout="constrained")
    ax.bar(x - 0.2, [table[m, "random"] for m in MODELS], 0.4, label="Random split", color="#a9c6d6")
    ax.bar(x + 0.2, [table[m, "participant"] for m in MODELS], 0.4, label="Unseen participants",
           color="#1f5f7f", hatch="///", edgecolor="white", linewidth=0.3)
    ax.axhline(table["dummy", "participant"], color="#b03a2e", ls="--", lw=1, label="Baseline")
    ax.set_xticks(x, [NAMES[m] for m in MODELS], rotation=40, ha="right")
    ax.set(ylim=(0, 0.8), ylabel="Macro F1-score")
    ax.legend(ncols=3, loc="upper center", frameon=False)
    save(fig, "protocol")


def participants():
    people = pd.concat([pd.read_csv("analysis/sam40_ml/per_participant.csv"),
                        pd.read_csv("analysis/sam40_dl/per_participant.csv")])
    people = people[(people["source"] == "ours") & (people["protocol"] == "participant")]
    values = [people[people["model"] == m]["macro_f1"].to_numpy() for m in MODELS]
    assert all(len(v) == 40 for v in values)
    baseline = people[people["model"] == "dummy"]["macro_f1"].mean()
    fig, ax = plt.subplots(figsize=(6.8, 2.5), layout="constrained")
    ax.boxplot(values, tick_labels=[NAMES[m] for m in MODELS], flierprops={"markersize": 2.5},
               medianprops={"color": "#d9822b", "linewidth": 1.2})
    ax.axhline(baseline, color="#b03a2e", ls="--", lw=1, label="Baseline")
    ax.set(ylabel="Macro F1-score per participant", ylim=(0, 1))
    plt.setp(ax.get_xticklabels(), rotation=40, ha="right")
    ax.legend(frameon=False, loc="upper right")
    save(fig, "participants")
    logistic = values[MODELS.index("logistic")]
    return {"min": float(logistic.min()), "median": float(np.median(logistic)), "max": float(logistic.max()),
            "above": int((logistic > baseline).sum())}


def curves():
    history = json.loads(Path("paper/results/history.json").read_text())
    fig, axes = plt.subplots(1, 4, figsize=(6.8, 1.9), sharey=True, layout="constrained")
    for ax, (key, name), tag in zip(axes, (("cnn", "1D CNN"), ("bilstm", "BiLSTM"), ("eegnet", "EEGNet"),
                                           ("lstm", "LSTM")), "abcd"):
        ax.plot(history[key]["train"], label="Training")
        ax.plot(history[key]["validation"], label="Validation", ls="--")
        ax.set(xlabel=f"Epoch ({name})", ylim=(0.2, 1.02))
        letter(ax, tag)
    axes[0].set_ylabel("Accuracy")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncols=2, frameon=False)
    save(fig, "curves")


def projections():
    table = pd.read_csv("data/datasets/eeg_data.csv")
    data = np.load("data/features/ours.npz")
    sets = [(table.drop(columns="label"), table["label"].str.title().to_numpy(), "emotion"),
            (data["X"], np.where(data["y"] == 1, "Stress", "Relaxed"), "SAM 40")]
    fig, axes = plt.subplots(1, 4, figsize=(6.8, 2.1), layout="constrained")
    position = 0
    for values, labels, title in sets:
        reduced = PCA(n_components=50, random_state=42).fit_transform(StandardScaler().fit_transform(values))
        embedded = TSNE(n_components=2, random_state=42, init="pca").fit_transform(reduced)
        for kind, points in (("PCA", reduced[:, :2]), ("t-SNE", embedded)):
            ax = axes[position]
            for label, color in zip(sorted(set(labels)), ("#1b9e77", "#d95f02", "#7570b3")):
                chosen = labels == label
                ax.scatter(points[chosen, 0], points[chosen, 1], s=1.5, alpha=0.6, color=color, label=label,
                           rasterized=True)
            ax.set(xticks=[], yticks=[], xlabel=f"{kind}, {title}")
            ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.22), ncols=len(set(labels)), frameon=False,
                      markerscale=2.5, handletextpad=0.1, columnspacing=0.5, fontsize=6.5)
            letter(ax, "abcd"[position])
            position += 1
    save(fig, "projection")


confusions()
shap_summary()
protocol()
stats = participants()
curves()
projections()
(OUT / "participants.json").write_text(json.dumps(stats))
print(stats)
