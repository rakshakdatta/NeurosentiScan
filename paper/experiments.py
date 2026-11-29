import json
import os
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
sys.path.insert(0, "scripts")

from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE, SelectKBest, chi2, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from features_sam40 import SEED, participant_folds
from train_sam40_dl import build_model, load, normalise, validation_split
from train_sam40_ml import make_model

OUT = Path("paper/results")
OUT.mkdir(parents=True, exist_ok=True)
data = np.load("data/features/ours.npz")
X, y, people = data["X"], data["y"], data["participant"]
names = data["names"]

CLASSIFIERS = ["random_forest", "svm", "knn", "tree", "naive_bayes", "logistic"]
METHODS = ["Pearson correlation", "Chi-squared", "Recursive elimination", "Logistic coefficients", "Forest importance"]


def choose(method, train):
    scaled = StandardScaler().fit_transform(X[train])
    target = y[train]
    if method == "Pearson correlation":
        return SelectKBest(f_classif, k=100).fit(X[train], target).get_support()
    if method == "Chi-squared":
        return SelectKBest(chi2, k=100).fit(MinMaxScaler().fit_transform(X[train]), target).get_support()
    if method == "Recursive elimination":
        return RFE(LogisticRegression(max_iter=500), n_features_to_select=100, step=40).fit(scaled, target).support_
    if method == "Logistic coefficients":
        weight = np.abs(LogisticRegression(max_iter=1500).fit(scaled, target).coef_[0])
    else:
        weight = RandomForestClassifier(150, random_state=SEED, n_jobs=-1).fit(X[train], target).feature_importances_
    mask = np.zeros(X.shape[1], bool)
    mask[np.argsort(weight)[::-1][:100]] = True
    return mask


selection = {}
folds = list(participant_folds(y, people))
for method in METHODS:
    predicted = {name: np.zeros(len(y), int) for name in CLASSIFIERS}
    for train, test in folds:
        mask = choose(method, train)
        for name in CLASSIFIERS:
            model = make_model(name).fit(X[train][:, mask], y[train])
            predicted[name][test] = model.predict(X[test][:, mask])
    selection[method] = {name: [accuracy_score(y, p), f1_score(y, p, average="macro")]
                         for name, p in predicted.items()}
    print(method, {k: round(v[1], 3) for k, v in selection[method].items()}, flush=True)
(OUT / "selection.json").write_text(json.dumps(selection, indent=1))

import keras

raw = load("ours")[0]
train, test = folds[0]
fit, validation = validation_split(train, y, people, "participant")
Z = normalise(raw, fit)
weights = {label: len(fit) / (2 * np.sum(y[fit] == label)) for label in (0, 1)}
history = {}
for name in ["cnn", "bilstm", "eegnet", "lstm"]:
    keras.backend.clear_session()
    keras.utils.set_random_seed(SEED)
    model = build_model(name, Z.shape[1:])
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    stop = keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True)
    record = model.fit(Z[fit], y[fit], validation_data=(Z[validation], y[validation]), epochs=30, batch_size=64,
                       class_weight=weights, callbacks=[stop], verbose=0)
    history[name] = {"train": record.history["accuracy"], "validation": record.history["val_accuracy"]}
    print(name, len(record.history["accuracy"]), "epochs", flush=True)
(OUT / "history.json").write_text(json.dumps(history))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap
from lime.lime_tabular import LimeTabularExplainer

model = make_model("xgboost").fit(X[train], y[train])
values = shap.TreeExplainer(model).shap_values(X[test])
shap.summary_plot(values, X[test], feature_names=list(names), max_display=12, show=False, plot_size=(8, 4.6))
plt.title("SHAP Summary - XGBoost (unseen participants)", fontsize=11)
plt.savefig(OUT / "shap_summary.png", dpi=200, bbox_inches="tight")
plt.close("all")

predicted = model.predict(X[test])
position = int(np.flatnonzero((predicted == 1) & (y[test] == 1))[0])
explainer = LimeTabularExplainer(X[train], mode="classification", feature_names=list(names),
                                 class_names=["relaxed", "stress"], random_state=0)
explanation = explainer.explain_instance(X[test][position], model.predict_proba, num_features=10)
pairs = explanation.as_list()[::-1]
fig, ax = plt.subplots(figsize=(9, 4.4), layout="constrained")
ax.barh([p[0] for p in pairs], [p[1] for p in pairs], color=["green" if p[1] > 0 else "red" for p in pairs])
ax.set_title("Local explanation for class STRESS")
fig.savefig(OUT / "lime.png", dpi=200)
plt.close(fig)
print("done")
