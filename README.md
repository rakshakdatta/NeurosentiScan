# NeuroSentiScan

EEG-based stress detection with classical machine learning and deep learning, **tested on people the models have never seen**.

![Python 3.12](https://img.shields.io/badge/Python-3.12-2a78d6) ![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-eb6834) ![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-2a78d6) ![XAI](https://img.shields.io/badge/XAI-SHAP%20%7C%20LIME-52514e) [![EEG benchmark checks](https://github.com/rakshakdatta/NeurosentiScan/actions/workflows/benchmark.yml/badge.svg)](https://github.com/rakshakdatta/NeurosentiScan/actions/workflows/benchmark.yml)

The project is a study of how testing choices change EEG results. It covers signal analysis, cleaning, windowing, feature extraction, 16 models, ensembles, statistical tests and explanations. A second, older benchmark classifies emotions from a public feature table.

A paper based on this work has been submitted to *Signal, Image and Video Processing* (Springer). It has not been peer reviewed or published yet.

## Contents

[At a glance](#at-a-glance) · [Findings](#key-findings) · [Pipeline](#pipeline) · [Data](#datasets) · [Signal work](#signal-analysis-and-cleaning) · [Features](#features) · [Models](#models) · [Results](#results-on-sam-40) · [Testing method](#how-much-the-testing-method-matters) · [Statistics](#statistical-tests) · [Explanations](#explanations) · [Emotion benchmark](#emotion-benchmark) · [Run it](#how-to-run)

## At a glance

| People | Recordings | Windows | Features per window | Models | Unit tests |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **40** | **480** | **2,880** | **480** | **9 classical + 7 deep** | **25** |

| Best result | Score (macro F1, unseen people) |
| --- | ---: |
| SVM with class weights | **0.643** |
| Majority vote of the deep networks | 0.625 |
| Logistic Regression | 0.618 |
| Always answering "stress" | 0.429 |

## Key findings

- Deep learning showed **no advantage** over a class-weighted SVM.
- Most models were **less accurate** than always answering "stress" (75%), because three of every four windows are stress. Macro F1 is therefore the main score.
- Shuffling windows instead of holding out whole people raised classical model scores by **up to 0.09**.
- Scores differ strongly between people: Logistic Regression ranged from 0.45 to 0.79.
- Forehead features were influential, so eye or muscle activity may be part of what the models use.
- The emotion benchmark reaches 99.30% accuracy, but it comes from two people with overlapping windows.

## Pipeline

```mermaid
flowchart LR
    A[SAM 40 recordings] --> B[Analysis]
    B --> C[Cleaning]
    C --> D[4 s windows]
    D --> E[480 features]
    E --> F[9 classical models]
    D --> G[Deep networks]
    E --> G
    F --> H[Unseen-participant tests]
    G --> H
    H --> I[Ensembles]
    H --> J[Statistical tests]
    H --> K[SHAP and LIME]
```

## Datasets

| | SAM 40 (main study) | Emotion table (second benchmark) |
| --- | --- | --- |
| Source | [figshare](https://doi.org/10.6084/m9.figshare.14562090.v1) | [Kaggle](https://www.kaggle.com/datasets/birdy654/eeg-brainwave-dataset-feeling-emotions) |
| People | 40 (14 women, 26 men) | 2 |
| Data | raw signals, 32 channels, 128 Hz | 2,132 rows of 2,548 ready-made features |
| Classes | relaxed, stress | negative, neutral, positive |
| Test method | whole participants held out | rows held out |

| SAM 40 condition | Label | Recordings | Windows |
| --- | --- | ---: | ---: |
| Relaxation | relaxed | 120 | 720 |
| Arithmetic | stress | 120 | 720 |
| Mirror image recognition | stress | 120 | 720 |
| Stroop colour-word test | stress | 120 | 720 |

```mermaid
pie title Windows per class
    "Stress" : 2160
    "Relaxed" : 720
```

The labels describe the task being done, not a measured stress level. The data files are not included in this repository; download them from their sources and follow their terms.

## Signal analysis and cleaning

| Step | What is done | Why |
| --- | --- | --- |
| Band-pass filter | 4th-order Butterworth, 1 to 45 Hz, zero phase | remove drift and high-frequency noise |
| Bad channels | robust outlier or flat channels replaced by the average of the rest | broken electrodes |
| Spikes | samples over 100 µV from the median are interpolated | sudden jumps |
| Windowing | non-overlapping 4-second windows | more examples of a fixed size |

| Version of the signal | Median SD (µV) | Largest swing (µV) | Recordings with a swing over 100 µV |
| --- | ---: | ---: | ---: |
| Raw | 47.6 | 2125 | 479 of 480 |
| Authors' filtering | 7.0 | 81 | 0 |
| Cleaned here | 12.9 | 115 | 68 |

The cleaning replaced 70 channels and filled 0.70% of samples on average. Eye and muscle artefacts are **not** removed.

| Raw against filtered signal | Power spectrum |
| :---: | :---: |
| ![Raw and cleaned signal](analysis/sam40_cleaning/signal.png) | ![Power spectrum before and after cleaning](analysis/sam40_cleaning/spectrum.png) |

### Band power: relaxed against stress

![Relative band power for relaxed and stress](docs/figures/band_power.png)

| Band | Relaxed | Stress | People higher in stress | p (Wilcoxon) |
| --- | ---: | ---: | :---: | ---: |
| Delta | 0.499 | 0.446 | 5 of 40 | < 0.001 |
| Theta | 0.136 | 0.153 | 32 of 40 | < 0.001 |
| Alpha | 0.107 | 0.108 | 29 of 40 | 0.062 |
| Beta | 0.165 | 0.190 | 32 of 40 | < 0.001 |
| Gamma | 0.093 | 0.104 | 31 of 40 | < 0.001 |

For this analysis delta covers 0.5 to 4 Hz. The model features use 1 to 4 Hz.

## Features

| Group | Features per channel | Meaning |
| --- | ---: | --- |
| Log band power | 5 | strength of delta, theta, alpha, beta and gamma |
| Relative band power | 5 | share of each band |
| Statistics | 3 | standard deviation, skewness, kurtosis |
| Hjorth | 2 | mobility and complexity |
| **Total** | **15 x 32 channels = 480** | |

### Two-dimensional views

![PCA and t-SNE of both datasets](docs/figures/pca_tsne.png)

The emotion classes form visible groups. Relaxed and stress windows of SAM 40 overlap heavily.

## Models

| Family | Model | Main settings |
| --- | --- | --- |
| Baseline | Most frequent class | |
| Linear | Logistic Regression | scaled, 1,500 iterations |
| Margin | SVM | RBF kernel, scaled |
| Distance | KNN | 5 neighbours, scaled |
| Probability | Naive Bayes | Gaussian |
| Trees | Decision Tree | defaults |
| Trees | Random Forest, Random Forest (top 100) | 150 trees |
| Boosting | XGBoost | 100 trees, depth 4 |
| Boosting | LightGBM | 100 trees |
| Neural | MLP | 64 and 32 units, reads features |
| Neural | 1D CNN | 32 and 64 filters |
| Neural | LSTM, BiLSTM | 48 units, 32 steps of 125 ms |
| Neural | CNN-LSTM | two convolutions, then LSTM |
| Neural | EEGNet | temporal, depthwise and separable convolutions |
| Neural | Transformer | 125 ms patches, 2 attention blocks |
| Ensemble | Majority vote | classical, deep and all |

Deep models use Adam, batches of 64, class weights, at most 30 epochs and early stopping on six held-out training participants.

## Results on SAM 40

All scores are on **unseen participants** with five folds.

![Macro F1 of every model](docs/figures/model_ranking.png)

| Model | Accuracy | Macro F1 |
| --- | ---: | ---: |
| SVM with class weights | 70.31% | 0.643 |
| Majority vote, deep models | 71.88% | 0.625 |
| LightGBM with class weights | 73.72% | 0.620 |
| Logistic Regression | 71.67% | 0.618 |
| CNN-LSTM | 73.09% | 0.608 |
| Naive Bayes | 67.36% | 0.603 |
| XGBoost | 73.85% | 0.602 |
| MLP | 64.34% | 0.601 |
| BiLSTM | 68.65% | 0.594 |
| 1D CNN | 63.16% | 0.589 |
| EEGNet | 72.85% | 0.587 |
| LightGBM | 74.41% | 0.582 |
| LSTM | 68.26% | 0.580 |
| Transformer | 62.40% | 0.564 |
| Decision Tree | 64.62% | 0.554 |
| SVM | 75.17% | 0.551 |
| Random Forest (top 100) | 73.68% | 0.548 |
| Random Forest | 75.03% | 0.547 |
| KNN | 72.43% | 0.524 |
| Baseline | 75.00% | 0.429 |

### Which class each model finds

![Share of relaxed and stress windows found by each model](docs/figures/class_recall.png)

Many models find most stress windows but miss most relaxed ones. MLP and 1D CNN are the most balanced.

| Logistic Regression | CNN-LSTM |
| :---: | :---: |
| ![Confusion matrix of Logistic Regression](docs/figures/confusion_logistic.png) | ![Confusion matrix of CNN-LSTM](docs/figures/confusion_cnn_lstm.png) |

### Class weights

| Model | Without | With |
| --- | ---: | ---: |
| SVM | 0.551 | **0.643** |
| LightGBM | 0.582 | 0.620 |
| Logistic Regression | 0.618 | 0.610 |
| XGBoost | 0.602 | 0.610 |
| Decision Tree | 0.554 | 0.543 |
| Random Forest | 0.547 | 0.507 |
| Random Forest (top 100) | 0.548 | 0.502 |

### Ensembles

| Vote | Members | Macro F1 |
| --- | ---: | ---: |
| Classical | 9 | 0.572 |
| Deep | 7 | 0.625 |
| All | 16 | 0.593 |

### Feature selection (480 to 100)

| Features | Random Forest | SVM | KNN | Tree | Naive Bayes | Logistic |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| All 480 | 0.547 | 0.551 | 0.524 | 0.554 | 0.603 | 0.618 |
| Correlation | 0.548 | 0.536 | 0.551 | 0.537 | 0.594 | 0.581 |
| Chi-squared | 0.540 | 0.542 | 0.547 | 0.543 | 0.591 | 0.581 |
| Recursive elimination | 0.529 | 0.567 | 0.530 | 0.541 | 0.591 | 0.607 |
| Logistic weights | 0.529 | 0.566 | 0.546 | 0.543 | 0.591 | 0.609 |
| Forest importance | 0.556 | 0.563 | 0.566 | 0.551 | 0.611 | 0.607 |

### Differences between people

![Spread of scores across the 40 participants](docs/figures/per_participant.png)

### Training curves

![Training and validation accuracy](docs/figures/training_curves.png)

BiLSTM and LSTM reach high training accuracy while validation stays lower, a sign of memorising.

## How much the testing method matters

![Unseen participants against shuffled windows](docs/figures/split_comparison.png)

With shuffled windows the same person is in training and testing. Classical models gain from this; several deep models score about the same either way, though their validation data also differ between the two.

## Statistical tests

Wilcoxon signed-rank tests on the F1-scores of the 40 participants, Holm-corrected. These use the unweighted classical models.

| Model A | Model B | Mean A | Mean B | Adjusted p | Significant |
| --- | --- | ---: | ---: | ---: | :---: |
| Logistic Regression | Random Forest | 0.595 | 0.529 | 0.006 | yes |
| Logistic Regression | SVM | 0.595 | 0.534 | 0.013 | yes |
| CNN-LSTM | LSTM | 0.586 | 0.567 | 0.760 | no |
| Logistic Regression | CNN-LSTM | 0.595 | 0.586 | 1.000 | no |
| Random Forest | SVM | 0.529 | 0.534 | 1.000 | no |

## Explanations

SHAP (exact tree method) and LIME are applied to XGBoost on unseen participants.

| SHAP summary | LIME for one window |
| :---: | :---: |
| ![SHAP summary](docs/figures/shap_summary.png) | ![LIME explanation](paper/results/lime.png) |

| Top electrodes | Feature types |
| :---: | :---: |
| ![SHAP by electrode](analysis/sam40_explain/shap_channels.png) | ![SHAP by feature type](analysis/sam40_explain/shap_kinds.png) |

| Question | Answer |
| --- | --- |
| Most influential feature | gamma power at the forehead electrode Fp2 |
| Most influential electrodes | Fp2, then Fp1 |
| Agreement between LIME and SHAP (top 10, 8 windows) | 36% |
| Agreement of LIME with itself across seeds | 58% |

Explanations describe the model, not the brain. A single LIME explanation should be read with care.

## Emotion benchmark

Held-out rows of the public emotion table: 1,278 for training, 427 for validation and 427 for testing.

![Macro F1 of the emotion benchmark](benchmark-results/benchmark.png)

| Model | Accuracy | Macro F1 |
| --- | ---: | ---: |
| XGBoost | 99.30% | 0.993 |
| Random Forest | 98.36% | 0.984 |
| Majority vote | 97.42% | 0.974 |
| Logistic Regression | 96.02% | 0.960 |
| BiLSTM | 96.02% | 0.960 |
| EEGNet-inspired CNN | 96.02% | 0.960 |
| Random Forest (top 100) | 96.02% | 0.960 |
| Decision Tree | 95.78% | 0.958 |
| CNN-LSTM | 95.55% | 0.955 |
| LSTM | 95.08% | 0.950 |
| SVM | 94.38% | 0.943 |
| 1D CNN | 93.68% | 0.937 |
| KNN | 93.44% | 0.934 |
| Naive Bayes | 43.09% | 0.326 |
| Baseline | 33.49% | 0.167 |

> The dataset's authors recorded two people and computed features over one-second windows starting every half second. A row-level split puts both people and neighbouring windows on both sides, so these scores are optimistic.

Details: [run configuration](benchmark-results/run.json), [split](benchmark-results/split.csv), [per-class reports](benchmark-results/reports.json), [paired comparisons](benchmark-results/paired_comparisons.csv).

## How to run

Use Python 3.12 and run every command from the repository root.

```bash
python -m pip install -r requirements-benchmark.txt
python -m unittest discover -s tests
```

### SAM 40 study

```text
data/
  Coordinates.locs
  raw_data/
  filtered_data/
```

```bash
python scripts/analyze_sam40.py
python scripts/clean_sam40.py
python scripts/window_sam40.py
python scripts/features_sam40.py
python scripts/train_sam40_ml.py
python scripts/train_sam40_dl.py
python scripts/ensemble_sam40.py
python scripts/explain_sam40.py
python paper/experiments.py
python paper/review_checks.py
python paper/springer_figures.py
python paper/readme_figures.py
```

The figure scripts also need the emotion table saved as `data/datasets/eeg_data.csv`. Deep learning is the slowest step; add `--trial` to `train_sam40_dl.py` to time one fold per model first.

### Emotion benchmark

```bash
python scripts/benchmark.py path/to/emotions.csv --output runs/eeg --shap --save-models
```

For a quick run, add `--models dummy random_forest cnn --epochs 2`.

## Repository layout

| Path | Contents |
| --- | --- |
| `scripts/` | Pipeline and benchmark code |
| `tests/` | Unit tests, also run by GitHub Actions |
| `analysis/` | SAM 40 reports, metrics and figures |
| `benchmark-results/` | Emotion benchmark results |
| `paper/` | Extra experiments, their results and figure scripts |
| `docs/` | Figures used in this README |
| `notebooks/`, `outputs/` | Earlier exploration |

Scripts and notebooks outside the two pipelines above belong to the earlier version of the project. Their scores use different data and splits and are replaced by the results here.

## Limitations

| Limitation | Possible next step |
| --- | --- |
| Labels follow the task, not self-reported stress | use rating scores |
| Eye and muscle artefacts remain | artefact removal and retesting |
| No hyperparameter tuning | nested cross-validation by participant |
| One random seed per network | several seeds |
| Only 40 people | a further dataset with identified people |

This is a research project. It is not a medical or diagnostic tool.

## References

- Ghosh, R. et al. *SAM 40: Dataset of 40 subject EEG recordings to monitor the induced-stress while performing Stroop color-word test, arithmetic task, and mirror image recognition task.* Data in Brief, 2022. [DOI](https://doi.org/10.1016/j.dib.2021.107772)
- Bird, J. J., Ekart, A., Buckingham, C. D. and Faria, D. R. *Mental Emotional Sentiment Classification with an EEG-based Brain-machine Interface.* DISP, 2019. [Paper](https://jordanjamesbird.com/publications/Mental-Emotional-Sentiment-Classification-with-an-EEG-based-Brain-machine-Interface.pdf)

Project materials are for academic and non-commercial use.
