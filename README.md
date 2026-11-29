# NeuroSentiScan

EEG-based stress detection with classical machine learning and deep learning, tested on people the models have never seen.

The project is a study of how testing choices change EEG results. It covers signal analysis, cleaning, windowing, feature extraction, 16 models, ensembles, statistical tests and explanations with SHAP and LIME. A second, older benchmark classifies emotions from a public feature table.

A paper based on this work has been submitted to *Signal, Image and Video Processing* (Springer). It has not been peer reviewed or published yet.

## Key findings

- On unseen people, the majority vote of the deep networks reached a macro F1 of **0.625** and Logistic Regression **0.618**, against 0.429 for always answering "stress".
- With class weights, SVM reached **0.643**. Deep learning showed no advantage.
- Most models were **less accurate** than always answering "stress" (75%), because three out of four windows are stress.
- Shuffling windows instead of holding out whole people raised classical model scores by up to 0.09.
- Forehead features were influential, so eye or muscle activity may be part of what the models use.
- The emotion benchmark reaches 99.30% accuracy, but it comes from two people with overlapping windows, so it says little about new people.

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
    H --> I[Ensembles, statistics, SHAP and LIME]
```

## Datasets

| | SAM 40 (main study) | Emotion table (second benchmark) |
| --- | --- | --- |
| Source | [figshare](https://doi.org/10.6084/m9.figshare.14562090.v1) | [Kaggle](https://www.kaggle.com/datasets/birdy654/eeg-brainwave-dataset-feeling-emotions) |
| People | 40 | 2 |
| Data | 480 recordings, 32 channels, 128 Hz | 2,132 rows, 2,548 features |
| Classes | Relaxed, stress | Negative, neutral, positive |
| Test method | Whole participants held out | Rows held out |

For SAM 40, relaxation trials are labelled *relaxed*, and the Stroop, arithmetic and mirror image trials are labelled *stress*. The labels describe the task, not a measured stress level.

The data files are not included in this repository. Download them from their sources and follow their terms.

## Method

1. **Analysis:** signal quality, band power, and a relaxed against stress comparison.
2. **Cleaning:** 1 to 45 Hz zero-phase Butterworth filter, bad channel replacement and spike interpolation. Eye and muscle artefacts are not removed.
3. **Windowing:** non-overlapping 4-second windows, 2,880 in total (720 relaxed, 2,160 stress).
4. **Features:** band power, standard deviation, skewness, kurtosis and Hjorth parameters, 15 per channel and 480 per window.
5. **Testing:** five folds with whole participants held out. A shuffled split is run for comparison.
6. **Statistics:** Wilcoxon signed-rank tests across the 40 participants with Holm correction.

## Models

| Family | Models |
| --- | --- |
| Baseline | Most frequent class |
| Classical | Logistic Regression, SVM, KNN, Naive Bayes, Decision Tree, Random Forest, Random Forest (top 100), XGBoost, LightGBM |
| Deep learning | MLP, 1D CNN, LSTM, BiLSTM, CNN-LSTM, EEGNet, Transformer |
| Ensemble | Majority vote of classical, deep and all models |

## Results on SAM 40 (unseen participants)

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

Macro F1 gives both classes equal weight, so it is the better column to compare. Class-weighted runs were added after the main comparison. Deep models were trained with one random seed and no model was tuned.

![Random split against unseen participants for the classical models](analysis/sam40_ml/random_vs_participant.png)

### Explanations

![SHAP summary for XGBoost](paper/results/shap_summary.png)

Gamma power at the forehead electrode Fp2 had the largest SHAP effect. LIME and SHAP shared only 36% of their top ten features over eight test windows, so single explanations should be read with care.

## Results on the emotion table (held-out rows)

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

The authors of this dataset recorded two people and computed features over one-second windows starting every half second. A row-level split puts both people and neighbouring windows on both sides, so these scores are optimistic. Details: [run configuration](benchmark-results/run.json), [split](benchmark-results/split.csv), [per-class reports](benchmark-results/reports.json), [paired comparisons](benchmark-results/paired_comparisons.csv).

## How to run

Use Python 3.12 and run every command from the repository root.

```bash
python -m pip install -r requirements-benchmark.txt
python -m unittest discover -s tests
```

### SAM 40 study

Download SAM 40 and arrange the files like this:

```text
data/
  Coordinates.locs
  raw_data/
  filtered_data/
```

Then run the steps in order:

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
```

The last step draws the paper figures and also needs the emotion table saved as `data/datasets/eeg_data.csv`.

Deep learning is the slowest step. Add `--trial` to `train_sam40_dl.py` to time one fold per model first.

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
| `paper/` | Extra experiments and their results |
| `notebooks/`, `outputs/` | Earlier exploration |

Scripts and notebooks outside the two pipelines above belong to the earlier version of the project. Their scores use different data and splits and are replaced by the results here.

## Limitations

- Labels follow the task, not self-reported stress.
- Only 40 people in the main study.
- Eye and muscle artefacts are not removed.
- No hyperparameter tuning, and one random seed per network.
- This is a research project. It is not a medical or diagnostic tool.

## References

- Ghosh, R. et al. *SAM 40: Dataset of 40 subject EEG recordings to monitor the induced-stress while performing Stroop color-word test, arithmetic task, and mirror image recognition task.* Data in Brief, 2022. [DOI](https://doi.org/10.1016/j.dib.2021.107772)
- Bird, J. J., Ekart, A., Buckingham, C. D. and Faria, D. R. *Mental Emotional Sentiment Classification with an EEG-based Brain-machine Interface.* DISP, 2019. [Paper](https://jordanjamesbird.com/publications/Mental-Emotional-Sentiment-Classification-with-an-EEG-based-Brain-machine-Interface.pdf)

Project materials are for academic and non-commercial use.
