"""Stage 1: explore the SAM 40 recordings before cleaning or modelling.

Run from the repository root:  python scripts/analyze_sam40.py
It only reads data/ and writes tables and plots to analysis/sam40/.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.signal import welch
from scipy.stats import wilcoxon

from load_data import parse_filename

SOURCES = {"raw": ("data/raw_data", "Data"), "filtered": ("data/filtered_data", "Clean_data")}
OUTPUT = Path("analysis/sam40")
SAMPLING_RATE = 128  # Hz, as published for SAM 40
BANDS = {"delta": (0.5, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30), "gamma": (30, 45)}
FLAT_STD = 0.5       # a channel that varies less than this (microvolts) is treated as flat
LARGE_SWING = 100    # microvolts from the channel median, a common sign of an artifact


def channel_names():
    lines = Path("data/Coordinates.locs").read_text().splitlines()
    return [line.split()[-1] for line in lines if line.strip()]


def relative_band_power(signal):
    """Share of 0.5-45 Hz power in each band, per channel."""
    freqs, psd = welch(signal, fs=SAMPLING_RATE, nperseg=2 * SAMPLING_RATE)
    total = psd[:, (freqs >= 0.5) & (freqs < 45)].sum(axis=1)
    shares = {band: psd[:, (freqs >= low) & (freqs < high)].sum(axis=1) / total
              for band, (low, high) in BANDS.items()}
    return freqs, psd, shares


def analyse(source, location=None):
    folder, key = location or SOURCES[source]
    recordings, bands, spectra = [], [], []
    for path in sorted(Path(folder).glob("*.mat")):
        label, subject = parse_filename(path.name)
        task = path.name.split("_sub_")[0]
        signal = loadmat(path)[key]
        finite = np.nan_to_num(signal)
        swing = np.abs(finite - np.median(finite, axis=1, keepdims=True))
        info = {"source": source, "file": path.name, "subject": subject, "task": task,
                "trial": int(path.stem.split("trial")[1]), "label": label}
        recordings.append({**info,
                           "channels": signal.shape[0], "samples": signal.shape[1],
                           "non_finite": int((~np.isfinite(signal)).sum()),
                           "flat_channels": int((finite.std(axis=1) < FLAT_STD).sum()),
                           "std_uv": finite.std(),
                           "max_swing_uv": swing.max(),
                           "large_swing_pct": 100 * (swing > LARGE_SWING).mean()})
        freqs, psd, shares = relative_band_power(finite)
        spectra.append(psd.mean(axis=0))
        bands.append({**info, **{band: values.mean() for band, values in shares.items()}})
    return pd.DataFrame(recordings), pd.DataFrame(bands), freqs, np.mean(spectra, axis=0)


def compare_classes(bands):
    """Average each participant first, so one person counts once in the test."""
    per_person = bands.groupby(["source", "subject", "label"])[list(BANDS)].mean()
    rows = []
    for source in bands["source"].unique():
        relaxed = per_person.loc[source].xs(0, level="label")
        stress = per_person.loc[source].xs(1, level="label")
        for band in BANDS:
            difference = stress[band] - relaxed[band]
            rows.append({"source": source, "band": band,
                         "relaxed_mean": relaxed[band].mean(), "stress_mean": stress[band].mean(),
                         "participants_higher_in_stress": int((difference > 0).sum()),
                         "participants": len(difference),
                         "p_wilcoxon": wilcoxon(difference).pvalue})
    return pd.DataFrame(rows)


def save(figure, name):
    figure.savefig(OUTPUT / name, dpi=140)
    plt.close(figure)


def plot_example(names):
    file = "Relax_sub_1_trial1.mat"
    fig, axes = plt.subplots(2, 1, figsize=(10, 5), sharex=True, layout="constrained")
    for axis, (source, (folder, key)) in zip(axes, SOURCES.items()):
        signal = loadmat(Path(folder) / file)[key]
        axis.plot(np.arange(signal.shape[1]) / SAMPLING_RATE, signal[0], linewidth=0.8)
        axis.set(title=f"{source}: {file}, channel {names[0]}", ylabel="microvolts")
    axes[-1].set_xlabel("seconds")
    save(fig, "signal_raw_vs_filtered.png")


def plot_spectra(spectra):
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    for source, (freqs, psd) in spectra.items():
        ax.semilogy(freqs, psd, label=source)
    ax.set(title="Mean power spectrum, all recordings and channels", xlabel="Hz", ylabel="power")
    ax.legend()
    save(fig, "spectrum_raw_vs_filtered.png")


def plot_bands(comparison):
    data = comparison[comparison["source"] == "filtered"]
    x = np.arange(len(data))
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    ax.bar(x - 0.2, data["relaxed_mean"], 0.4, label="relaxed")
    ax.bar(x + 0.2, data["stress_mean"], 0.4, label="stress")
    ax.set_xticks(x, data["band"])
    ax.set(title="Relative band power by class (filtered data)", ylabel="share of power")
    ax.legend()
    save(fig, "band_power_by_class.png")


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    recordings, bands, spectra = [], [], {}
    for source in SOURCES:
        print(f"Analysing {source} data...", flush=True)
        table, band_table, freqs, psd = analyse(source)
        recordings.append(table)
        bands.append(band_table)
        spectra[source] = (freqs, psd)
    recordings = pd.concat(recordings, ignore_index=True)
    bands = pd.concat(bands, ignore_index=True)

    summary = recordings.groupby("source").agg(
        recordings=("file", "count"), participants=("subject", "nunique"),
        non_finite=("non_finite", "sum"), flat_channels=("flat_channels", "sum"),
        median_std_uv=("std_uv", "median"), worst_swing_uv=("max_swing_uv", "max"),
        mean_large_swing_pct=("large_swing_pct", "mean"),
        recordings_with_large_swing=("large_swing_pct", lambda values: int((values > 0).sum())))
    balance = recordings[recordings["source"] == "filtered"].groupby(["label", "task"]).size()
    comparison = compare_classes(bands)

    recordings.to_csv(OUTPUT / "recordings.csv", index=False)
    bands.to_csv(OUTPUT / "band_power.csv", index=False)
    summary.to_csv(OUTPUT / "quality_summary.csv")
    comparison.to_csv(OUTPUT / "relaxed_vs_stress.csv", index=False)
    plot_example(channel_names())
    plot_spectra(spectra)
    plot_bands(comparison)

    print("\nRecordings per class and task:\n", balance.to_string(), sep="")
    print("\nData quality:\n", summary.T.to_string(), sep="")
    print("\nRelative band power, relaxed vs stress:\n", comparison.round(4).to_string(index=False), sep="")
    print(f"\nSaved tables and plots to {OUTPUT}")


if __name__ == "__main__":
    main()
