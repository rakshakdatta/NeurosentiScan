"""Stage 2: clean the raw SAM 40 recordings and compare with the authors' version.

Run from the repository root:  python scripts/clean_sam40.py
Writes cleaned recordings to data/cleaned_data/ and a report to analysis/sam40_cleaning/.
Raw data is only read. Each recording is cleaned on its own, so nothing is learned
across participants.
"""
from pathlib import Path

import numpy as np
from scipy.io import loadmat, savemat
from scipy.signal import butter, sosfiltfilt

SAMPLING_RATE = 128        # Hz
LOW_CUT, HIGH_CUT = 1, 45  # Hz: removes slow drift and high-frequency noise
SPIKE_LIMIT = 100          # microvolts from the channel median
SPIKE_PAD = 6              # samples (about 50 ms) also replaced on each side of a spike
FLAT_STD = 0.5             # microvolts
BAD_CHANNEL_SCORE = 5      # robust z-score of a channel's spread within one recording

RAW_DIR = Path("data/raw_data")
CLEAN_DIR = Path("data/cleaned_data")
REPORT_DIR = Path("analysis/sam40_cleaning")


def bandpass(signal):
    """Zero-phase band-pass filter, applied along time for every channel."""
    sos = butter(4, (LOW_CUT, HIGH_CUT), btype="bandpass", fs=SAMPLING_RATE, output="sos")
    return sosfiltfilt(sos, signal - signal.mean(axis=1, keepdims=True), axis=1)


def find_bad_channels(signal):
    """Channels that are flat, or far noisier than the other channels."""
    spread = np.median(np.abs(signal - np.median(signal, axis=1, keepdims=True)), axis=1)
    log_spread = np.log(spread + 1e-12)
    middle = np.median(log_spread)
    scale = 1.4826 * np.median(np.abs(log_spread - middle)) + 1e-12
    noisy = (log_spread - middle) / scale > BAD_CHANNEL_SCORE
    return noisy | (signal.std(axis=1) < FLAT_STD)


def replace_bad_channels(signal, bad):
    """Replace each bad channel with the average of the good ones (a simple estimate)."""
    cleaned = signal.copy()
    if bad.any() and not bad.all():
        cleaned[bad] = signal[~bad].mean(axis=0)
    return cleaned


def remove_spikes(signal):
    """Replace large swings by a straight line between the surrounding samples."""
    cleaned = signal.copy()
    replaced = np.zeros(signal.shape, dtype=bool)
    time = np.arange(signal.shape[1])
    window = np.ones(2 * SPIKE_PAD + 1)
    for row, channel in enumerate(signal):
        spikes = np.abs(channel - np.median(channel)) > SPIKE_LIMIT
        if not spikes.any():
            continue
        spikes = np.convolve(spikes, window, mode="same") > 0
        if spikes.all():
            continue
        cleaned[row, spikes] = np.interp(time[spikes], time[~spikes], channel[~spikes])
        replaced[row] = spikes
    return cleaned, replaced


def clean(signal):
    filtered = bandpass(signal)
    bad = find_bad_channels(filtered)
    repaired, replaced = remove_spikes(replace_bad_channels(filtered, bad))
    return repaired, bad, replaced


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    from analyze_sam40 import analyse, channel_names, compare_classes

    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    names = channel_names()
    files = sorted(RAW_DIR.glob("*.mat"))
    print(f"Cleaning {len(files)} recordings...", flush=True)

    log = []
    for path in files:
        signal, bad, replaced = clean(loadmat(path)["Data"])
        savemat(CLEAN_DIR / path.name, {"Clean_data": signal})
        authors = loadmat(Path("data/filtered_data") / path.name)["Clean_data"]
        agreement = np.median([np.corrcoef(a, b)[0, 1] for a, b in zip(signal, authors)])
        log.append({"file": path.name,
                    "bad_channels": int(bad.sum()),
                    "bad_channel_names": " ".join(np.array(names)[bad]),
                    "samples_replaced_pct": 100 * replaced.mean(),
                    "correlation_with_authors": agreement})
    log = pd.DataFrame(log)

    print("Comparing raw, authors' and our cleaned data...", flush=True)
    sources = {"raw": ("data/raw_data", "Data"),
               "authors": ("data/filtered_data", "Clean_data"),
               "ours": (str(CLEAN_DIR), "Clean_data")}
    recordings, bands, spectra = [], [], {}
    for source, location in sources.items():
        table, band_table, freqs, psd = analyse(source, location)
        recordings.append(table)
        bands.append(band_table)
        spectra[source] = (freqs, psd)

    quality = pd.concat(recordings).groupby("source", sort=False).agg(
        median_std_uv=("std_uv", "median"), worst_swing_uv=("max_swing_uv", "max"),
        mean_large_swing_pct=("large_swing_pct", "mean"),
        recordings_with_large_swing=("large_swing_pct", lambda values: int((values > 0).sum())))
    comparison = compare_classes(pd.concat(bands))

    log.to_csv(REPORT_DIR / "cleaning_log.csv", index=False)
    quality.to_csv(REPORT_DIR / "quality_before_after.csv")
    comparison.to_csv(REPORT_DIR / "relaxed_vs_stress.csv", index=False)

    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    for source, (freqs, psd) in spectra.items():
        ax.semilogy(freqs, psd, label=source)
    ax.set(title="Mean power spectrum before and after cleaning", xlabel="Hz", ylabel="power")
    ax.legend()
    fig.savefig(REPORT_DIR / "spectrum.png", dpi=140)
    plt.close(fig)

    example = "Relax_sub_1_trial1.mat"
    fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True, layout="constrained")
    for axis, (source, (folder, key)) in zip(axes, sources.items()):
        signal = loadmat(Path(folder) / example)[key]
        axis.plot(np.arange(signal.shape[1]) / SAMPLING_RATE, signal[0], linewidth=0.8)
        axis.set(title=f"{source}: {example}, channel {names[0]}", ylabel="microvolts")
    axes[-1].set_xlabel("seconds")
    fig.savefig(REPORT_DIR / "signal.png", dpi=140)
    plt.close(fig)

    print(f"\nRecordings with a bad channel: {(log['bad_channels'] > 0).sum()} of {len(log)}")
    print(f"Bad channels replaced in total: {log['bad_channels'].sum()}")
    print(f"Samples replaced as spikes: mean {log['samples_replaced_pct'].mean():.3f}%, "
          f"worst recording {log['samples_replaced_pct'].max():.2f}%")
    print(f"Median correlation with the authors' cleaning: {log['correlation_with_authors'].median():.3f}")
    print("\nData quality:\n", quality.T.round(3).to_string(), sep="")
    print("\nRelative band power, relaxed vs stress:\n", comparison.round(4).to_string(index=False), sep="")
    print(f"\nSaved cleaned data to {CLEAN_DIR} and the report to {REPORT_DIR}")


if __name__ == "__main__":
    main()
