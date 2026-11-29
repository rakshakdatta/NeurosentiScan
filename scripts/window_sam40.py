"""Stage 3: build the recording table and cut recordings into short windows.

Run from the repository root:  python scripts/window_sam40.py   (after clean_sam40.py)
Writes the arrays to data/windows/ and the tables to analysis/sam40_windows/.
Every window keeps its participant, so that later splits can keep one person
entirely in training or entirely in testing.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat

SAMPLING_RATE = 128   # Hz
WINDOW_SECONDS = 4    # windows do not overlap; a shorter remainder is dropped

SOURCES = {"ours": Path("data/cleaned_data"), "authors": Path("data/filtered_data")}
WINDOW_DIR = Path("data/windows")
REPORT_DIR = Path("analysis/sam40_windows")
CLEANING_LOG = Path("analysis/sam40_cleaning/cleaning_log.csv")


def cut_windows(signal, size):
    """Cut (channels, samples) into (windows, channels, size) without overlap."""
    count = signal.shape[1] // size
    if count == 0:
        raise ValueError("The recording is shorter than one window.")
    return np.stack([signal[:, i * size:(i + 1) * size] for i in range(count)])


def recording_table(files):
    """One row per recording, read from names such as Relax_sub_1_trial1.mat."""
    table = pd.DataFrame({"file": sorted(files)})
    parts = table["file"].str.extract(r"^(?P<task>.+)_sub_(?P<participant>\d+)_trial(?P<trial>\d+)\.mat$")
    if parts.isna().any().any():
        raise ValueError("Unexpected filename in the recordings.")
    table = table.join(parts.astype({"participant": int, "trial": int}))
    table["label"] = (table["task"] != "Relax").astype(int)
    return table.sort_values(["participant", "task", "trial"], ignore_index=True)


def window_table(recordings, windows_per_recording):
    """Repeat each recording row once per window and number the windows."""
    table = recordings.loc[recordings.index.repeat(windows_per_recording)].reset_index(drop=True)
    table["window"] = np.tile(np.arange(windows_per_recording), len(recordings))
    table["start_second"] = table["window"] * WINDOW_SECONDS
    return table


def main():
    size = WINDOW_SECONDS * SAMPLING_RATE
    recordings = recording_table(path.name for path in SOURCES["ours"].glob("*.mat"))
    if recordings.empty:
        raise SystemExit("No cleaned recordings found. Run scripts/clean_sam40.py first.")
    WINDOW_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    for source, folder in SOURCES.items():
        print(f"Cutting {source} recordings...", flush=True)
        X = np.concatenate([cut_windows(loadmat(folder / name)["Clean_data"], size)
                            for name in recordings["file"]]).astype("float32")
        windows = window_table(recordings, len(X) // len(recordings))
        np.savez(WINDOW_DIR / f"{source}.npz", X=X, y=windows["label"].to_numpy(),
                 participant=windows["participant"].to_numpy())
        print(f"  shape {X.shape} (windows, channels, samples)")

    # Join the cleaning results on to each recording
    quality = pd.read_csv(CLEANING_LOG)[["file", "bad_channels", "samples_replaced_pct"]]
    recordings = recordings.merge(quality, on="file", how="left", validate="one_to_one")
    windows = window_table(recordings, len(X) // len(recordings))

    per_task = windows.pivot_table(index="task", columns="label", values="window",
                                   aggfunc="count", fill_value=0)
    per_participant = windows.groupby("participant").agg(
        windows=("window", "count"), stress_share=("label", "mean"),
        bad_channels_per_recording=("bad_channels", "mean"),
        samples_replaced_pct=("samples_replaced_pct", "mean"))

    recordings.to_csv(REPORT_DIR / "recordings.csv", index=False)
    windows.to_csv(REPORT_DIR / "windows.csv", index=False)
    per_participant.to_csv(REPORT_DIR / "per_participant.csv")

    print(f"\nRecordings: {len(recordings)} | Windows: {len(windows)} | "
          f"Participants: {windows['participant'].nunique()}")
    print("\nWindows per task and label:\n", per_task.to_string(), sep="")
    print("\nWindows per participant:", sorted(per_participant["windows"].unique().tolist()))
    print("\nParticipants with the most samples replaced:\n",
          per_participant.nlargest(5, "samples_replaced_pct").round(3).to_string(), sep="")
    print(f"\nSaved arrays to {WINDOW_DIR} and tables to {REPORT_DIR}")


if __name__ == "__main__":
    main()
