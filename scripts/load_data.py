import os
import re
import numpy as np
from scipy.io import loadmat
from tqdm import tqdm

DATA_DIR = './data/filtered_data/'
OUTPUT_X = './data/X_eeg.npy'
OUTPUT_Y = './data/y_labels.npy'
OUTPUT_SUBJECTS = './data/subject_ids.npy'

# The task in the filename decides the label: 0 = relaxed, 1 = stress
TASK_LABELS = {'Relax': 0, 'Arithmetic': 1, 'Mirror_image': 1, 'Stroop': 1}
FILE_PATTERN = re.compile(r'^(?P<task>.+)_sub_(?P<subject>\d+)_trial\d+\.mat$')


def parse_filename(name):
    """Return (label, subject number) for a file such as Relax_sub_1_trial1.mat"""
    match = FILE_PATTERN.match(name)
    if match is None or match['task'] not in TASK_LABELS:
        raise ValueError(f"Unexpected filename: {name}")
    return TASK_LABELS[match['task']], int(match['subject'])


def find_eeg_key(mat):
    for k in mat:
        if not k.startswith("__"):
            val = mat[k]
            if isinstance(val, np.ndarray) and val.ndim == 2 and val.shape[0] in [32, 64]:
                return k
    return None


def main():
    mat_files = sorted(f for f in os.listdir(DATA_DIR) if f.endswith('.mat'))
    print(f"🔍 Found {len(mat_files)} .mat files. Starting to load...")

    eeg_list, label_list, subject_list = [], [], []
    for file in tqdm(mat_files):
        label, subject = parse_filename(file)
        mat = loadmat(os.path.join(DATA_DIR, file))
        key = find_eeg_key(mat)
        if key is None:
            print(f"⚠️ Skipping {file} — no valid EEG data found.")
            continue
        eeg_list.append(mat[key])
        label_list.append(label)
        subject_list.append(subject)

    X = np.array(eeg_list)
    y = np.array(label_list)
    subjects = np.array(subject_list)

    print(f"\n✅ Done. Loaded {X.shape[0]} EEG segments from {len(np.unique(subjects))} participants.")
    print(f"📐 EEG shape: {X.shape} | Relaxed: {np.sum(y == 0)}, Stress: {np.sum(y == 1)}")

    np.save(OUTPUT_X, X)
    np.save(OUTPUT_Y, y)
    np.save(OUTPUT_SUBJECTS, subjects)
    print(f"💾 Saved: {OUTPUT_X}, {OUTPUT_Y} and {OUTPUT_SUBJECTS}")


if __name__ == '__main__':
    main()
