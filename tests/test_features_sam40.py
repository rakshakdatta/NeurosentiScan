import unittest

import numpy as np

from scripts.features_sam40 import (SAMPLING_RATE, extract_features, feature_names,
                                    participant_folds, prepare_fold)


class FeatureTests(unittest.TestCase):
    def test_a_10_hz_wave_is_mostly_alpha(self):
        time = np.arange(4 * SAMPLING_RATE) / SAMPLING_RATE
        features = extract_features(np.sin(2 * np.pi * 10 * time).reshape(1, 1, -1))
        values = dict(zip(feature_names(["Cz"]), features[0]))
        self.assertEqual(features.shape, (1, 15))
        self.assertGreater(values["Cz_rel_alpha"], 0.95)
        self.assertAlmostEqual(float(values["Cz_std"]), 0.707, places=2)

    def test_each_participant_is_tested_once_and_never_trained_on_then(self):
        participants = np.repeat(np.arange(10), 8)
        y = np.tile([0, 1, 1, 1], 20)
        tested = []
        for train, test in participant_folds(y, participants):
            self.assertFalse(set(participants[train]) & set(participants[test]))
            tested.extend(np.unique(participants[test]))
        self.assertEqual(sorted(tested), list(range(10)))

    def test_scaling_and_selection_ignore_test_rows(self):
        rng = np.random.default_rng(42)
        X, y = rng.normal(size=(40, 6)), np.tile([0, 1], 20)
        train, test = np.arange(30), np.arange(30, 40)
        first, _ = prepare_fold(X, y, train, test, k=3)
        changed = X.copy()
        changed[test] *= 1000
        second, _ = prepare_fold(changed, y, train, test, k=3)
        np.testing.assert_allclose(first, second)


if __name__ == "__main__":
    unittest.main()
