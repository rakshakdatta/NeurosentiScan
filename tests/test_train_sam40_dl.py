import unittest

import numpy as np

from scripts.train_sam40_dl import MODELS, build_model, normalise, validation_split


class DeepTrainingTests(unittest.TestCase):
    def test_validation_participants_are_not_used_for_fitting(self):
        participants = np.repeat(np.arange(32), 4)
        y = np.tile([0, 1, 1, 1], 32)
        fit, validation = validation_split(np.arange(128), y, participants, "participant")
        self.assertFalse(set(participants[fit]) & set(participants[validation]))
        self.assertEqual(len(np.unique(participants[validation])), 6)

    def test_scaling_is_measured_on_fit_rows_only(self):
        X = np.random.default_rng(42).normal(size=(10, 8, 3))
        changed = X.copy()
        changed[8:] *= 1000
        fit = np.arange(8)
        np.testing.assert_allclose(normalise(X, fit)[fit], normalise(changed, fit)[fit])

    def test_every_model_gives_two_class_probabilities(self):
        for name in MODELS:
            shape = (480,) if name == "mlp" else (512, 32)
            output = build_model(name, shape)(np.zeros((2, *shape), dtype="float32"))
            self.assertEqual(tuple(output.shape), (2, 2), name)


if __name__ == "__main__":
    unittest.main()
