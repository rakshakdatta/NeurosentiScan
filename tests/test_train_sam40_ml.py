import unittest

import numpy as np

from scripts.train_sam40_ml import out_of_fold, score


class TrainingTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.participants = np.repeat(np.arange(10), 8)
        self.y = np.tile([0, 1, 1, 1], 20)
        self.X = rng.normal(size=(80, 3)) + self.y[:, None] * 10

    def test_every_window_is_predicted_under_both_splits(self):
        for protocol in ("random", "participant"):
            predicted = out_of_fold("logistic", protocol, self.X, self.y, self.participants)
            np.testing.assert_array_equal(predicted, self.y)

    def test_always_saying_stress_gets_a_low_macro_f1(self):
        scores, per_person = score(self.y, np.ones_like(self.y), self.participants)
        self.assertAlmostEqual(scores["accuracy"], 0.75)
        self.assertAlmostEqual(scores["macro_f1"], 3 / 7)
        self.assertEqual(scores["relaxed_recall"], 0)
        self.assertEqual(len(per_person), 10)


if __name__ == "__main__":
    unittest.main()
