import unittest

import numpy as np

from scripts.ensemble_sam40 import majority_vote
from scripts.explain_sam40 import overlap, pick_samples, top_features


class ExplanationTests(unittest.TestCase):
    def test_most_votes_win_and_a_tie_counts_as_stress(self):
        votes = [np.array([0, 1, 1]), np.array([0, 1, 0]), np.array([1, 0, 1]), np.array([0, 0, 0])]
        np.testing.assert_array_equal(majority_vote(votes), [0, 1, 1])

    def test_a_missing_prediction_is_rejected(self):
        with self.assertRaises(ValueError):
            majority_vote([np.array([0, -1])])

    def test_top_features_use_size_not_sign(self):
        top = top_features(np.array([0.1, -5.0, 2.0, 0.0]), k=2)
        self.assertEqual(top, {1, 2})
        self.assertEqual(overlap(top, {2, 3}), 0.5)

    def test_samples_cover_right_and_wrong_answers_for_both_classes(self):
        actual = np.repeat([0, 1], 10)
        predicted = np.tile([0, 1], 10)
        chosen = pick_samples(actual, predicted)
        cases = {(int(actual[i]), bool(actual[i] == predicted[i])) for i in chosen}
        self.assertEqual(len(chosen), 8)
        self.assertEqual(len(cases), 4)


if __name__ == "__main__":
    unittest.main()
