import unittest

import numpy as np

from scripts.window_sam40 import cut_windows, recording_table, window_table


class WindowTests(unittest.TestCase):
    def test_windows_keep_order_and_drop_the_remainder(self):
        signal = np.arange(22).reshape(2, 11)
        windows = cut_windows(signal, 4)
        self.assertEqual(windows.shape, (2, 2, 4))
        np.testing.assert_array_equal(windows[1, 0], [4, 5, 6, 7])

    def test_labels_and_participants_come_from_filenames(self):
        table = recording_table(["Stroop_sub_2_trial1.mat", "Relax_sub_1_trial3.mat"])
        self.assertEqual(table["participant"].tolist(), [1, 2])
        self.assertEqual(table["label"].tolist(), [0, 1])
        with self.assertRaises(ValueError):
            recording_table(["notes.mat"])

    def test_every_window_keeps_its_recording_details(self):
        table = window_table(recording_table(["Relax_sub_1_trial1.mat", "Stroop_sub_2_trial1.mat"]), 3)
        self.assertEqual(table["participant"].tolist(), [1, 1, 1, 2, 2, 2])
        self.assertEqual(table["window"].tolist(), [0, 1, 2, 0, 1, 2])


if __name__ == "__main__":
    unittest.main()
