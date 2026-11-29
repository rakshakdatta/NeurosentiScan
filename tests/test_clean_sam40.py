import unittest

import numpy as np

from scripts.clean_sam40 import SAMPLING_RATE, bandpass, clean, find_bad_channels, remove_spikes


class CleaningTests(unittest.TestCase):
    def setUp(self):
        self.time = np.arange(25 * SAMPLING_RATE) / SAMPLING_RATE
        rng = np.random.default_rng(42)
        self.signal = 10 * np.sin(2 * np.pi * 10 * self.time) + rng.normal(0, 1, (8, len(self.time)))

    def test_bandpass_removes_drift_and_keeps_alpha(self):
        drift = 200 * np.sin(2 * np.pi * 0.05 * self.time)
        filtered = bandpass(self.signal + drift)
        middle = slice(5 * SAMPLING_RATE, -5 * SAMPLING_RATE)
        np.testing.assert_allclose(filtered[:, middle], bandpass(self.signal)[:, middle], atol=1)
        self.assertGreater(filtered[:, middle].std(), 5)

    def test_flat_and_noisy_channels_are_found(self):
        self.signal[2] = 0
        self.signal[5] *= 50
        np.testing.assert_array_equal(np.flatnonzero(find_bad_channels(self.signal)), [2, 5])

    def test_spike_is_replaced_and_other_channels_are_unchanged(self):
        spiked = self.signal.copy()
        spiked[0, 1000:1010] += 500
        cleaned, replaced = remove_spikes(spiked)
        self.assertLess(np.abs(cleaned[0]).max(), 100)
        self.assertTrue(replaced[0, 1000:1010].all())
        np.testing.assert_array_equal(cleaned[1:], spiked[1:])

    def test_clean_keeps_shape_and_input(self):
        original = self.signal.copy()
        cleaned, _, _ = clean(self.signal)
        self.assertEqual(cleaned.shape, original.shape)
        np.testing.assert_array_equal(self.signal, original)


if __name__ == "__main__":
    unittest.main()
