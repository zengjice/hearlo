"""Source/mask/phase contracts only; no neural forward or review writes."""
import unittest
import numpy as np
import contract as c


class ContractTests(unittest.TestCase):
    def test_tail_source_partition(self):
        for end in range(1280, 640001, 1280):
            rows = c.cells(end)
            self.assertEqual(rows[0]['cell_start'], end - 1280)
            self.assertEqual(rows[-1]['cell_end'], end)
            self.assertTrue(all(row['cell_end'] - row['cell_start'] == 320 for row in rows))
            self.assertTrue(all(x['cell_end'] == y['cell_start'] for x, y in zip(rows, rows[1:])))

    def test_future_sequence_positions_excluded(self):
        values = np.arange(7 * 1024, dtype=np.float32).reshape(7, 1024)
        packed = c.pack_numpy(values, 0)
        values[1:] = -100
        np.testing.assert_array_equal(packed, c.pack_numpy(values, 0))
        np.testing.assert_array_equal(packed[0, :, -1], values[0])
        self.assertTrue((packed[0, :, :-1] == 0).all())

    def test_full_sequence_preserved(self):
        values = np.arange(26 * 1024, dtype=np.float32).reshape(26, 1024)
        np.testing.assert_array_equal(c.pack_numpy(values, 25)[0].T, values)

    def test_future_audio_does_not_change_observed_input(self):
        raw = np.arange(64000, dtype=np.int16); before = c.slice_pcm(raw, 32000)
        raw[32000:] ^= np.int16(0x1234)
        np.testing.assert_array_equal(c.slice_pcm(raw, 32000), before)

    def test_partial_positive_does_not_authorize_whole_bin(self):
        self.assertFalse(c.positive_bin(0, 320, [(100, 300)], []))
        self.assertTrue(c.positive_bin(320, 640, [(300, 700)], []))

    def test_known_keep_has_priority(self):
        self.assertFalse(c.positive_bin(320, 640, [(0, 1000)], [(639, 800)]))
        self.assertFalse(c.positive_bin(320, 640, [], []))

    def test_unknown_or_unarrived_positions_rejected(self):
        with self.assertRaises(ValueError):
            c.pack_numpy(np.zeros((7, 1024), np.float32), 7)
        with self.assertRaises(ValueError):
            c.cells(640)
        with self.assertRaises(ValueError):
            c.slice_pcm(np.zeros(1280, np.int16), 2560)


if __name__ == '__main__':
    unittest.main()
