import unittest

import numpy as np

from confirmation_replay import confirmed_decisions
from features import HOP
from native_render import decisions, render_gain


class PersistenceTests(unittest.TestCase):
    def signals(self, count=90):
        p = np.tile([1.,0.,0.,0.,0.],(count,1))
        return p,(np.arange(count)+1)*.01

    def test_default_preserves_original_decisions(self):
        p,ready = self.signals()
        p[10:40] = [0,0,1,0,0]
        self.assertEqual(confirmed_decisions(p,ready,.9),decisions(p,ready,.9))

    def test_short_spikes_are_rejected_without_losing_half_a_long_event(self):
        p,ready = self.signals()
        p[5:11] = [0,0,1,0,0]  # 60ms erroneous burst in normal speech.
        p[30:60] = [0,0,1,0,0]  # 300ms target.
        spans = confirmed_decisions(p,ready,.9,20)
        gain = render_gain(len(p)*HOP,spans)
        np.testing.assert_array_equal(gain[:40*HOP],np.ones(40*HOP))
        self.assertGreaterEqual(np.mean(gain[30*HOP:60*HOP] <= 10**(-6/20)),.5)
        np.testing.assert_array_equal(gain[60*HOP:],np.ones(30*HOP))

    def test_negative_frame_breaks_confirmation_and_future_cannot_revise_past(self):
        p,ready = self.signals()
        p[10:25] = [0,0,1,0,0]
        p[26:41] = [0,0,1,0,0]
        self.assertEqual(confirmed_decisions(p,ready,.9,20),[])
        p[50:80] = [0,0,1,0,0]
        prefix = confirmed_decisions(p[:75],ready[:75],.9,20)
        complete = confirmed_decisions(p,ready,.9,20)
        self.assertEqual(prefix,[s for s in complete if s["end"] <= 75*HOP])

    def test_expired_long_confirmation_never_rewrites_played_audio(self):
        p,ready = self.signals()
        p[10:40] = [0,0,1,0,0]
        spans = confirmed_decisions(p,ready+.2,.9,20)
        self.assertTrue(spans)
        np.testing.assert_array_equal(render_gain(len(p)*HOP,spans),np.ones(len(p)*HOP))

    def test_unsupported_confirmation_is_rejected(self):
        p,ready = self.signals()
        for value in (0,2,3.5):
            with self.assertRaises(ValueError):
                confirmed_decisions(p,ready,.9,value)


if __name__ == "__main__":
    unittest.main()
