import unittest
import numpy as np
from bounded_waveform import refine_interval


class BoundedWaveformTests(unittest.TestCase):
    rate = 16000

    def sound(self):
        x = np.zeros(6400, dtype=np.float32)
        x[1600:3200] = .25*np.sin(2*np.pi*200*np.arange(1600)/self.rate)
        return x

    def test_short_and_long_edges_move_toward_isolated_sound(self):
        x = self.sound()
        for a,b in [(1712,3088),(1488,3312),(1488,3088),(1712,3312)]:
            left,right,_=refine_interval(x,self.rate,a,b,1280,3840)
            self.assertLess(abs(left-1600),abs(a-1600))
            self.assertLess(abs(right-3200),abs(b-3200))

    def test_continuous_sound_is_not_blindly_extended(self):
        x=np.full(6400,.2,dtype=np.float32)
        self.assertEqual(refine_interval(x,self.rate,1600,3200,1280,3840)[:2],(1600,3200))

    def test_silence_has_no_active_anchor(self):
        x=np.zeros(6400,dtype=np.float32)
        self.assertEqual(refine_interval(x,self.rate,1600,3200,1280,3840)[2]['status'],'no_active_anchor')

    def test_antiphase_stereo_is_not_silence(self):
        x=self.sound()
        self.assertEqual(refine_interval(x,self.rate,1712,3088,1280,3840)[:2],
                         refine_interval(np.column_stack((x,-x)),self.rate,1712,3088,1280,3840)[:2])

    def test_unobserved_future_and_played_history_do_not_change_result(self):
        x=self.sound(); y=x.copy(); y[3840:]=np.nan; y[:1280]=np.nan
        self.assertEqual(refine_interval(x,self.rate,1712,3088,1280,3840),
                         refine_interval(y,self.rate,1712,3088,1280,3840))

    def test_played_audio_is_never_revised(self):
        x=self.sound()
        a,b,_=refine_interval(x,self.rate,1600,3088,1760,3840)
        self.assertGreaterEqual(a,1760)
        self.assertLessEqual(b,3840)

    def test_no_future_wait_when_tail_not_yet_observed(self):
        x=self.sound()
        a,b,_=refine_interval(x,self.rate,1712,3088,1280,3088)
        self.assertLessEqual(b,3088)

    def test_shift_limit_and_invalid_cursors(self):
        x=self.sound()
        a,b,_=refine_interval(x,self.rate,2100,2600,1280,3840)
        self.assertLessEqual(abs(a-2100),320);self.assertLessEqual(abs(b-2600),320)
        with self.assertRaises(ValueError):refine_interval(x,self.rate,1600,3200,1280,3000)
        with self.assertRaises(ValueError):refine_interval(x,self.rate,3200,1600,1280,3840)


if __name__ == '__main__':
    unittest.main()
