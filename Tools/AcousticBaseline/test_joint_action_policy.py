import unittest
import numpy as np
from joint_action_policy import ActionPolicy
from native_render import decisions


def cell(a, b):
    return {'cell_start': a, 'cell_end': b}


class ActionPolicyTests(unittest.TestCase):
    def test_original_ten_ms_rule_is_preserved(self):
        rng = np.random.default_rng(24)
        values = rng.random(200)
        values[20:40] = 1
        p = np.column_stack((1 - values, np.zeros(len(values)), values))
        ready = (np.arange(len(p)) + 1) / 100 + .04
        actual = []
        policy = ActionPolicy(.7, (2,))
        for i, scores in enumerate(p):
            actual += policy.push([cell(i * 160, (i + 1) * 160)], scores[None], float(ready[i]))
        self.assertEqual(actual, decisions(p, ready, .7))

    def test_two_twenty_ms_cells_confirm_forty_ms(self):
        policy = ActionPolicy(.995)
        spans = policy.push([cell(0, 320), cell(320, 640)], [[0, 1], [0, 1]], .06)
        self.assertEqual([(r['start'], r['end']) for r in spans], [(0, 640)])

    def test_gap_breaks_confirmation(self):
        policy = ActionPolicy(.995)
        self.assertEqual(policy.push([cell(0, 320)], [[0, 1]], .02), [])
        self.assertEqual(policy.push([cell(640, 960)], [[0, 1]], .06), [])
        self.assertEqual(policy.push([cell(960, 1280)], [[0, 1]], .08)[0]['start'], 640)

    def test_duplicate_with_changed_probability_cannot_revise_committed_cells(self):
        policy = ActionPolicy(.995)
        policy.push([cell(0, 320), cell(320, 640)], [[0, 1], [0, 1]], .06)
        spans = policy.push([cell(320, 640), cell(640, 960)], [[1, 0], [0, 1]], .08)
        self.assertEqual([(r['start'], r['end']) for r in spans], [(0, 960)])

    def test_rejected_duplicate_does_not_become_a_positive_later(self):
        policy = ActionPolicy(.995)
        policy.push([cell(0, 320)], [[1, 0]], .02)
        self.assertEqual(policy.push([cell(0, 320), cell(320, 640)], [[0, 1], [0, 1]], .04), [])

    def test_individual_class_must_win(self):
        policy = ActionPolicy(.7, (2, 3))
        self.assertEqual(policy.push([cell(0, 640)], [[.2, 0, .4, .4]], .04), [])
        self.assertEqual(policy.push([cell(640, 1280)], [[.8, 0, .1, .1]], .08), [])

    def test_buffer_caps_retrospective_interval(self):
        policy = ActionPolicy(.5)
        spans = policy.push([cell(0, 3200)], [[0, 1]], .2)
        self.assertEqual((spans[0]['start'], spans[0]['end']), (1600, 3200))

    def test_unavailable_nonmonotonic_or_partial_source_is_rejected(self):
        policy = ActionPolicy(.5)
        with self.assertRaises(ValueError): policy.push([cell(0, 640)], [[0, 1]], .02)
        policy.push([cell(0, 640)], [[0, 1]], .04)
        with self.assertRaises(ValueError): policy.push([cell(640, 960)], [[0, 1]], .03)
        with self.assertRaises(ValueError): policy.push([cell(600, 800)], [[0, 1]], .05)
        with self.assertRaises(ValueError): policy.push([cell(640, 960)], [[.2, .3]], .06)


if __name__ == '__main__':
    unittest.main()
