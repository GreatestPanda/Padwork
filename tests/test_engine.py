"""The sound engine on its own, without a sound card and without a Launchpad."""
import os
import sys
import time
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from padwork import engine as eng  # noqa: E402

RATE = 48000                                                # the sound card runs at another rate than the sounds (44100)


def click(n=4410, a=.5):
    x = np.zeros((2, n), 'f4')
    x[:, 0] = a
    x[:, 1:] = a * .5 * np.exp(-np.arange(n - 1) / 600)
    return x


def starts(y):
    a = np.abs(y).max(0)
    return [i / RATE for i in range(1, len(a)) if a[i] > .1 and a[max(0, i - 400):i].max() < .09 * a[i] + 1e-3]


class Engine(unittest.TestCase):
    def setUp(self):
        self.e = e = eng.Engine(RATE)
        e.sample(0, click())
        e.sample(1, click(44100 * 2, .3))
        e.slot(0, 1, 1, False, .05, 0, 0, (1, 0, 0))
        e.slot(1, 1, 1, True, .05, 0, 1, (0, 0, 1))
        e.events([(0.5, 0, 1.0, 0), (1.0, 0.25, 1.0, 1), (1.5, 0, .5, 0), (2.0, 0, 1.0, 0)], 3.0)
        e.map([0, 1] + [None] * 62)
        e.send(eng.MASTER, 0, 1.0)

    def tearDown(self):
        self.e.close()

    def near(self, got, want, by):
        self.assertEqual(len(got), len(want), got)
        for a, b in zip(got, want):
            self.assertAlmostEqual(a, b, delta=by)

    def test_plays_on_time(self):
        self.e.send(eng.PLAY)
        y = self.e.render(RATE * 3)
        self.near(starts(y), [.5, 1, 1.5, 2], .001)
        self.assertLess(np.abs(y[:, int(1.36 * RATE):int(1.49 * RATE)]).max(), 1e-3, 'a held note has to end')

    def test_half_speed(self):
        self.e.send(eng.SPEED, 0, .5)
        self.e.send(eng.PLAY)
        self.near(starts(self.e.render(RATE * 5)), [1, 2, 3, 4], .002)

    def test_loop(self):
        self.e.send(eng.SEEK, 0, .4)
        self.e.send(eng.LOOP, 1, .4, .9)
        self.e.send(eng.PLAY)
        self.near(starts(self.e.render(RATE * 2)), [.1, .6, 1.1, 1.6], .002)

    def test_waits_for_the_right_pad(self):
        e = self.e
        e.send(eng.ALONG, 1)
        e.send(eng.AUTO, 0, 0)
        e.send(eng.WAIT, 1)
        e.send(eng.PLAY)
        e.render(RATE)
        s = e.state()
        self.assertTrue(s['waiting'])
        self.assertAlmostEqual(s['pos'], .5, delta=.01)
        seen = np.zeros(3)
        for _ in range(30):                                 # it blinks
            e.L.pw_paint(e.e, .02)
            seen = np.maximum(seen, e.leds()[0])
            time.sleep(.02)
        self.assertGreater(seen.min(), 40, 'the pad to press blinks white')
        e.L.pw_midi_in(e.e, 0x90, 81, 127)                  # the top left pad of the Launchpad
        e.render(RATE // 2)
        s = e.state()
        self.assertFalse(s['waiting'])
        self.assertEqual(s['hits'], 1)
        self.assertEqual(list(e.poll()), [(1, 0)])
        e.render(RATE)
        self.assertAlmostEqual(e.state()['pos'], 1.5, delta=.01)

    def test_launchpad_keys(self):
        e = self.e
        for m in ((0x90, 88, 127), (0x90, 88, 0), (0x90, 11, 127), (0xB0, 104, 127), (0xB0, 104, 0), (0x90, 89, 127), (0x90, 19, 127)):
            e.L.pw_midi_in(e.e, *m)
        self.assertEqual(list(e.poll()), [(1, 7), (2, 7), (1, 56), (3, 0), (4, 0), (3, 8), (3, 15)])

    def test_never_clips(self):
        for i in range(2, 42):
            self.e.sample(i, click(44100, .9))
            self.e.slot(i, 1, 1, False, .05, 0, 0, (1, 1, 1))
            self.e.send(eng.HIT, i, 1.0, -1)
        self.assertLessEqual(np.abs(self.e.render(RATE)).max(), 1.0)

    def test_records_what_is_played(self):
        e = self.e
        e.L.pw_record(e.e, 1)
        e.render(4800)
        e.send(eng.HIT, 0, 1, -1)
        e.render(4800)
        e.send(eng.HIT, 1, 1, -1)
        e.render(4800)
        e.send(eng.LIFT, 1, 0, 0)
        got = e.recorded()
        self.assertEqual([s for _, s, _, _ in got], [0, 1])
        self.near([t for t, _, _, _ in got], [.1, .2], .02)

    def test_opens_and_closes(self):
        e = eng.Engine()
        self.assertTrue(e.open_audio(silent=True))
        e.L.pw_lights_start(e.e)
        time.sleep(.3)
        e.close()


if __name__ == '__main__':
    unittest.main()
