"""The sound engine on its own, without a sound card and without a Launchpad."""
import os
import sys
import time
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from padwork import engine as eng  # noqa: E402

RATE = eng.SR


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
        self.e = e = eng.Engine()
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

    def test_pieces_of_a_song_fit_together_again(self):
        """a recording cut into overlapping pieces on two layers has to come back without any difference"""
        e, rng, n, F = self.e, np.random.default_rng(1), RATE * 4, 88
        x = (rng.normal(size=(n, 2)) * 4000).astype('i2')
        cuts = [0, *np.sort(rng.choice(np.arange(2000, n - 2000, 700), 40, False)), n]
        up = (np.arange(F) + .5) / F
        whole, pools, ev = np.zeros((n, 2), 'i4'), ([], []), []
        for i, (a, b) in enumerate(zip(cuts, cuts[1:])):
            s, t, k = max(0, a - F // 2), min(n, b + F // 2), i % 2
            w = np.ones(t - s)
            w[:F] = up if a else 1
            w[-F:] = 1 - up if b < n else 1
            p = np.round(x[s:t] * w[:, None]).astype('i2')
            whole[s:t] += p
            ev.append((a, 0, 1.0, k, [(k, s, sum(map(len, pools[k])), len(p))]))
            pools[k].append(p)
        for k in (0, 1):
            e.pool(k, np.concatenate(pools[k]))
        e.events(ev, n / RATE)
        e.send(eng.MASTER, 0, .5)                           # below the limiter
        same = lambda y, a: self.assertLess(np.abs(y * 2 * 32768 - whole[a:a + y.shape[1]].T * (32768 / 32767)).max(), .01)
        e.send(eng.PLAY)
        same(e.render(n), 0)
        e.send(eng.SEEK, 0, 2.5)                            # from the middle: what is already ringing starts there too
        e.render(1000)
        same(e.render(20000), int(2.5 * RATE) + 1000)
        e.send(eng.MUTE, 0, 1)                              # a layer that is switched off and on again
        e.render(8000)
        e.send(eng.MUTE, 0, 0)
        e.render(2000)
        same(e.render(20000), int(2.5 * RATE) + 31000)

    def test_a_player_on_time_and_late(self):
        """a pad pressed at the right place plays that place's own piece, also when it comes a little late"""
        e = self.e
        x = np.zeros((RATE, 2), 'i2')
        x[100:20100] = 8000
        e.pool(0, x)
        e.events([(RATE, 0, 1.0, 0, [(0, RATE - 100, 0, 30000)]), (2 * RATE, 0, 1.0, 0, [(0, 2 * RATE - 100, 0, 30000)])], 3.0)
        e.send(eng.ALONG, 1)
        e.send(eng.AUTO, 0, 0)
        e.send(eng.PLAY)
        e.render(int(1.05 * RATE))                          # 50 ms after the first one
        e.L.pw_midi_in(e.e, 0x90, 81, 127)
        y = np.abs(e.render(RATE // 2)).max(0)
        self.assertGreater(y[300], .2, 'it starts at the pad\'s moment, not at the beginning of the piece')
        self.assertAlmostEqual(np.where(y > .1)[0][-1] / RATE, 20000 / RATE, delta=.01)
        e.render(int(.2 * RATE))                            # 1.75
        e.L.pw_midi_in(e.e, 0x90, 81, 127)                  # far too early: just the sound of the pad
        e.render(RATE)
        s = e.state()
        self.assertEqual((s['hits'], s['misses']), (1, 1))
        self.assertAlmostEqual(s['early'], .05, delta=.01)

    def test_other_sound_cards(self):
        """most sound cards run at 48000: pitch, loudness and timing have to survive the conversion"""
        e = self.e
        for hz, rate in ((440, 48000), (15000, 48000), (440, 96000), (5000, 32000)):
            t = np.arange(RATE) / RATE
            e.sample(5, np.repeat(np.sin(2 * np.pi * hz * t)[None], 2, 0).astype('f4') * .4)
            e.slot(5, 1, 1, False, .05, 0, 0, (1, 1, 1))
            e.send(eng.HIT, 5, 1.0, -1)
            y = np.zeros((rate // 2, 2), 'f4')
            e.L.pw_render_at(e.e, y, len(y), rate)
            y = y[rate // 10:, 0]
            k = np.arange(len(y)) / rate
            A = np.stack([np.sin(2 * np.pi * hz * k), np.cos(2 * np.pi * hz * k)], 1)
            fit = A @ np.linalg.lstsq(A, y, rcond=None)[0]
            self.assertAlmostEqual(np.abs(fit).max(), .4, delta=.01)
            self.assertLess(np.abs(y - fit).max(), .4e-3, f'{hz} at {rate}')
            e.send(eng.SILENCE)
            e.render(8000)

    def test_opens_and_closes(self):
        e = eng.Engine()
        self.assertTrue(e.open_audio(silent=True))
        e.L.pw_lights_start(e.e)
        time.sleep(.3)
        e.close()


if __name__ == '__main__':
    unittest.main()
