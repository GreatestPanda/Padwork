"""Takes a small song with known sounds apart and puts it together again: finding, cutting, saving, playing."""
import json
import os
import shutil
import sys
import tempfile
import unittest

import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from padwork import cutup, engine as eng, hits, phrases, song, strokes  # noqa: E402
from padwork.board import Board, pages, save  # noqa: E402
from padwork.dsp import SR, db, power  # noqa: E402

rng = np.random.default_rng(3)
BEAT = SR // 2


def ring(f, seconds, decay, partials=6, a=.2):
    t = np.arange(int(seconds * SR)) / SR
    x = sum(np.sin(2 * np.pi * f * h * t) * np.exp(-t * decay * h ** .5) / h for h in range(1, partials + 1)) * a
    x[:60] *= np.arange(60) / 60
    x[-400:] *= np.arange(400)[::-1] / 400
    return np.stack([x, x * .8]).astype('f4')


def put(y, x, at):
    b = min(y.shape[1], at + x.shape[1])
    y[:, at:b] += x[:, :b - at]


def little_song(beats=32):
    """8 bars: kick, snare and hi-hat, a bass, two chords on keys, and a voice that sings four lines"""
    n = beats * BEAT + SR
    new = lambda: np.zeros((2, n), 'f4')
    noise = lambda s, d, a: (rng.normal(size=(2, int(s * SR))) * np.exp(-np.arange(int(s * SR)) / SR * d) * a).astype('f4')
    hiss = np.diff(noise(.08, 60, .15), axis=1)
    crack = noise(.2, 25, .12) + ring(190, .2, 20, 2, .3)
    boom = ring(55, .35, 9, 2, .7)
    kit = {'kick': new(), 'snare': new(), 'hats': new()}
    true = {'kick': [], 'snare': [], 'hats': [], 'bass': [], 'keys': []}
    for b in range(beats):
        at = b * BEAT + 1000
        k = 'snare' if b % 2 else 'kick'
        put(kit[k], crack if b % 2 else boom, at)
        true[k].append(at)
        for h in (0, BEAT // 2):
            put(kit['hats'], hiss, at + h)
            true['hats'].append(at + h)
    bass, keys, voice = new(), new(), new()
    for b in range(beats):
        put(bass, ring([41.2, 41.2, 49.0, 55.0][b % 4], .45, 3, 8, .3), b * BEAT + 1000)
        true['bass'].append(b * BEAT + 1000)
    for b in range(0, beats, 2):
        for f in ((261.6, 329.6, 392.0), (220.0, 261.6, 349.2))[b // 2 % 2]:
            put(keys, ring(f, .95, 2, 6, .12), b * BEAT + 1000)
        true['keys'].append(b * BEAT + 1000)
    for i in range(4):
        t = np.arange(int(1.5 * SR)) / SR
        f = 220 * (1 + .01 * np.sin(2 * np.pi * 5 * t)) * (1 + .1 * i)
        x = np.sign(np.sin(2 * np.pi * np.cumsum(f) / SR)) * .1 * np.sin(np.pi * t / 1.5) ** .3
        put(voice, np.stack([x, x]).astype('f4'), (i * 8 + 1) * BEAT)
    drums = sum(kit.values())
    L = dict(drums=drums, bass=bass, vocals=voice, lead=voice, back=None, rest=keys, parts=kit, families={'Keys': keys})
    return drums + bass + keys + voice, L, true


def named(S):
    """gives raw sounds their names, which song.finish does otherwise"""
    for c in S:
        c.update(share=1.0, s=np.zeros((2, 100), 'f4'))
    song._name(S)
    return S


class LittleSong(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mix, cls.L, cls.true = little_song()
        cls.sounds = song.finish(song.take_apart(cls.mix, cls.L), cls.L, cls.mix)
        cls.pools, cls.y = song.pack(cls.sounds, cls.mix)
        cls.home = tempfile.mkdtemp(prefix='padwork-song-')
        info = dict(title='Little song', artist='', source='', length=round(cls.mix.shape[1] / SR, 3), tempo=song.tempo(cls.mix, cls.sounds), covered=100,
                    layers=[dict(name=l, sounds=1) for l in ('Drums', 'Bass', 'Keys', 'Vocals')], instruments={}, minutes=1)
        cls.folder = save(os.path.join(cls.home, 'Little song'), cls.sounds, cls.pools, info, {'Original': cls.mix, 'Left over': cls.mix - cls.y}, {})

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.home, ignore_errors=True)

    def of(self, layer, part=None):
        return [c for c in self.sounds if c['layer'] == layer and not c.get('fine') and part in (None, c['part'])]

    def test_every_drum_hit(self):
        for part in ('kick', 'snare', 'hats'):
            got = np.sort(np.concatenate([c['t'] for c in self.of('Drums', part)]))
            want = np.array(self.true[part])
            self.assertEqual(len(got), len(want), part)
            self.assertLess(np.abs(got - want).max(), .01 * SR, part)
            self.assertEqual(len(self.of('Drums', part)), 1, f'{part}: always the same drum')

    def test_every_note_of_the_bass(self):
        S = self.of('Bass')
        got = np.sort(np.concatenate([c['t'] for c in S]))
        self.assertEqual(len(got), len(self.true['bass']))
        self.assertLess(np.abs(got - np.array(self.true['bass'])).max(), .03 * SR)
        self.assertEqual(sorted(len(c['t']) for c in S), [8, 8, 16])

    def test_chords(self):
        S = self.of('Keys')
        self.assertEqual(sorted(len(c['t']) for c in S), [8, 8])
        self.assertEqual({c['name'] for c in S}, {'Keys C', 'Keys F'})

    def test_lines_of_the_voice(self):
        S = self.of('Vocals')
        self.assertEqual(sum(len(c['t']) for c in S), 4)
        for c in S:
            self.assertTrue(all(1.3 < d < 1.9 for d in c['dur']))

    def test_the_pieces_are_the_song(self):
        self.assertLess(db(power(self.mix - self.y) / power(self.mix)), -35)

    def test_the_player_plays_the_song(self):
        """a saved board, opened again and played by the engine, against the recording"""
        b, e = Board(self.folder), eng.Engine()
        b.load(e)
        left = sf.read(os.path.join(self.folder, 'layers', 'Left over.flac'), always_2d=True, dtype='int16')[0]
        e.pool(24, left)
        e.sample(2000, np.zeros((2, 64), 'f4'))
        e.slot(2000, 1, 1, False, .02, 0, 23, (1, 1, 1))
        e.events(b.events() + [(0, 0, 1.0, 2000, [(24, 0, 0, len(left))])], b.length)
        e.send(eng.MASTER, 0, .4)
        e.send(eng.PLAY)
        n = self.mix.shape[1] - 2000
        y = e.render(n) / .4
        self.assertLess(db(power(self.mix[:, :n] - y) / power(self.mix)), -60)
        e.send(eng.SPEED, 0, .5)                            # half as fast: everything takes twice as long and nothing is missing
        e.send(eng.SEEK, 0, 0)
        e.send(eng.PLAY)
        slow = e.render(4 * SR)
        e.close()
        self.assertAlmostEqual(db(power(slow) / power(self.mix[:, :2 * SR])) + 20 * np.log10(1 / .4), 0, delta=2.5)

    def test_pads(self):
        b = Board(self.folder)
        P = b.pages()
        self.assertEqual([p['name'] for p in P], ['Main', 'Drums', 'Bass', 'Keys', 'Vocals'])
        on = {b.sounds[i]['layer'] for i in P[0]['pads'] if i is not None}
        self.assertEqual(on, {'Drums', 'Bass', 'Keys', 'Vocals'})
        kick = next(i for i in P[0]['pads'] if i is not None and b.sounds[i]['part'] == 'kick')
        self.assertGreaterEqual(P[0]['pads'].index(kick), 56, 'the kick sits on the bottom row')

    def test_a_library_sound_instead(self):
        b = Board(self.folder)
        s = next(s for s in b.sounds if s['part'] == 'kick')
        s['library'] = dict(file=s['file'], level=s['level'], name='x', like=50)
        s['use'] = 'library'
        ev = [q for q in b.events() if q[3] == s['id']]
        self.assertEqual({len(q) for q in ev}, {4}, 'then the pad plays that sound at every place')

    def test_notes_one_by_one(self):
        fine = [c for c in self.sounds if c.get('fine') and c['layer'] == 'Keys']
        if fine:                                            # only offered where the notes explain the layer
            y = song.rebuild(self.sounds, self.mix.shape[1], ['Keys'], fine={'Keys'})
            self.assertLess(db(power(self.L['rest'] - y) / power(self.L['rest'])), -15)


class Whole(unittest.TestCase):
    def test_a_song_without_the_lyrics_reader(self):
        """no internet for the lyrics reader: the board is made all the same, the window hears about it, and the split song is kept"""
        from argparse import Namespace
        from contextlib import redirect_stderr, redirect_stdout
        from io import StringIO
        from unittest import mock
        from padwork import layers, words, worker
        home = tempfile.mkdtemp(prefix='padwork-run-')
        mix, L, _ = little_song(16)
        sf.write(os.path.join(home, 'Me - My song.wav'), mix.T, SR, 'FLOAT')
        kept = os.path.join(home, 'work', 'x')
        os.makedirs(kept)
        args = Namespace(song=os.path.join(home, 'Me - My song.wav'), boards=os.path.join(home, 'boards'), data=home, quick=False, samples=[], device='cpu')
        out = StringIO()
        with mock.patch.object(layers, 'split', lambda *a, **k: dict(L, pieces=kept)), mock.patch.object(layers, 'fetch'), \
                mock.patch.object(words, 'fetch', side_effect=RuntimeError('offline')), redirect_stdout(out), redirect_stderr(StringIO()):
            worker.run(args, 0)
        said = [json.loads(q) for q in out.getvalue().splitlines()]
        b = Board(os.path.join(home, 'boards', 'Me - My song'))
        self.assertTrue(any('Vocals' == s['layer'] for s in b.sounds))
        self.assertIn('no words yet', next(q['note'] for q in said if 'note' in q))
        self.assertTrue(os.path.isdir(kept))
        shutil.rmtree(home, ignore_errors=True)


class Parts(unittest.TestCase):
    def test_octaves_of_a_bass(self):
        """a low G and the G above it are two sounds, although they share most of their overtones"""
        x = np.zeros((2, 8 * BEAT), 'f4')
        for b in range(8):
            put(x, ring([49.0, 98.0][b % 2], .45, 3, 8, .3), b * BEAT + 1000)
        self.assertEqual(sorted(len(c['t']) for c in song._played(x, 'Bass')), [4, 4])

    def test_neighbours_on_a_deep_bass(self):
        """a distorted 808 at 33 to 37 Hz, with a kick on every note: C, C sharp and D are three sounds"""
        x = np.zeros((2, 12 * BEAT), 'f4')
        for b in range(12):
            put(x, np.tanh(5 * ring([32.7, 34.65, 36.71][b % 3], .48, 1, 1, 1)) * .5, b * BEAT + 1000)
            put(x, ring(60, .08, 25, 2, .4), b * BEAT + 1000)
        S = song._played(x, 'Bass')
        self.assertEqual(sorted(len(c['t']) for c in S), [4, 4, 4])
        self.assertEqual({c['name'] for c in named(S)}, {'Bass C1', 'Bass C#1', 'Bass D1'})

    def test_a_single_word_counts(self):
        """a voice that says one word in a whole minute is there, and noise that the splitter leaves behind is not"""
        n = 60 * SR
        mix = (rng.normal(size=(2, n)) * .1).astype('f4')
        voice = mix * .004
        t = np.arange(int(.35 * SR)) / SR
        put(voice, np.stack([np.sign(np.sin(2 * np.pi * 180 * t)) * .04 * np.sin(np.pi * t / .35)] * 2).astype('f4'), 31 * SR)
        L = dict(drums=mix * 0, bass=mix * 0, lead=voice, back=None, parts={}, families={})
        S = song.take_apart(mix + voice, L)
        self.assertEqual([(c['layer'], len(c['t'])) for c in S], [('Vocals', 1)])
        self.assertAlmostEqual(S[0]['t'][0] / SR, 31, delta=.05)
        self.assertEqual(song.take_apart(mix, dict(L, lead=mix * .004)), [])

    def test_long_lines_are_cut_between_words(self):
        P = [(0, 3 * SR), (3 * SR - 500, 6 * SR), (8 * SR, 9 * SR)]
        got = phrases.between_words(P, [['hold', int(2.8 * SR), 0, 1], ['on', int(4.5 * SR), 0, 1], ['now', int(8.2 * SR), 0, 1]])
        self.assertEqual(got, [(0, int(2.8 * SR)), (int(2.8 * SR), 6 * SR), (8 * SR, 9 * SR)])

    def test_nobody_hears_it(self):
        """a sound that the rest of the song drowns out gets no pad"""
        mix, L, _ = little_song(16)
        ghost = np.zeros_like(mix)
        for b in range(0, 16, 2):
            put(ghost, ring(55, .3, 9, 2, .02), b * BEAT + 1000)      # under the kick, at the same pitch
        L['families'] = dict(L['families'], Synth=ghost)
        S = song.finish(song.take_apart(mix + ghost, L), L, mix + ghost)
        self.assertNotIn('Synth', {c['layer'] for c in S})
        self.assertIn('Keys', {c['layer'] for c in S})

    def test_cutting_loses_nothing(self):
        x = (rng.normal(size=(2, SR * 2)) * .1).astype('f4')
        starts = np.sort(rng.choice(np.arange(3000, SR * 2 - 3000, 2000), 12, False))
        got = cutup.in_time([(x, [(int(t), i) for i, t in enumerate(starts)])], cutup.Hearing(x))
        y = np.zeros_like(x)
        for a, p in got.values():
            y[:, a:a + p.shape[1]] += p
        self.assertLess(np.abs((x - y)[:, starts[0] + 200:]).max(), 1e-5)

    def test_vibrato_is_not_a_stroke(self):
        t = np.arange(SR * 4) / SR
        f = 440 * (1 + .012 * np.sin(2 * np.pi * 5.5 * t))
        x = sum(np.sin(2 * np.pi * h * np.cumsum(f) / SR) / h for h in range(1, 6)) * (.1 + .03 * np.sin(2 * np.pi * 5.5 * t))
        self.assertLessEqual(len(strokes.find(np.stack([x, x]).astype('f4'))[0]), 1)

    def test_shimmer_is_not_a_hit(self):
        n = SR * 4
        x = np.diff(rng.normal(size=(2, n + 1)), axis=1) * np.exp(-np.arange(n) / SR * .8) * .1 * (1 + .3 * np.sin(np.arange(n) / SR * 40))
        x[:, :2000] = 0
        C = hits.find(x.astype('f4'), {'crash': x.astype('f4')})
        self.assertEqual(sum(len(c['t']) for c in C), 1)

    def test_words_find_their_line(self):
        P = [(0, SR), (2 * SR, 3 * SR), (4 * SR, 5 * SR)]
        x = (rng.normal(size=(2, 5 * SR)) * .1).astype('f4')
        G = phrases.same_lines(x, P, {0: 'Hello there again', 1: 'something else', 2: 'hello, there again!'})
        self.assertEqual(sorted(map(tuple, G)), [(0, 2), (1,)])

    def test_never_more_than_eight_pages(self):
        S = [dict(id=i, name=f'x {i}', layer=l, part=l, clean=50, plays=3, share=1.0 + i, first=float(i), fine=0)
             for i, l in enumerate(l for l in song.ORDER if l != 'Drums' for _ in range(90))]
        P = pages(S)
        self.assertEqual(len(P), 8)
        self.assertEqual(P[0]['name'], 'Main')


class OldBoards(unittest.TestCase):
    def test_a_board_from_before(self):
        """boards made by the first version still open and play"""
        d = tempfile.mkdtemp(prefix='padwork-old-')
        os.makedirs(os.path.join(d, 'sounds'))
        S = []
        for i, (name, layer) in enumerate((('Kick', 'Drums'), ('Keys C4', 'Keys'), ('Keys E4', 'Keys'), ('Keys C', 'Keys'))):
            sf.write(os.path.join(d, 'sounds', f'{i}.wav'), ring(200 + 40 * i, .5, 5).T, SR, 'PCM_24')
            S.append(dict(id=i, name=name, layer=layer, part=layer if i else 'kick', file=f'sounds/{i}.wav', level=1.0, clean=50, plays=2, length=.5, colour=[1, 1, 1],
                          tap=1.0, use='song', **({'pitch': 60 + i} if i in (1, 2) else {'notes': [1, 2]} if i == 3 else {})))
        b = dict(format='padwork-board', version=1, title='Old', artist='', length=2.0, covered=50, layers=[], sounds=S[:3], chords=S[3:],
                 events=[[0.0, 0, 1.0, 0], [0.5, 1, 1.0, .4], [0.5, 2, 1.0, .4], [1.0, 0, 1.0, 0]], chord_events={'Keys': [[0.5, 3, 1.0, .4]]},
                 chord_covers={'Keys': [[0.5, 1], [0.5, 2]]}, pages=[dict(name='Main', layer=None, pads=[0, 3] + [None] * 62)])
        with open(os.path.join(d, 'board.json'), 'w') as f:
            json.dump(b, f)
        B, e = Board(d), eng.Engine()
        B.load(e)
        self.assertEqual([q[3] for q in B.events()], [0, 3, 0])
        B.fine = {'Keys'}
        self.assertEqual([q[3] for q in B.events()], [0, 1, 2, 0])
        self.assertEqual(B.pages()[0]['pads'][:2], [0, 3])
        e.events(B.events(), B.length)
        e.send(eng.PLAY)
        self.assertGreater(np.abs(e.render(SR)).max(), .05)
        e.close()
        shutil.rmtree(d, ignore_errors=True)


if __name__ == '__main__':
    unittest.main()
