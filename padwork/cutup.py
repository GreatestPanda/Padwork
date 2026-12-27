"""Cuts every layer of the song into the pieces its sounds are made of.

Every moment of every layer goes to exactly one piece, and where notes ring at the same time, every pitch is divided
between them. So the pieces always add up to the song again: nothing is imitated, and nothing gets lost when a sound was
recognized wrongly. A pad plays the piece that belongs to the place in the song."""
import numpy as np
from scipy.ndimage import maximum_filter1d
from .dsp import SR, envelope, istft, stft
from .notes import BIG, HOP, active_share

FLOOR = -62.0                                               # dB below the song's peak: quieter than this counts as silence


def ramp(n):
    """fades in; together with its mirror image it adds up to one"""
    return (0.5 - 0.5 * np.cos(np.pi * (np.arange(n) + 0.5) / n)).astype('f4')


class Pool:
    """all pieces of one layer, one after the other in one long recording of 16 bit samples"""

    def __init__(self):
        self.parts, self.n, self.gain = [], 0, 1.0

    def add(self, y):
        """y: (2, samples), at most about 1.0. Returns where it starts."""
        a = self.n
        self.parts.append(y.astype('f4'))
        self.n += y.shape[1]
        return a

    def finish(self):
        """turns everything into 16 bit samples, made louder or quieter so that they use the whole range"""
        top = max([float(np.abs(p).max()) for p in self.parts if p.size] or [1.0])
        self.gain = max(top, 1e-4) * 1.0001
        k = 32767.0 / self.gain
        self.pcm = np.concatenate([np.round(p * k).astype('i2').T for p in self.parts]) if self.parts else np.zeros((0, 2), 'i2')
        self.parts = None


class Hearing:
    """what can still be heard of a piece: not below FLOOR, not far below everything else that sounds at that moment, and not
    far below the piece's own loudest moment"""

    def __init__(self, mix, mask=-46.0, own=-42.0, step=512):
        e = envelope(mix, 60)[::step]
        e = maximum_filter1d(e, int(.12 * SR / step) | 1)
        self.step, self.own, self.low = step, 10 ** (own / 20), np.maximum(e * 10 ** (mask / 20), np.abs(mix).max() * 10 ** (FLOOR / 20))

    def last(self, y, begin, end=None):
        """the last sample of a piece that can be heard, or 0. end: where it is known to be over"""
        n = y.shape[1]
        if n < 64:
            return 0
        e = envelope(y, 12)[::self.step]
        k = np.minimum((begin + np.arange(len(e)) * self.step) // self.step, len(self.low) - 1)
        on = np.flatnonzero(e > np.maximum(self.low[k], e.max() * self.own))
        last = min(n, (int(on[-1]) + 1) * self.step) if len(on) else 0
        return last if end is None else min(last, max(0, end - begin))


def sounding(y, down=-50.0):
    """how long a sound can be heard: until it has fallen this far (dB) below its loudest moment"""
    e = envelope(y, 12)
    on = np.flatnonzero(e > e.max() * 10 ** (down / 20))
    return int(on[-1]) + 1 if len(on) else 0


def in_time(layers, hearing, fade=88, before=88):
    """layers: list of (audio, [(sample, key[, end]), ...]). In each audio, a moment belongs to the event that began last; the cut
    is a little before it begins. Returns key -> (begin, audio of its piece), added up over the layers."""
    got = {}
    for x, ev in layers:
        n = x.shape[1]
        ev = sorted(ev, key=lambda q: q[:2])
        h = fade // 2
        up = ramp(2 * h)
        t = [max(h, min(n - h, int(q[0]) - before)) for q in ev]
        for i, (_, key, *end) in enumerate(ev):
            a, b = t[i], t[i + 1] if i + 1 < len(ev) else n + h
            if b - a < 2 * h:                               # two at the same moment: the later one takes it all
                if i + 1 < len(ev):
                    t[i + 1] = a
                    continue
            lo, hi = a - h, min(n, b + h)
            y = x[:, lo:hi].copy()
            y[:, :2 * h] *= up
            if b + h <= n:
                y[:, -2 * h:] *= up[::-1]
            k = hearing.last(y, lo, *end)
            if k < 3 * h:
                continue
            if k + 800 < y.shape[1]:                        # what nobody can hear until the next one needs no space
                y = y[:, :k + 800]
                y[:, -800:] *= ramp(800)[::-1]
            got.setdefault(key, []).append((lo, y))
    out = {}
    for key, ps in got.items():
        if len(ps) == 1:
            out[key] = ps[0]
            continue
        a, b = min(q[0] for q in ps), max(q[0] + q[1].shape[1] for q in ps)
        y = np.zeros((2, b - a), 'f4')
        for s, p in ps:
            y[:, s - a:s - a + p.shape[1]] += p
        out[key] = (a, y)
    return out


def in_pitch(x, total, model, items, hearing, pre=0.012):
    """x: a layer with several notes at once. total, model: what notes.unmix found out about it. items: (number of a note, key,
    the sample it starts at) for the notes that ended up on a pad. Where notes overlap, every pitch is shared out by how
    much each of them has of it. Returns key -> (begin, audio) like in_time."""
    n = x.shape[1]
    X = stft(x, BIG, HOP)
    out, lead = {}, int(pre * SR)
    at = {k: (key, t) for k, key, t in items}
    for k, a, b, M in active_share(X, total, model, set(at)):
        key, t = at[k]
        y = istft(np.pad(X[:, :, a:b] * M, ((0, 0), (0, 0), (2, 2))), (b - a + 3) * HOP, BIG, HOP)
        zero = (a - 2) * HOP
        begin = max(0, zero, t - lead)                      # the analysis window reaches a little ahead of the note
        y = y[:, begin - zero:][:, :max(0, n - begin)].copy()
        if y.shape[1] < 500:
            continue
        y[:, :lead // 2] *= ramp(lead // 2)
        e = hearing.last(y, begin)
        if e < lead:
            continue
        if e + 800 < y.shape[1]:
            y = y[:, :e + 800]
            y[:, -800:] *= ramp(800)[::-1]
        out[key] = (begin, y)
    return out
