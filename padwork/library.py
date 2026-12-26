"""Compares every sound with a library of clean samples, tunes the closest one to fit, and can use it to fill in
the parts of a sound that were buried under other instruments in the song.

The library is GeneralUser GS (about 270 instruments and 13 drum kits) plus the public-domain Sonic Pi drum hits. Both
come with Padwork, in the library folder. Folders with your own samples can be added."""
import os
import numpy as np
from scipy.ndimage import gaussian_filter1d, uniform_filter1d
from scipy.signal import resample_poly
from .dsp import SR, db, envelope, fades, istft, melbank, stft
from .engine import SoundFont
from .repeats import H, N, align, cut, useful_length

FOLDER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'library')
SF2 = 'GeneralUser-GS.sf2'
DRUM_KEYS = {35: 'kick', 36: 'kick', 37: 'side stick', 38: 'snare', 39: 'clap', 40: 'snare', 41: 'floor tom', 42: 'closed hat',
             43: 'floor tom', 44: 'pedal hat', 45: 'low tom', 46: 'open hat', 47: 'mid tom', 48: 'mid tom', 49: 'crash', 50: 'high tom',
             51: 'ride', 52: 'china cymbal', 53: 'ride bell', 54: 'tambourine', 55: 'splash', 56: 'cowbell', 57: 'crash', 58: 'vibraslap',
             59: 'ride', 60: 'high bongo', 61: 'low bongo', 62: 'mute conga', 63: 'open conga', 64: 'low conga', 65: 'high timbale',
             66: 'low timbale', 67: 'high agogo', 68: 'low agogo', 69: 'cabasa', 70: 'maracas', 73: 'short guiro', 74: 'long guiro',
             75: 'claves', 76: 'high wood block', 77: 'low wood block', 80: 'mute triangle', 81: 'open triangle', 82: 'shaker'}


# ---------------------------------------------------------------- comparing

BANDS, PIC = 40, 30


def picture(x, seconds=0.7):
    """loudness per band over time in dB below the peak: what a sound looks like, whatever its level"""
    L = int(seconds * SR)
    P = melbank(1024, BANDS) @ (np.abs(stft(cut(x, 0, L), 1024, 512)) ** 2).sum(0)
    d = db(P)
    return np.maximum(d - d.max(), -42).astype('f4')


def unlike(A, B):
    """typical difference in dB between picture A and pictures B (k, bands, time), after matching the level; the
    loud parts count most"""
    w = 10 ** (np.maximum(A[None], B) / 26.0)
    d = B - A[None]
    m = (w * d).sum((1, 2), keepdims=True) / w.sum((1, 2), keepdims=True)
    return np.sqrt((w * (d - m) ** 2).sum((1, 2)) / w.sum((1, 2)))


# General MIDI programs that go by the name of a layer; anything else must be clearly closer to be chosen
KIND = {'Bass': range(32, 40), 'Guitar': range(24, 32), 'Keys': range(0, 21), 'Strings': range(40, 52), 'Wind': range(56, 80), 'Bells': range(8, 16)}

likeness = lambda d: int(np.clip(round(100 * np.exp(-(max(d, 0) / 11.0) ** 1.5)), 0, 99))


def _start(x):
    e = envelope(x, 2)
    k = np.where(e > 0.06 * e.max())[0]
    return max(0, int(k[0]) - 80) if len(k) else 0


class Library:
    def __init__(self, folder, own=()):
        self.sf = SoundFont(os.path.join(folder, SF2)) if os.path.exists(os.path.join(folder, SF2)) else None
        self.hits = []                                      # (name, audio, picture)
        if self.sf:
            for b, p, name in self.sf.presets():
                if b == 128:
                    for k in DRUM_KEYS:
                        x = self.sf.render(128, p, k, 0.4, 2.5, 0.9)
                        if x is not None and np.abs(x).max() > 2e-3:
                            self._add(f'{name} kit: {DRUM_KEYS[k]}', x)
        d = os.path.join(folder, 'hits') if folder else ''
        self._files([os.path.join(d, f) for f in sorted(os.listdir(d))] if os.path.isdir(d) else [], 'Sonic Pi: ')
        for f in own:
            found = []
            for r, _, fs in os.walk(f):
                found += [os.path.join(r, q) for q in fs if q.lower().endswith(('.wav', '.flac', '.aif', '.aiff', '.ogg', '.mp3'))]
            self._files(found[:6000], '')
        self.P = np.stack([h[2] for h in self.hits]) if self.hits else np.zeros((0, BANDS, 1), 'f4')
        self.tones = [(b, p, n) for b, p, n in self.sf.presets() if b != 128] if self.sf else []

    def _files(self, paths, prefix):
        import soundfile as sf
        for p in paths:
            try:
                info = sf.info(p)
                if info.duration > 6 or info.duration < 0.01:
                    continue
                x, r = sf.read(p, always_2d=True, dtype='float32')
                x = x.T[:2] if x.shape[1] > 1 else np.repeat(x.T, 2, 0)
                if r != SR:
                    g = np.gcd(r, SR)
                    x = resample_poly(x, SR // g, r // g, axis=1).astype('f4')
                self._add(prefix + os.path.splitext(os.path.basename(p))[0], x)
            except Exception:
                continue

    def _add(self, name, x):
        x = x[:, _start(x):]
        if x.shape[1] > 300 and np.abs(x).max() > 1e-4:
            self.hits.append((name, fades(x[:, :useful_length(x, -55, 4.0)], 0.0005, 0.01), picture(x)))

    # ---- drums and noises

    def match_hit(self, c):
        s = c['s'][:, _start(c['s']):]
        A = picture(s)
        d = unlike(A, self.P)
        best = None
        for i in np.argsort(d)[:10]:
            name, x, _ = self.hits[i]
            for semi in (0, -3, -2, -1, 1, 2, 3) if d[i] < d.min() + 3 else (0,):
                y = x if semi == 0 else _pitch(x, semi)
                v = float(unlike(A, picture(y)[None])[0]) + 0.12 * abs(semi)
                if best is None or v < best[0]:
                    best = (v, name + (f' ({semi:+d})' if semi else ''), y)
        return best

    # ---- notes: find the instrument for the whole layer first, then use its notes

    def match_layer(self, sounds):
        """which clean instrument comes closest to these notes, judged on several of them"""
        S = sorted([c for c in sounds if c.get('pitch') is not None], key=lambda c: -c['share'] * (c['clean'] + 5))[:7]
        if not S or not self.tones:
            return None
        A = [picture(c['s'][:, _start(c['s']):]) for c in S]
        W = np.array([np.sqrt(c['clean'] + 5) for c in S])
        W = W / W.sum()
        tot = np.zeros(len(self.tones))
        for a, c, w in zip(A, S, W):
            hold = min(float(np.median(c['dur'])), c['L'] / SR)
            B = []
            for b, p, _ in self.tones:
                y = self.sf.render(b, p, c['pitch'], hold, 0.75)
                B.append(picture(y) if y is not None and np.abs(y).max() > 1e-4 else np.full(a.shape, -42, 'f4'))
            tot += w * unlike(a, np.stack(B))
        kind = KIND.get(S[0]['layer'])
        odd = np.array([0.0 if kind is None or p in kind else 1.5 for _, p, _ in self.tones])
        i = int(np.argmin(tot + odd))
        return self.tones[i], float(tot[i])

    def note(self, tone, c):
        hold = min(float(np.max(c['dur'])), 4.0)
        y = self.sf.render(tone[0], tone[1], c['pitch'], hold, min(hold + 0.6, 4.6), 0.85)
        return y[:, _start(y):]


def _pitch(x, semi):
    r = 2 ** (semi / 12)
    n = int(x.shape[1] / r)
    k = np.arange(n) * r
    i = np.clip(k.astype(int), 0, x.shape[1] - 2)
    f = (k - i).astype('f4')
    return x[:, i] * (1 - f) + x[:, i + 1] * f


# ---------------------------------------------------------------- tuning a library sound until it fits

def tune(y, c, strength=1.0):
    """gives a library sound the level, tone and shape over time of the sound from the song"""
    s = c['s']
    s0 = _start(s)
    L = max(int(0.05 * SR), s.shape[1] - s0)
    y = cut(y, 0, max(L, min(y.shape[1], int(1.35 * L))))
    m = min(L, y.shape[1], int(0.5 * SR))
    A = np.sqrt((np.abs(np.fft.rfft(s[:, s0:s0 + m], 1 << 15)) ** 2).sum(0))
    B = np.sqrt((np.abs(np.fft.rfft(y[:, :m], 1 << 15)) ** 2).sum(0))
    f = np.fft.rfftfreq(1 << 15, 1 / SR)
    g = np.geomspace(35, 18000, 40)
    wid = [np.exp(-0.5 * (np.log2(np.maximum(f, 1) / q) / 0.22) ** 2) for q in g]
    ea, eb = np.array([(A * A * w).sum() for w in wid]), np.array([(B * B * w).sum() for w in wid])
    lvl = db((ea.sum() + 1e-12) / (eb.sum() + 1e-12))
    eq = db((ea + ea.max() * 1e-5) / (eb + eb.max() * 1e-5)) - lvl
    eq = np.clip(gaussian_filter1d(eq, 1.0), -14, 10) * strength
    n = y.shape[1]
    nf = int(2 ** np.ceil(np.log2(n + 4096)))
    F = np.fft.rfftfreq(nf, 1 / SR)
    G = 10 ** (np.interp(np.log(np.maximum(F, 20)), np.log(g), eq) / 20)
    z = np.fft.irfft(np.fft.rfft(y, nf) * G, nf)[:, :n].astype('f4')
    a, b = envelope(cut(s, s0, n), 25), envelope(z, 25)
    r = np.clip((a + a.max() * 0.004) / (b + b.max() * 0.004), 0.05, 20)
    k = np.sqrt((s[:, s0:s0 + m] ** 2).sum() / ((z[:, :m] ** 2).sum() + 1e-12))
    shape = np.clip(uniform_filter1d(r / k, int(0.03 * SR)), 0.35, 2.2) ** (0.7 * strength)
    z = z * shape * k
    z *= np.sqrt((s[:, s0:s0 + m] ** 2).sum() / ((z[:, :m] ** 2).sum() + 1e-12))
    out = np.concatenate([np.zeros((2, s0), 'f4'), z], 1)
    return fades(out, 0.0005, 0.02).astype('f4')


def repair(c, y):
    """keeps the song's own sound wherever it came out clearly, and fills the rest in from the tuned library sound"""
    s = c['s']
    n = min(s.shape[1], y.shape[1])
    ref = y[:, :n]
    sh, r = align(ref[None, :, :int(min(n, 0.1 * SR))], s[:, :int(min(n, 0.1 * SR))], 160)
    y = cut(y, int(sh[0]), y.shape[1]) if r[0] > 0.3 else y
    L = max(s.shape[1], y.shape[1])
    A, B = stft(cut(s, 0, L), N, H), stft(cut(y, 0, L), N, H)
    E = c['err'].astype('f4')
    e = np.full(A.shape[1:], np.inf, 'f4')
    t = min(E.shape[1], A.shape[2])
    e[:, :t] = E[:, :t]
    p = (np.abs(A) ** 2).sum(0)
    q = (np.abs(B) ** 2).sum(0)
    ps, qs = uniform_filter1d(uniform_filter1d(p, 5, axis=0), 3, axis=1), uniform_filter1d(uniform_filter1d(q, 5, axis=0), 3, axis=1)
    keep = ps / (ps + 3.0 * e + 1e-12)                      # how sure we are of the song's own version, point by point
    want = np.where(qs > 1e-12, 1 - keep, 0)
    Z = A * np.maximum(keep, 0) + B * np.sqrt(np.clip(want, 0, 1)) * (keep < 0.75)
    return fades(istft(Z, L, N, H), 0.0008, 0.02), float((keep * ps).sum() / (ps.sum() + 1e-12))
