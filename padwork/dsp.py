"""Small signal-processing toolbox shared by the extraction steps. Audio is float32, shaped (2, samples), 44.1 kHz."""
import numpy as np
import scipy.fft as sfft
from scipy.ndimage import maximum_filter1d, uniform_filter1d

SR = 44100
_win = {}


def window(n):
    if n not in _win:
        _win[n] = np.sqrt(0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n)).astype('f4')     # sqrt-Hann, in and out
    return _win[n]


def stft(x, n=2048, hop=512):
    """x (..., samples) -> complex64 (..., freq, frames); frame t is centred on sample t*hop"""
    x = np.asarray(x, 'f4')
    p = n // 2
    length = x.shape[-1]
    frames = 1 + int(np.ceil(length / hop))
    y = np.pad(x, [(0, 0)] * (x.ndim - 1) + [(p, (frames - 1) * hop + n - p - length)])
    s = np.lib.stride_tricks.sliding_window_view(y, n, axis=-1)[..., ::hop, :][..., :frames, :]
    return np.swapaxes(sfft.rfft(s * window(n), axis=-1, workers=-1), -1, -2).astype('c8')


def istft(X, length, n=2048, hop=512):
    fr = sfft.irfft(np.swapaxes(X, -1, -2), n=n, axis=-1, workers=-1).astype('f4') * window(n)
    T, lead = fr.shape[-2], fr.shape[:-2]
    out = np.zeros(lead + ((T - 1) * hop + n,), 'f4')
    norm = np.zeros(out.shape[-1], 'f4')
    w2 = window(n) ** 2
    r = n // hop
    for k in range(r):                                      # overlap-add in non-overlapping groups
        g = fr[..., k::r, :]
        m = g.shape[-2]
        if m:
            seg = slice(k * hop, k * hop + m * n)
            out[..., seg] += g.reshape(lead + (m * n,))
            norm[seg] += np.tile(w2, m)
    out = out / np.maximum(norm, 1e-3)
    p = n // 2
    out = out[..., p:p + length]
    return np.pad(out, [(0, 0)] * len(lead) + [(0, max(0, length - out.shape[-1]))])


_mel = {}


def melbank(n_fft, bands, lo=30.0, hi=18000.0):
    key = (n_fft, bands, lo, hi)
    if key not in _mel:
        m = lambda f: 2595 * np.log10(1 + f / 700)
        edges = 700 * (10 ** (np.linspace(m(lo), m(hi), bands + 2) / 2595) - 1)
        f = np.arange(n_fft // 2 + 1) * SR / n_fft
        B = np.zeros((bands, len(f)), 'f4')
        for i in range(bands):
            a, b, c = edges[i:i + 3]
            B[i] = np.clip(np.minimum((f - a) / (b - a), (c - f) / (c - b)), 0, None)
            if B[i].sum() < 1e-6:
                B[i, int(round(b * n_fft / SR))] = 1
        _mel[key] = B / B.sum(1, keepdims=True)
    return _mel[key]


def loudness(x, n, hop, B, block=3000):
    """what the filters B hear over time: (bands, frames), frame t centred on sample t*hop. The same as B @ (|stft|^2 of both
    channels), but it goes through the song in stretches, so a long one does not fill the memory."""
    frames, half = 1 + int(np.ceil(x.shape[-1] / hop)), n // 2
    out = np.zeros((len(B), frames), 'f4')
    for a in range(0, frames, block):
        b = min(frames, a + block)
        i, j = a * hop - half, (b - 1) * hop - half + n
        y = np.pad(x[..., max(0, i):max(0, min(j, x.shape[-1]))], [(0, 0)] * (x.ndim - 1) + [(max(0, -i), max(0, j - max(x.shape[-1], 0)))])
        f = np.lib.stride_tricks.sliding_window_view(y, n, axis=-1)[..., ::hop, :][..., :b - a, :]
        P = np.abs(sfft.rfft(f * window(n), axis=-1, workers=-1)) ** 2
        out[:, a:b] = B @ P.reshape(-1, b - a, n // 2 + 1).sum(0).T
    return out


def power(x):
    return float(np.mean(np.square(x), dtype='f8')) if np.size(x) else 0.0


def db(p, floor=1e-12):
    return 10 * np.log10(np.maximum(p, floor))


def fades(x, a=0.001, b=0.01):
    """short fade in and out so a sound never starts or ends with a click"""
    x = np.array(x, 'f4')
    n = x.shape[-1]
    i, o = min(int(a * SR), n // 2), min(int(b * SR), n // 2)
    if i:
        x[..., :i] *= 0.5 - 0.5 * np.cos(np.pi * (np.arange(i) + 0.5) / i)
    if o:
        x[..., n - o:] *= 0.5 + 0.5 * np.cos(np.pi * (np.arange(o) + 0.5) / o)
    return x


def envelope(x, ms=3.0):
    """loudness curve, one value per sample"""
    return np.sqrt(np.maximum(uniform_filter1d(np.square(x, dtype='f8').sum(0), max(3, int(ms * SR / 1000)), mode='constant'), 0)).astype('f4')


def onsets(x, min_gap=0.03, sens=1.0, n=1024, hop=128):
    """Finds where things start. Returns (sample positions, strengths)."""
    E = loudness(x, n, hop, melbank(n, 40))
    ref = np.percentile(E.max(0), 99.5) + 1e-12
    L = (E / ref) ** 0.25
    L[E < ref * 1e-6] = (1e-6) ** 0.25
    lag = 4
    prev = maximum_filter1d(L, 3, axis=0)
    d = np.maximum(0, L[:, lag:] - prev[:, :-lag]).sum(0)
    d = np.concatenate([np.maximum(0, L[:, :lag] - L[:, :1] * 0 - 0.03).sum(0), d])
    d = uniform_filter1d(d, 3)
    if d.max() <= 1e-9:
        return np.zeros(0, int), np.zeros(0)
    pk = d == maximum_filter1d(d, max(3, int(min_gap * SR / hop) | 1))
    base = np.percentile(d[pk & (d > d.max() * 0.02)], 90)
    around = uniform_filter1d(d, int(0.25 * SR / hop) | 1)
    good = np.where(pk & (d > base * 0.11 / sens) & (d > around * 1.25))[0]
    # exact start: where the loudness first climbs towards the new peak
    env = envelope(x, 1.5)
    out, st = [], []
    for t in good:
        c = t * hop
        a, b = max(0, c - int(0.022 * SR)), min(len(env), c + int(0.014 * SR))
        if b - a < 32:
            continue
        seg = env[a:b]
        top = int(np.argmax(seg))
        low = seg[:top + 1].min()
        rise = np.where(seg[:top + 1] <= low + 0.12 * (seg[top] - low))[0]
        s = a + (int(rise[-1]) if len(rise) else 0)
        if out and s - out[-1] < min_gap * SR:
            if d[t] > st[-1]:
                out[-1], st[-1] = s, d[t]
            continue
        out.append(s)
        st.append(d[t])
    return np.array(out, int), np.array(st)


def smooth2(a, f=3, t=3):
    r = uniform_filter1d(uniform_filter1d(a, f, axis=-2, mode='nearest'), t, axis=-1, mode='nearest')
    return np.maximum(r, 0, out=r)                          # running sums can round to just below zero
