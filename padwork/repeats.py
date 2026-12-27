"""Compares short sounds: which hits of a layer are the same, down to the very same recording."""
import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from .dsp import SR, db, melbank, stft


def cut(x, start, length):
    """piece of audio starting at a sample, padded with silence past either end"""
    n = x.shape[-1]
    a, b = max(0, start), min(n, start + length)
    out = np.zeros(x.shape[:-1] + (length,), 'f4')
    if b > a:
        out[..., a - start:b - start] = x[..., a:b]
    return out


# ---------------------------------------------------------------- comparing sounds

class Prints:
    """a small picture of every sound: loudness by pitch band over time (dB below its own peak), plus a finer
    picture of the low end, where the note of a drum sits"""

    def __init__(self, x, starts, seconds=0.12, bands=36, pre=0.004, floor=-30.0):
        n, hop, N = 1024, 256, 8192
        L, k = int(seconds * SR), len(starts)
        T = L // hop + 1
        self.pic, self.low = np.zeros((k, bands, T), 'f4'), np.zeros((k, 60), 'f4')
        B, f = melbank(n, bands), np.fft.rfftfreq(N, 1 / SR)
        edges = 45 * 2 ** (np.arange(61) / 12.0)            # five octaves, one step per semitone
        c, wid = np.sqrt(edges[1:] * edges[:-1]), np.maximum(0.35 * np.diff(edges), 3.0)
        LB = np.exp(-0.5 * ((f[None] - c[:, None]) / wid[:, None]) ** 2).astype('f4')
        LB /= LB.sum(1, keepdims=True)
        H = np.hanning(int(0.36 * SR))[int(0.18 * SR):].astype('f4')
        for i in range(0, k, 128):
            S = starts[i:i + 128]
            seg = np.stack([cut(x, int(s - pre * SR), L) for s in S])
            P = (np.abs(stft(seg, n, hop)) ** 2).sum(1)
            E = np.einsum('bf,kft->kbt', B, P, optimize=True)[..., :T]
            self.pic[i:i + len(S), :, :E.shape[-1]] = db(E)
            seg = np.stack([cut(x, int(s), len(H)) for s in S]) * H
            self.low[i:i + len(S)] = db((np.abs(np.fft.rfft(seg, N)) ** 2).sum(1) @ LB.T / N)
        self.peak = self.pic.reshape(k, -1).max(1) if k else np.zeros(0)
        self.pic = np.maximum(self.pic - self.peak[:, None, None], floor).reshape(k, -1)
        self.low = np.maximum(self.low - self.low.max(1, keepdims=True), -24) if k else self.low
        self.bass = np.clip((self.pic.reshape(k, bands, T)[:, :10].max((1, 2)) + 18) / 18, 0, 1) if k else np.zeros(0)

    def take(self, idx):
        q = object.__new__(Prints)
        q.pic, q.low, q.peak, q.bass = self.pic[idx], self.low[idx], self.peak[idx], self.bass[idx]
        return q

    def merge(self, groups):
        q = object.__new__(Prints)
        for a in ('pic', 'low', 'peak', 'bass'):
            v = getattr(self, a)
            setattr(q, a, np.stack([np.median(v[g], 0) for g in groups]) if len(groups) else v[:0])
        return q


def _dist(X, Y, k):
    """dB difference between pictures, listening mostly to the loud parts"""
    X, Y = X.astype('f8'), Y.astype('f8')
    WX, WY = 10 ** (X / k), 10 ** (Y / k)
    a = (WX * X * X).sum(1)[:, None] - 2 * (WX * X) @ Y.T + WX @ (Y * Y).T
    b = ((WY * Y * Y).sum(1)[:, None] - 2 * (WY * Y) @ X.T + WY @ (X * X).T).T
    return np.maximum(0.5 * (a / WX.sum(1)[:, None] + b / WY.sum(1)[None]), 0)


def distance(P, Q=None):
    """typical dB difference between every pair of sounds"""
    Q = P if Q is None else Q
    r = np.minimum(P.bass[:, None], Q.bass[None])
    return np.sqrt(_dist(P.pic, Q.pic, 28.0) + 0.5 * (r * r) * _dist(P.low, Q.low, 20.0))


def linked(D, limit):
    if len(D) < 2:
        return np.zeros(len(D), int)
    D = 0.5 * (D + D.T)
    np.fill_diagonal(D, 0)
    return fcluster(linkage(squareform(D, checks=False), 'average'), limit, 'distance') - 1


def sort_out(P, lab, tight=4.5, loose=7.0, most=48):
    """Final grouping. lab: groups of hits that are the same recording (-1 = none). Loose hits join the group they
    resemble or form groups of their own; two groups of exact repeats only merge if they are nearly identical."""
    exact = [np.where(lab == k)[0] for k in range(lab.max() + 1)] if len(lab) else []
    free = np.where(lab < 0)[0]
    if exact:
        m = linked(distance(P.merge(exact)), tight)
        exact = [np.concatenate([exact[i] for i in np.where(m == k)[0]]) for k in range(m.max() + 1)]
        if len(free):
            d = distance(P.take(free), P.merge(exact))
            j = d.argmin(1)
            ok = d[np.arange(len(free)), j] < loose
            for k in range(len(exact)):
                exact[k] = np.concatenate([exact[k], free[ok & (j == k)]])
            free = free[~ok]
    out = exact
    if len(free):
        D = distance(P.take(free))
        lim = loose
        m = linked(D, lim)
        while m.max() + 1 > most:
            lim *= 1.12
            m = linked(D, lim)
        out = out + [free[m == k] for k in range(m.max() + 1)]
    return sorted([np.sort(g) for g in out], key=len, reverse=True)


def same_wave(x, starts, seconds=0.08, need=0.72, most=60, reach=0.012):
    """Hits that are literally the same recording, found by comparing the waves themselves. Takes the strongest
    hit that is left, collects everything that matches it, and repeats. Returns labels (-1 = no match found) and
    the small timing corrections."""
    L, R = int(seconds * SR), int(reach * SR)
    if len(starts) < 2:
        return np.full(len(starts), -1), np.zeros(len(starts), int)
    return same_pieces(np.stack([cut(x, int(t) - R, L + 2 * R) for t in starts]), R, need, most)


def same_pieces(seg, R, need, most=60):
    n, _, W = seg.shape
    lab, shift = np.full(n, -1), np.zeros(n, int)
    e = np.sqrt((seg ** 2).sum((1, 2))) + 1e-9
    m = int(2 ** np.ceil(np.log2(W + R)))
    Z = np.fft.rfft(seg, m).astype('c8')
    left = list(np.argsort(-e))
    k = 0
    tried = 0
    while left and k < most and tried < 160:
        lead = left[0]
        tried += 1
        idx = np.array(left)
        C = np.fft.irfft((Z[idx] * np.conj(Z[lead])).sum(1), m)
        C = np.concatenate([C[:, -R:], C[:, :R + 1]], 1)
        j = C.argmax(1)
        rho = C[np.arange(len(idx)), j] / (e[idx] * e[lead])
        ok = rho > need
        if ok.sum() >= 2:
            lab[idx[ok]] = k
            shift[idx[ok]] = j[ok] - R
            k += 1
            left = [i for i, g in zip(left, ok) if not g]
        else:
            left.pop(0)
    return lab, shift


def align(seg, ref, reach):
    """how many samples each segment is late compared with ref (-reach..reach), and how alike they are (0-1)"""
    n = seg.shape[-1]
    m = int(2 ** np.ceil(np.log2(n + reach + 1)))
    R = np.conj(np.fft.rfft(ref, m))
    C = np.fft.irfft((np.fft.rfft(seg, m) * R).sum(-2), m)
    C = np.concatenate([C[..., -reach:], C[..., :reach + 1]], -1)
    j = np.argmax(C, -1)
    e = np.sqrt((seg ** 2).sum((-1, -2)) * (ref ** 2).sum() + 1e-12)
    return j - reach, np.take_along_axis(C, j[..., None], -1)[..., 0] / e
