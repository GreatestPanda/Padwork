"""Finds repeats of the same sound inside a layer and combines them into one clean copy.

A song plays most of its sounds many times. Whatever was playing over one repeat is usually not there on
another, so lining the repeats up and keeping only what they agree on removes the rest. This works like the
"spike sorting" used on brain recordings: find the shapes, find the times, solve for both together.
"""
import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.ndimage import maximum_filter1d, minimum_filter1d
from scipy.spatial.distance import squareform
from .dsp import SR, db, envelope, istft, melbank, smooth2, stft


N, H = 1024, 256
SURE = 0.06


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


def gate(length, hold, release):
    """1 while a note is held, then a quick fade: used when a sound is cut short in the song"""
    g = np.ones(length, 'f4')
    if hold is not None and 0 < hold < length:
        k = np.arange(length - int(hold))
        g[int(hold):] = np.exp(-k / (release * SR))
    return g


class Places:
    """Where every sound plays: a list of (sound, sample, loudness[, held for]). Puts sounds into the song and
    collects them back out of it."""

    def __init__(self, n, lengths, who, when, gain, hold=None, release=0.05):
        self.n, self.L = n, lengths
        self.who, self.when, self.gain = np.asarray(who), np.asarray(when), np.asarray(gain, 'f4').copy()
        self.span = []
        self.gates = [None] * len(self.who)
        for k, (j, t) in enumerate(zip(self.who, self.when)):
            a, b = max(0, int(t)), min(n, int(t) + lengths[j])
            self.span.append((a, max(a, b), a - int(t)))
            if hold is not None and hold[k] is not None and 0 < hold[k] < lengths[j]:
                self.gates[k] = gate(lengths[j], hold[k], release)

    def put(self, S, only=None):
        y = np.zeros((2, self.n), 'f4')
        for k in range(len(self.who)) if only is None else only:
            a, b, o = self.span[k]
            if b > a:
                p = S[self.who[k]][:, o:o + b - a] * self.gain[k]
                y[:, a:b] += p if self.gates[k] is None else p * self.gates[k][o:o + b - a]
        return y

    def take(self, r):
        out = [np.zeros((2, l), 'f4') for l in self.L]
        for k in range(len(self.who)):
            a, b, o = self.span[k]
            if b > a:
                p = r[:, a:b] * self.gain[k]
                out[self.who[k]][:, o:o + b - a] += p if self.gates[k] is None else p * self.gates[k][o:o + b - a]
        return out

    def loudness(self, x, S, goal, pull, iters=12, seconds=0.12):
        """the loudness of every single hit that best explains the audio, all of them together"""
        m = int(seconds * SR)
        E = len(self.who)
        parts = []
        for k in range(E):
            a, b, o = self.span[k]
            b = min(b, a + m)
            s = S[self.who[k]][:, o:o + b - a]
            parts.append((a, b, s if self.gates[k] is None else s * self.gates[k][o:o + b - a]))
        e = np.array([float((s * s).sum()) for _, _, s in parts]) + 1e-9

        def fwd(g):
            y = np.zeros((2, self.n), 'f4')
            for v, (a, b, s) in zip(g, parts):
                y[:, a:b] += s * v
            return y
        back = lambda r: np.array([float((r[:, a:b] * s).sum()) for a, b, s in parts])
        tail = self.put(S) - fwd(self.gain)                 # ends of long sounds stay as they are
        g = self.gain.astype('f8').copy()
        r = back(x - tail - fwd(g)) + pull * e * (goal - g)
        z = r / (e * (1 + pull))
        p = z.copy()
        rz = (r * z).sum()
        for _ in range(iters):
            Ap = back(fwd(p)) + pull * e * p
            al = rz / ((p * Ap).sum() + 1e-20)
            g += al * p
            r -= al * Ap
            z = r / (e * (1 + pull))
            new = (r * z).sum()
            p = z + new / (rz + 1e-20) * p
            rz = new
        self.gain = np.clip(g, 0.0, 3.0).astype('f4')


def solve(x, places, first, trust, iters=30):
    """The heart of it: the one copy of each sound that, put back at all of its places, best explains the audio.
    Everything that overlaps is solved for together (conjugate gradients). first[j] is what the splitter thinks
    the sound is; trust[j] says, for every pitch and moment, how much to lean on that instead of on the audio."""
    J = len(places.L)
    d = [float((places.gain[places.who == j] ** 2).sum()) + 1e-9 for j in range(J)]
    lean = lambda S: [istft(stft(s, N, H) * trust[j], s.shape[1], N, H) for j, s in enumerate(S)]
    dot = lambda A, B: sum(float((a * b).sum(dtype='f8')) for a, b in zip(A, B))
    op = lambda S: [a + b for a, b in zip(places.take(places.put(S)), lean(S))]
    b = [u + v for u, v in zip(places.take(x), lean(first))]
    s = [p.copy() for p in first]
    r = [u - v for u, v in zip(b, op(s))]
    M = [1.0 / (dj + float(np.median(t))) for dj, t in zip(d, trust)]
    z = [u * m for u, m in zip(r, M)]
    p = [u.copy() for u in z]
    rz = start = dot(r, z)
    for _ in range(iters):
        Ap = op(p)
        a = rz / (dot(p, Ap) + 1e-20)
        for j in range(J):
            s[j] += a * p[j]
            r[j] -= a * Ap[j]
        z = [u * m for u, m in zip(r, M)]
        new = dot(r, z)
        if new < start * 1e-6:
            break
        p = [u + new / (rz + 1e-20) * v for u, v in zip(z, p)]
        rz = new
    return s


# ---------------------------------------------------------------- taking each moment from where it is most exposed


class Source:
    """one place the sound can be read from: some audio, and how much error to expect in it"""

    def __init__(self, seg, err):
        self.Y = stft(seg, N, H)                            # repeats, 2, freq, time
        self.E = smooth2(err, 5, 3) + 1e-12                 # repeats, freq, time: expected error power per channel

    def blend(self):
        w = 1.0 / self.E
        W = w.sum(0)
        A = (w[:, None] * self.Y).sum(0) / W
        P = (w[:, None] * np.abs(self.Y) ** 2).sum(0) / W
        # errors in music repeat along with the music, so averaging removes less of them than it would of noise
        e = np.sqrt((1.0 / W) * (np.sqrt(w).sum(0) / W) ** 2)
        return A, P, e


def spread(seg):
    return (np.abs(stft(seg, N, H)) ** 2).sum(1)


def ceiling(power_k, usable=None, low_share=0.03):
    """A sound can't be louder than its quietest repeat: whatever is only there some of the time is something else.
    power_k: repeats, freq, time (already levelled). usable: which repeats count at each moment. low_share: how many of the
    quietest repeats to pass over. Held notes need more of that than drum hits, because any single one of them may have
    been let go early or struck again, and that must not punch a hole into the sound."""
    P = smooth2(power_k, 7, 3)
    if usable is not None:
        P = np.where(usable[:, None, :], P, np.inf)
    K = np.isfinite(P).sum(0)
    low = np.sort(P, 0)
    pick = np.minimum((K * low_share).astype(int), len(P) - 1)
    v = np.take_along_axis(low, pick[None], 0)[0]
    room = np.select([K >= 12, K >= 5, K >= 3, K == 2], [2.6, 2.2, 1.9, 1.7], 1.0)
    return np.where(np.isfinite(v) & (K >= 2), np.where(np.isfinite(v), v, 0) * room, np.inf)


def fading(S, err, start=0.055, slack=6.0):
    """A struck sound only gets quieter after its attack, at every pitch; anything that rises again is a later hit.
    Moments we are unsure about (err) do not count as quiet."""
    i = max(1, int(start * SR / H))
    if S.shape[-1] <= i + 2:
        return S
    p = smooth2((np.abs(S) ** 2).sum(0), 7, 5) + 1e-14
    m = np.minimum.accumulate(p[:, i:] + smooth2(2 * err, 7, 5)[:, i:], 1) * 10 ** (slack / 10)
    S = S.copy()
    S[..., i:] *= np.sqrt(np.clip(m / p[:, i:], 0, 1))
    return S


def capped(S, cap):
    """leaves natural variation alone, takes out what is far louder than the quietest repeat"""
    p = smooth2((np.abs(S) ** 2).sum(0), 5, 3) + 1e-14
    over = np.clip((db(p) - db(cap) - 8.0) / 8.0, 0, 1)     # 0 below 8 dB over, 1 above 16 dB over
    return S * np.sqrt(np.clip(cap / p, 0, 1)) ** over


def bridged(S, longest=0.15, most=9.0):
    """A held note does not vanish for a moment and come back. Short dips that both sides stand well above are lifted
    again; they come from repeats that were let go early."""
    k = 2 * int(longest * SR / H / 2) + 1
    if S.shape[-1] < k:
        return S
    p = db(smooth2((np.abs(S) ** 2).sum(0), 5, 3) + 1e-14)
    full = minimum_filter1d(maximum_filter1d(p, k, axis=1, mode='nearest'), k, axis=1, mode='nearest')
    lift = np.clip(full - p - 2.0, 0, most)
    return S * 10 ** (lift / 20)


def _sure(S, err):
    """turns down whatever is no louder than its own expected error, and returns the share still in doubt"""
    p = smooth2((np.abs(S) ** 2).sum(0), 5, 3) + 1e-14
    e = 2 * err
    G = np.clip(1.25 * (1 - SURE * e / p), 0, 1)
    return S * G, float((e * G * G).sum() / ((np.abs(S * G) ** 2).sum() + 1e-12))


def combine(sources, played):
    """sources: list of Source. Returns the sound, its expected error, that error as a share, exactness 0-1"""
    parts = [s.blend() for s in sources]
    den = sum(1.0 / e for _, _, e in parts)
    A = sum(a / e for a, _, e in parts) / den
    err = 1.0 / den
    K = len(sources[0].Y)
    if K < 2:
        A, left = _sure(A, err)
        return A, err, left, 0.0
    # how exact are the repeats? compare the average with the typical single repeat, where the sound is well exposed
    s = sources[-1]
    w = 1.0 / s.E
    w1 = w / w.sum(0)
    keff = 1.0 / (w1 ** 2).sum(0)
    p = np.maximum(smooth2((w1[:, None] * np.abs(s.Y) ** 2).sum((0, 1)), 9, 3), 0) + 1e-14
    a = smooth2((np.abs((w1[:, None] * s.Y).sum(0)) ** 2).sum(0), 9, 3)
    c = np.clip((keff * a / p - 1) / np.maximum(keff - 1, 0.25), 0, 1)
    early = slice(0, max(2, int(0.08 * SR / H)))
    lp = p[:, early]
    exact = float((lp * c[:, early]).sum() / lp.sum())
    if not played and exact > 0.8:
        A, left = _sure(A, err)
        return A, err, left, exact
    # played by hand: every repeat is a little different, so keep the best-exposed single one and only take out of
    # it what the other repeats do not have
    f = smooth2((lp * c[:, early]).sum(1, keepdims=True), 25, 1) / (smooth2(lp.sum(1, keepdims=True), 25, 1) + 1e-15)
    mix = np.clip((f - 0.55) / 0.3, 0, 1)
    pw = (np.abs(s.Y) ** 2).sum(1)
    k = int(np.argmin((s.E / (p[None] + 1e-14) * np.sqrt(p)[None]).sum((1, 2)) / np.sqrt(p).sum()))
    typical = p
    cut_to = np.sqrt(np.clip(2.0 * typical / (smooth2(pw[k], 9, 3) + 1e-14), 0, 1))
    one = s.Y[k] * cut_to
    S = A * mix + one * (1 - mix)
    err = err * mix + s.E[k] * (1 - mix)
    S, left = _sure(S, err)
    return S, err, left, exact


def useful_length(s, floor_db=-50.0, longest=6.0):
    """where the sound has died away"""
    e = envelope(s, 12)
    pk = e.max() + 1e-12
    k = np.where(e > pk * 10 ** (floor_db / 20))[0]
    return int(min(longest * SR, (k[-1] + int(0.02 * SR)) if len(k) else int(0.05 * SR), s.shape[-1]))

