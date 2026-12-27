"""Finds every stroke in a layer (a strum, a key, a plucked or bowed note), and which strokes are the same.

A stroke is what the player did at one moment. It is found where the sound rises above everything that was there shortly
before, pitch by pitch, so vibrato and beating strings do not count. Strokes that sound alike share a pad."""
import numpy as np
from scipy.ndimage import maximum_filter1d, minimum_filter1d, uniform_filter1d
from .dsp import SR, db, envelope, loudness
from .repeats import cut, linked

STEP = 256


def semitones(n, lo, hi, per=12):
    """filters that measure the loudness of every semitone (or per steps to an octave) in a spectrum of n samples"""
    f = np.fft.rfftfreq(n, 1 / SR)
    c = lo * 2 ** (np.arange(int(np.floor(per * np.log2(hi / lo))) + 1) / per)
    out = []
    for q in c:
        w = max(q * (2 ** (.5 / per) - 2 ** (-.5 / per)), .9 * SR / n)
        g = np.clip(1 - np.abs(f - q) / w, 0, None)
        out.append(g / max(g.sum(), 1e-9))
    return np.array(out, 'f4')


_tone, _hiss, _look, _deep = semitones(4096, 65.4, 4200), semitones(1024, 900, 14000, 4), semitones(8192, 65.4, 5000), semitones(8192, 30.9, 2500)


def _rise(x, n, B, lag, back, floor=-55.0):
    """how much louder it is now than at any time between lag and back steps ago, over all bands, loud ones counting more"""
    E = loudness(x, n, STEP, B)
    L = np.maximum(db(E / (np.percentile(E.max(0), 99) + 1e-12)), floor)
    w = back - lag + 1
    held = maximum_filter1d(np.pad(L, ((0, 0), (back, 0)), constant_values=floor), w, axis=1)
    T = L.shape[1]
    H = held[:, np.arange(T) + back - lag - (w - 1) // 2]
    for a, b in ((slice(1, None), slice(-1, None)), (slice(None, 1), slice(None, -1))):     # a slide or vibrato moves a little
        H = np.maximum(H, np.vstack([H[a], H[b]]) - 3)
    return uniform_filter1d((np.clip(L - H - 1.0, 0, 18) * 10 ** (L * .03)).sum(0), 3)


def _foot(env, i, reach=1300):
    """from a place where the sound is loud already back to where it starts to climb"""
    top, low = env[i:i + 900].max(), env[max(0, i - reach):i + 1].min()
    while i > 0 and env[i] > low + .15 * (top - low):
        i -= 16
    return max(0, i)


def _gaps(x, deep=12.0):
    """a note that is struck again after the player let go for a moment: a short, deep gap between two loud moments"""
    e = db(envelope(x, 32)[::STEP] ** 2)
    k, n = int(.16 * SR / STEP), len(e)
    if n < 3 * k:
        return []
    m = lambda origin: maximum_filter1d(e, k, mode='nearest', origin=origin)
    left, right = m(k // 2 - 1), m(-(k // 2) + 1)
    return np.flatnonzero((e == minimum_filter1d(e, 9)) & (np.minimum(left, right) - e > deep) & (right > np.percentile(e, 97) - 22)) * STEP


def _swells(x, t, wide=.4, guard=.1, need=.4):
    """chords that melt into each other: most of what is heard after a moment sits at pitches that were quiet before it"""
    P = loudness(x, 4096, STEP, _tone)
    T = P.shape[1]
    w, g = int(wide * SR / STEP), int((guard + 2048 / SR * .5) * SR / STEP)
    c, i = np.cumsum(np.pad(P, ((0, 0), (1, 0))), 1), np.arange(T)
    mean = lambda a, b: (c[:, np.clip(b, 0, T)] - c[:, np.clip(a, 0, T)]) / np.maximum(np.clip(b, 0, T) - np.clip(a, 0, T), 1)
    A, B = mean(i - g - w, i - g), mean(i + g, i + g + w)
    A = np.maximum(A, .5 * np.maximum(np.vstack([A[1:], A[-1:]]), np.vstack([A[:1], A[:-1]])))
    top = np.percentile(P.sum(0), 97) + 1e-12
    r = (B * np.clip((db((B + 1e-15) / (A + 1e-15)) - 4) / 4, 0, 1)).sum(0) / (B.sum(0) + 1e-15)
    r[(db(B.sum(0) / top) < -30) | (db(A.sum(0) / top) < -30)] = 0
    r = uniform_filter1d(r, 9)
    near = np.zeros(T, bool)
    for q in t:
        near[max(0, int((q - (wide + guard) * SR) / STEP)):int((q + (wide + guard) * SR) / STEP) + 1] = True
    r[near] = 0
    return np.flatnonzero((r == maximum_filter1d(r, 2 * (w + g))) & (r > need)) * STEP


def find(x, gap=0.07, need=0.6):
    """x: one layer. Returns the sample every stroke starts at, and how clear it is."""
    if np.abs(x).max() < 1e-4 or x.shape[1] < SR // 4:
        return np.zeros(0, int), np.zeros(0)
    A, C = _rise(x, 4096, _tone, 6, 34), _rise(x, 1024, _hiss, 2, 26)
    T = min(len(A), len(C))
    d = A[:T] / 20 + C[:T] / 10
    peak = d == maximum_filter1d(d, max(3, int(gap * SR / STEP) | 1))
    around = uniform_filter1d(d, int(.5 * SR / STEP) | 1)
    env = envelope(x, 6)
    out = []
    for t in np.flatnonzero(peak & (d > need) & (d > 1.5 * around) & (A[:T] > 5)):
        a, b = max(0, t * STEP - int(.05 * SR)), min(len(env), t * STEP + int(.04 * SR))
        if b - a >= 128:                                    # from where it climbs fastest back to the foot of the climb
            i = 32 * int(np.argmax(np.diff(env[a:b:32])))
            out.append((a + _foot(env[a:b + 900], i), float(d[t])))
    slow = envelope(x, 25)
    for t in _gaps(x):
        b = min(len(slow), t + int(.12 * SR))
        i = t + int(np.argmax(slow[t:b] > .5 * slow[t:b].max()))
        s = _foot(slow, i, i - t + 1)
        if all(abs(s - q[0]) > .09 * SR for q in out):
            out.append((s, .5))
    out += [(int(t), .4) for t in _swells(x, [q[0] for q in out])]
    out.sort()
    keep = []
    for q in out:                                           # two that are too close are one
        if q[0] > x.shape[1] - .06 * SR:
            break                                           # the click of a recording that was cut off
        if keep and q[0] - keep[-1][0] < gap * SR:
            if q[1] > keep[-1][1]:
                keep[-1] = q
        else:
            keep.append(q)
    return np.array([q[0] for q in keep], int), np.array([q[1] for q in keep])


def openings(x, t, quiet=-46.0, pause=0.25):
    """places where sound sets in after a pause without a clear stroke (a swell, a breath): they start a piece too"""
    e = db(envelope(x, 30)[::STEP] ** 2)
    top = np.percentile(e, 97)
    on = e > max(top + quiet, -72)
    k = int(pause * SR / STEP)
    out = []
    for i in np.flatnonzero(np.diff(np.r_[0, on.astype(int)]) > 0):
        if on[max(0, i - k):i].any() or not on[i:i + 9].all():
            continue
        s = max(0, i * STEP - 600)
        if not len(t) or np.abs(t - s).min() > .15 * SR:
            out.append(s)
    return np.array(out, int)


def pictures(x, t, end, low=False, n=8192):
    """what every stroke sounds like: the loudness of each semitone in dB below its loudest. What was ringing before
    counts less than what the stroke brought. low: a bass, where the lowest pitches tell one octave from the next"""
    w = np.hanning(n).astype('f4')
    look = _deep if low else _look
    out = np.zeros((len(t), len(look)), 'f4')
    P = lambda a, stop: (np.abs(np.fft.rfft(_until(cut(x, a, n), stop - a) * w)) ** 2).sum(0)
    for i, (a, b) in enumerate(zip(t, end)):
        a, b = int(a), int(b)
        p, k = 0, 0
        for off in (int(.015 * SR), int(.09 * SR), int(.18 * SR)):
            if k and a + off + n * .6 > b:
                break
            p, k = p + P(a + off, b), k + 1
        p = look @ (p / k)
        old = look @ P(a - n - 200, a - 200)
        new = np.clip((5 - db((p.sum() + 1e-12) / (old.sum() + 1e-12))) / 4, 0, 1)      # 1: a quiet note over something loud, 0: it drowns the rest
        out[i] = db(np.maximum(p - .7 * new * old, .06 * p) + 1e-9)
    return np.maximum(out - out.max(1, keepdims=True), -30) if len(t) else out


def _until(s, k):
    if k < s.shape[-1]:
        s[..., max(0, k):] = 0
    return s


def apart(Q, R=None, k=28.0):
    """typical difference in dB between every pair of pictures, listening mostly to the loud pitches"""
    R = Q if R is None else R
    Q, R = Q.astype('f8'), R.astype('f8')
    WX, WY = 10 ** (Q / k), 10 ** (R / k)
    a = (WX * Q * Q).sum(1)[:, None] - 2 * (WX * Q) @ R.T + WX @ (R * R).T
    b = ((WY * R * R).sum(1)[:, None] - 2 * (WY * R) @ Q.T + WY @ (Q * Q).T).T
    return np.sqrt(np.maximum(.5 * (a / WX.sum(1)[:, None] + b / WY.sum(1)[None]), 0))


def tones(x, t, end, low=27.0, high=420.0):
    """for a layer that plays one note at a time: the pitch of every stroke (a MIDI number with decimals), or nan where none is
    clear. It compares the wave with itself a little later (YIN), which tells neighbouring notes apart even at 30 Hz."""
    from scipy.signal import resample_poly
    r = SR // 5
    y = resample_poly(x.mean(0), 1, 5)
    a, b = int(r / high), int(r / low) + 2
    out = np.full(len(t), np.nan)
    for i, (s, e) in enumerate(zip(t, end)):
        s, e = s / 5, min(e / 5, len(y))
        s += min(.09 * r, max(0, (e - s) - .16 * r))        # past the kick that often comes with it
        z = y[int(s):int(min(e, s + .5 * r))]
        n = min(len(z) - b, int(.12 * r))
        if n < .03 * r:
            continue
        found = []
        for o in range(0, len(z) - n - b + 1, int(.05 * r)):
            w = z[o:o + n + b]
            c = np.cumsum(np.r_[0, w ** 2])
            k = np.arange(b)
            d = c[n] + c[k + n] - c[k] - 2 * np.correlate(w, w[:n], 'valid')[:b]        # how different it is k samples later
            if c[n] < 1e-7:
                continue
            m = d[1:] * np.arange(1, b) / np.maximum(np.cumsum(d[1:]), 1e-12)           # compared with all shorter shifts
            m = np.r_[1, m]
            q = np.flatnonzero((m[a:b - 1] < .25) & (m[a:b - 1] <= m[a - 1:b - 2]) & (m[a:b - 1] <= m[a + 1:b])) + a
            if not len(q):
                continue
            q = q[m[q] < m[q].min() + .08][0]               # the first good one: twice as late fits just as well
            u, v, w3 = m[q - 1:q + 2]
            q = q + .5 * (u - w3) / max(u - 2 * v + w3, 1e-9)
            found.append(69 + 12 * np.log2(r / q / 440))
        if len(found) > 1 or found and e - s < .25 * r:
            p = float(np.median(found))
            if np.mean(np.abs(np.array(found) - p) < .6) >= .5:
                out[i] = p
    return out


def alike(Q, tone=None, limit=6.5, most=32):
    """Groups of strokes that are the same chord or note, the biggest first. A single one that is only a little further off
    joins its nearest group. tone: the pitch of every stroke if it is known; different notes never share a group.
    Never more groups than most: then more difference is allowed. That changes nothing about how the song sounds, only how
    many pads it takes."""
    if len(Q) < 2:
        return [np.arange(len(Q))] if len(Q) else []
    D = apart(Q)
    if tone is not None:
        away = np.abs(tone[:, None] - tone[None])
        D = np.where(away > .7, 99.0, np.where(away < .4, .8 * D, D))
    m = linked(D, limit)
    while m.max() + 1 > most:
        limit *= 1.08
        m = linked(D, limit)
    G = sorted([np.flatnonzero(m == k) for k in range(m.max() + 1)], key=len, reverse=True)
    big = [g for g in G if len(g) > 2]
    if len(big) < 2:
        return G
    rest = []
    for g in G[len(big):]:
        d = [float(D[np.ix_(g, b)].mean()) for b in big]
        k = int(np.argmin(d))
        if d[k] < 1.4 * limit:
            big[k] = np.append(big[k], g)
        else:
            rest.append(g)
    return sorted([np.sort(g) for g in big + rest], key=len, reverse=True)
