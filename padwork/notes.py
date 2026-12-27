"""Single notes in the layers with an instrument: which ones are played, when, and how much of every pitch and moment
belongs to each of them."""
import os
import numpy as np
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from scipy.signal import resample_poly
from .dsp import SR, db, istft, stft

BIG, HOP = 4096, 1024
TAIL = 1.4                                                  # seconds a note may ring on after it is let go
_net = None


# ---------------------------------------------------------------- which notes are played (Spotify's Basic Pitch)

def _run_net(y):
    """y: mono 22.05 kHz -> note, onset strength per 11.6 ms frame and piano key (A0..C8)"""
    global _net
    if _net is None:
        import onnxruntime
        o = onnxruntime.SessionOptions()
        o.log_severity_level = 3
        _net = onnxruntime.InferenceSession(os.path.join(os.path.dirname(__file__), 'notes.onnx'), o,
                                            providers=['CPUExecutionProvider'])
    size, hop = 43844, 142 * 256                            # whole frames per step, so times never drift
    y = np.concatenate([np.zeros(15 * 256, 'f4'), y.astype('f4')])
    starts = range(0, len(y), hop)
    A, B = [], []
    for i in range(0, len(starts), 16):
        X = np.stack([np.pad(y[s:s + size], (0, max(0, size - len(y[s:s + size])))) for s in starts[i:i + 16]])[..., None]
        a, b = _net.run(['StatefulPartitionedCall:1', 'StatefulPartitionedCall:2'], {'serving_default_input_2:0': X})
        A.append(a[:, 15:-15].reshape(-1, 88))
        B.append(b[:, 15:-15].reshape(-1, 88))
    return np.concatenate(A), np.concatenate(B)


FRAME = 256 / 22050.0


def heard(x):
    """how surely every piano key sounds at every moment (frames of 11.6 ms, 88 keys from A0)"""
    m = resample_poly(x.mean(0), 1, 2).astype('f4')
    pk = np.abs(m).max()
    return _run_net(m / pk * 0.8)[0] if pk > 1e-5 else np.zeros((1, 88), 'f4')


def transcribe(x, lo=28, hi=100, on=0.5, hold=0.3, shortest=5, one=False):
    """list of [start seconds, end seconds, midi pitch, strength, how clearly it is struck]"""
    m = resample_poly(x.mean(0), 1, 2).astype('f4')
    pk = np.abs(m).max()
    if pk < 1e-5:
        return []
    F, O = _run_net(m / pk * 0.8)
    n = min(len(F), int(len(m) / 256) + 1)
    F, O = F[:n].copy(), O[:n].copy()
    keep = np.zeros(88, bool)
    keep[max(0, lo - 21):min(88, hi - 20)] = True
    F[:, ~keep] = 0
    O[:, ~keep] = 0
    d = np.min([np.maximum(0, F - np.pad(F, ((k, 0), (0, 0)))[:len(F)]) for k in (1, 2)], 0)
    d[:2] = 0
    raw = maximum_filter1d(O, 5, axis=0)
    if d.max() > 0:
        O = np.maximum(O, d / d.max() * O.max())
    pkm = (O == maximum_filter1d(O, 3, axis=0)) & (O >= on)
    left = F.copy()
    notes = []

    def follow(t, p):
        i, k = t + 1, 0
        while i < n - 1 and k < 11:
            k = k + 1 if left[i, p] < hold else 0
            i += 1
        return i - k

    ts, ps = np.where(pkm)
    for t, p in zip(ts[::-1], ps[::-1]):
        if t >= n - 1:
            continue
        e = follow(t, p)
        if e - t <= shortest:
            continue
        a = float(F[t:e, p].mean())
        left[t:e, max(0, p - 1):p + 2] = 0
        notes.append([t * FRAME, e * FRAME, p + 21, a, float(raw[t, p])])
    for _ in range(4000):                                   # held notes whose start was not marked
        t, p = np.unravel_index(np.argmax(left), left.shape)
        if left[t, p] <= hold:
            break
        e = follow(t, p)
        i, k = t - 1, 0
        while i > 0 and k < 11:
            k = k + 1 if left[i, p] < hold else 0
            i -= 1
        s = i + 1 + k
        a = float(F[s:max(e, s + 1), p].mean())
        left[s:max(e, s + 1), max(0, p - 1):p + 2] = 0
        left[t, p] = 0
        if e - s > shortest:
            notes.append([s * FRAME, e * FRAME, p + 21, a, float(raw[s, p])])
    notes.sort()
    if one:                                                 # one note at a time (bass)
        out = []
        for q in notes:
            if out and q[0] < out[-1][1] - 0.02:
                a = out[-1]
                if q[0] - a[0] < 0.045:
                    if q[3] > a[3]:
                        out[-1] = q
                    continue
                a[1] = min(a[1], q[0])
            out.append(q)
        notes = [q for q in out if q[1] - q[0] > 0.04]
    return notes


def _strength(x, pitches):
    """loudness over time (5.8 ms steps) at the overtones of each pitch"""
    n, hop = 2048, 256
    P = (np.abs(stft(x, n, hop)) ** 2).sum(0)
    f = SR / n
    out = {}
    for p in pitches:
        f0 = 440 * 2 ** ((p - 69) / 12)
        e = 0
        for h in range(1, 9):
            c = h * f0 / f
            if c > n // 2 - 3:
                break
            a, b = int(np.floor(c - 1)), int(np.ceil(c + 1)) + 1
            e = e + P[max(1, a):b].sum(0)
        out[p] = uniform_filter1d(e, 3)
    return out, hop


def check_notes(notes, x, need=0.38):
    """Keeps the notes that are really struck; a piece of a note that goes on just makes that note longer.
    (The weights were fitted on songs with known notes and cross-checked on songs not used for fitting.)"""
    if not notes:
        return []
    E, hop = _strength(x, sorted({q[2] for q in notes}))
    out, last = [], {}
    for s, e, p, a, o in sorted(notes):
        v = E[p]
        t = min(int(s * SR / hop), len(v) - 1)
        rise = db((v[t:t + 14].max() + 1e-9) / (v[max(0, t - 14):max(1, t - 3)].mean() + 1e-9))
        z = 10.46 * o + 1.74 * np.clip(rise, 0, 20) / 20 + 7.17 * a + 4.05 * min(e - s, 1.0) - 13.09
        prev = last.get(p)
        if 1 / (1 + np.exp(-z)) < need:
            if prev is not None and s < prev[1] + 0.09:
                prev[1] = max(prev[1], e)
            continue
        if prev is not None and prev[1] > s:
            prev[1] = s
        q = [s, e, p, a, o]
        out.append(q)
        last[p] = q
    return [q for q in out if q[1] - q[0] > 0.045]


def true_octave(notes, x, lo):
    """The note finder tends to hear very low notes an octave too high. If there is clear sound halfway between a note's
    overtones, the real note is the one an octave below."""
    if not notes:
        return notes
    n, hop = 8192, 1024
    P = (np.abs(stft(x, n, hop)) ** 2).sum(0)
    for q in notes:
        a = int((q[0] + 0.04) * SR / hop)
        p = P[:, a:max(a + 3, int(min(q[1], q[0] + 0.5) * SR / hop))]
        if q[2] - 12 < lo or not p.shape[1]:
            continue
        p = p.mean(1)
        c = 440 * 2 ** ((q[2] - 69) / 12) * n / SR
        at = lambda h: float(p[max(1, int(round(h * c)) - 1):int(round(h * c)) + 2].sum())
        if sum(at(h) for h in (0.5, 1.5, 2.5, 3.5)) > 0.085 * sum(at(h) for h in range(1, 9)):
            q[2] -= 12
    return notes


# ---------------------------------------------------------------- pulling overlapping notes apart

def _overtone_plan(keys, f):
    """Which overtones of which pitch are hidden under another pitch's (an octave apart, half of them are)."""
    plan = []
    for i, (p, fam) in enumerate(keys):
        f0 = 440 * 2 ** ((p - 69) / 12)
        rows = []
        for h in range(1, 25):
            c = h * f0
            if c > f[-1] - 60:
                break
            wid = 1.3 * SR / BIG + 0.007 * c
            a, b = np.searchsorted(f, [c - 0.8 * wid, c + 0.8 * wid])
            hid = False
            for j, (r, _) in enumerate(keys):
                if r > p:
                    m = h * 2 ** ((p - r) / 12)
                    if m > 0.9 and abs(m - round(m)) < 0.012 * m:
                        hid = True
                        break
            rows.append((a, max(b, a + 1), hid))
        plan.append(rows)
    return plan


def _believable(W, keys, plan):
    """An octave played on top of a note looks just like that note with loud even overtones. What a note can claim is
    limited to what the same instrument does on its other notes, or to what fits between the overtones beside it;
    the rest is left for the note above."""
    amp = np.full((len(keys), 24), np.nan)
    hid = np.zeros((len(keys), 24), bool)
    for i, rows in enumerate(plan):
        for h, (a, b, q) in enumerate(rows):
            amp[i, h] = np.log(W[a:b, i].sum() + 1e-7)
            hid[i, h] = q
    for fam in {k[1] for k in keys}:
        I = np.array([i for i, k in enumerate(keys) if k[1] == fam])
        if not hid[I].any():
            continue
        A = np.where(hid[I], np.nan, amp[I])
        with np.errstate(all='ignore'):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                off = np.nanmean(A[:, :6], 1, keepdims=True)
                prof = np.nanmedian(A - off, 0)
                seen = np.isfinite(A).sum(0)
                off = np.nanmedian(A - prof, 1)
        for r, i in enumerate(I):
            for h, (a, b, q) in enumerate(plan[i]):
                if not q:
                    continue
                say = []
                if seen[h] >= 2 and np.isfinite(off[r]) and np.isfinite(prof[h]):
                    say.append(prof[h] + off[r])
                side = [amp[i, g] for g in (h - 1, h + 1) if 0 <= g < len(plan[i]) and not hid[i, g]]
                if side:
                    say.append(float(np.mean(side)))
                if say:
                    most = max(say) + 0.35
                    if amp[i, h] > most:
                        W[a:b, i] *= np.exp(most - amp[i, h])


class Model:
    """what unmix found out: the overtones of every pitch, how loud each one is at every moment, and the attack noise"""

    def __init__(self, notes, span, W, HW, A, HA):
        self.notes, self.span, self.W, self.HW, self.A, self.HA = notes, span, W, HW, A, HA

    def __len__(self):
        return len(self.span)

    def __getitem__(self, k):
        """first frame, last frame, and this note's own part of every pitch and moment (as power)"""
        i, a, b = self.span[k]
        return a, b, (np.outer(self.W[:, i], self.HW[i, a:b]) + np.outer(self.A[:, i], self.HA[i, a:b])) ** 2

    def __iter__(self):
        return (self[k] for k in range(len(self)))


def unmix(x, notes, shares=None, iters=40):
    """Models the layer as notes with overtones (plus a pick/hammer noise at each start, plus a background) and
    works out how much of every pitch at every moment belongs to every note.
    shares: per note, a (freq, time) picture of where the splitter hears that note's instrument (or None).
    Returns the layer's spectrum, the model's total, every note's own part of it, and the background's share."""
    X = stft(x, BIG, HOP)
    top = int(17000 * BIG / SR)
    V = np.sqrt((np.abs(X[:, :top]) ** 2).sum(0)).astype('f4') + 1e-7
    F, T = V.shape
    keys = sorted({(q[2], q[5] if len(q) > 5 else '') for q in notes})
    K = len(keys)
    idx = {k: i for i, k in enumerate(keys)}
    f = np.arange(F) * SR / BIG
    W, U = np.zeros((F, K), 'f4'), np.zeros((F, K), bool)
    for i, (p, _) in enumerate(keys):
        f0 = 440 * 2 ** ((p - 69) / 12)
        for h in range(1, 41):
            c = h * f0
            if c > f[-1] - 50:
                break
            wid = 1.3 * SR / BIG + 0.007 * c
            a, b = np.searchsorted(f, [c - 1.6 * wid, c + 1.6 * wid])
            U[a:b + 1, i] = True
            W[a:b + 1, i] += np.exp(-0.5 * ((f[a:b + 1] - c) / (0.6 * wid)) ** 2) / h
    W *= U
    A = np.full((F, K), 1.0 / F, 'f4')                      # the attack noise of each pitch
    Z = np.stack([V.mean(1) ** 0.5, np.ones(F, 'f4'), 1 / (1 + f / 500.0)], 1).astype('f4')   # background
    HW, HA = np.zeros((K, T), 'f4'), np.zeros((K, T), 'f4')
    span = []
    fr = SR / HOP
    byk = {}
    for k, q in enumerate(notes):
        i = idx[(q[2], q[5] if len(q) > 5 else '')]
        byk.setdefault(i, []).append((q[0], k))
    nxt = {}
    for i, v in byk.items():
        v.sort()
        for (s, k), (s2, _) in zip(v, v[1:]):
            nxt[k] = s2
    for k, q in enumerate(notes):
        i = idx[(q[2], q[5] if len(q) > 5 else '')]
        a = max(0, int(round(q[0] * fr)) - 1)
        stop = min(nxt.get(k, 1e9), q[1] + TAIL)
        b = int(np.clip(np.ceil(stop * fr), a + 2, T))
        if k in nxt:
            b = max(a + 1, min(b, int(round(nxt[k] * fr)) - 1))
        span.append((i, a, b))
        HW[i, a:b] = 1
        HA[i, a:a + 3] = 0.5
    level = V.mean()
    for M in (W, A, Z):
        M /= M.sum(0, keepdims=True) + 1e-9
    HW *= level * F / 8
    HA *= level * F / 30
    HZ = np.full((Z.shape[1], T), level * F / 60, 'f4')
    comps = [[W, HW], [A, HA], [Z, HZ]]
    plan = _overtone_plan(keys, f)
    for it in range(iters):
        for B, G in comps:
            R = V / (sum(b @ g for b, g in comps) + 1e-7)
            G *= (B.T @ R) / (B.sum(0)[:, None] + 1e-7)
        if it > 2:
            for n, (B, G) in enumerate(comps):
                R = V / (sum(b @ g for b, g in comps) + 1e-7)
                B *= (R @ G.T) / (G.sum(1)[None] + 1e-7)
                if n == 0:
                    B *= U
                    if it >= 4:
                        _believable(B, keys, plan)
                s = B.sum(0, keepdims=True) + 1e-9
                B /= s
                G *= s.T
    # energies rather than levels add up when sounds overlap
    ground = (Z @ HZ) ** 2 + 1e-9
    total = ground.copy()
    model = Model(notes, span, W, HW, A, HA)
    for a, b, m in model:
        total[:, a:b] += m
    return X, total, model, ground / total


def active_share(X, total, model, keep):
    """Shares a layer out among its notes so that nothing is left over: at every pitch and moment the parts add up to one.
    What belongs to no note in particular (breath, bow, room, a note nobody recognized) goes to the notes that sound at that
    moment, by their loudness. Only where a layer has sound but hardly any note does it stay behind.
    keep: the notes that are wanted. Yields note, first frame, last frame, share (freq, time)."""
    F, T = total.shape
    keep = sorted(keep)
    mine = np.zeros((F, T), 'f4')
    loud = {}
    for k in keep:
        a, b, m = model[k]
        mine[:, a:b] += m
        loud[k] = m.sum(0)
    sum_ = np.zeros(T)
    for k in keep:
        _, a, b = model.span[k]
        sum_[a:b] += loud[k]
    known = uniform_filter1d(mine.sum(0) / (total.sum(0) + 1e-12), 5)
    trust = np.clip((known - 0.06) / 0.12, 0, 1)            # below this it is another sound, not the rest of a note
    over = np.maximum(total - mine, 0)
    for k in keep:
        _, a, b = model.span[k]
        w = (loud[k] / (sum_[a:b] + 1e-12) * trust[a:b]).astype('f4')
        M = np.empty((X.shape[1], b - a), 'f4')
        M[:F] = (model[k][2] + over[:, a:b] * w) / total[:, a:b]
        M[F:] = w
        yield k, a, b, M


NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
name_of = lambda p: f'{NAMES[int(p) % 12]}{int(p) // 12 - 1}'


def _background(X, share, n):
    Y = np.zeros_like(X)
    F = share.shape[0]
    Y[:, :F] = X[:, :F] * share
    Y[:, F:] = X[:, F:]
    return istft(Y, n, BIG, HOP)


def single(x, lo=28, hi=100):
    """The single notes of a layer: a list of [begins, ends (seconds), MIDI number, ...], what unmix found out about them, and
    how much of the layer they explain (0-1)."""
    n = x.shape[1]
    notes = check_notes(transcribe(x, lo=lo, hi=hi), x, need=0.25)
    if len(notes) < 3:
        return [], None, None, 0.0
    X, total, model, back = unmix(x, notes, iters=20)
    # second look: is there a note in what the first model could not explain?
    extra = [q for q in check_notes(transcribe(_background(X, back, n), lo=lo, hi=hi), x, need=0.5)
             if not any(r[2] == q[2] and r[0] - 0.07 < q[0] < r[1] - 0.05 for r in notes)]
    if extra:
        notes = sorted(notes + extra)
        X, total, model, back = unmix(x, notes, iters=30)
    P = (np.abs(X[:, :len(total)]) ** 2).sum(0)
    return notes, total, model, float((P * (1 - back)).sum() / (P.sum() + 1e-12))
