"""Pulls single notes out of the pitched layers (bass, guitar, keys, strings, synths...): which notes are played,
when, for how long, and one clean copy of each."""
import os
import numpy as np
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from scipy.signal import resample_poly
from .dsp import SR, db, envelope, fades, istft, stft
from .repeats import (H, N, Source, align, bridged, capped, ceiling, combine, cut,
                      same_pieces, spread, useful_length)

BIG, HOP = 4096, 1024
LOW = 0.5                                                   # share of a held note's quietest repeats to pass over (see ceiling)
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
    model = []
    for k, (i, a, b) in enumerate(span):
        m = (np.outer(W[:, i], HW[i, a:b]) + np.outer(A[:, i], HA[i, a:b])) ** 2
        if shares is not None and shares[k] is not None:
            m = m * (0.03 + shares[k][:F, a:b])
        total[:, a:b] += m
        model.append((a, b, m))
    return X, total, model, ground / total


def _ring(notes, model):
    """The note finder marks a note as over when it gets quiet, but a string, a bell or a piano with the pedal down is
    still sounding. The end is moved to where the note's own share of the sound has really died away."""
    for q, (a, b, m) in zip(notes, model):
        e = m.sum(0)
        j = int(np.clip(round(q[1] * SR / HOP) - a, 1, len(e) - 1))
        top = e[:j + 1].max() + 1e-12
        while j < len(e) - 1 and top * 10 ** -2.7 < e[j + 1] < 1.35 * e[j]:
            j += 1
        q[1] = max(q[1], (a + j) * HOP / SR)


def _note_audio(X, total, m, start, length):
    """audio of one note, and audio of what is uncertain about it"""
    a, b, P = m
    F = P.shape[0]
    M = P / total[:, a:b]
    pad = 2
    t0 = a - pad
    Y = np.zeros((2, 2, X.shape[1], b - a + 2 * pad), 'c8')
    Y[0, :, :F, pad:-pad] = X[:, :F, a:b] * M
    Y[1, :, :F, pad:-pad] = X[:, :F, a:b] * np.sqrt(np.maximum(M * (1 - M), 0))
    y = istft(Y, (Y.shape[-1] - 1) * HOP, BIG, HOP)
    return cut(y, start - t0 * HOP, length)


# ---------------------------------------------------------------- one clean copy of every note

NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
name_of = lambda p: f'{NAMES[int(p) % 12]}{int(p) // 12 - 1}'


def _background(X, share, n):
    Y = np.zeros_like(X)
    F = share.shape[0]
    Y[:, :F] = X[:, :F] * share
    Y[:, F:] = X[:, F:]
    return istft(Y, n, BIG, HOP)


def extract(x, rest, label=None, longest=4.0, most=24, leftover=False, **how):
    """x: a pitched layer. rest: everything else in the song (tells us where the splitter may have leaked).
    label(notes) -> the instrument name of each. Returns sounds like hits.extract does, plus how long each note is held."""
    n = x.shape[1]
    # how strict to be was measured on songs with known notes and on real ones: a bass plays one note at a time, so little
    # can be mistaken for a note there, while real bass guitars give much weaker signs than clean test sounds do
    notes = check_notes(transcribe(x, **how), x, need=0.12 if how.get('one') else 0.25)
    if not notes:
        return ([], x) if leftover else []
    if how.get('one'):
        true_octave(notes, x, how.get('lo', 23))
    X, total, model, back = unmix(x, notes, iters=25)
    # second look: is there a note in what the first model could not explain?
    extra = [q for q in check_notes(transcribe(_background(X, back, n), **how), x, need=0.5)
             if not any(r[2] == q[2] and r[0] - 0.07 < q[0] < r[1] - 0.05 for r in notes)]
    if extra:
        notes = sorted(notes + extra)
    for q, name in zip(notes, label(notes) if label else [''] * len(notes)):
        q.append(name)
    X, total, model, back = unmix(x, notes)
    _ring(notes, model)
    groups = {}
    for k, q in enumerate(notes):
        groups.setdefault((q[2], q[5]), []).append(k)
    # the same pitch under two instrument names is only believed if both are common
    for p in {k[0] for k in groups}:
        fam = sorted([k for k in groups if k[0] == p], key=lambda k: -len(groups[k]))
        for k in fam[1:]:
            if len(groups[k]) < 3 or len(groups[k]) < 0.2 * len(groups[fam[0]]):
                groups[fam[0]] += groups.pop(k)
    pre = int(0.025 * SR)
    for key in list(groups):                                # two instruments can play the same note: tell them apart
        ks = sorted(groups[key])
        if len(ks) < 6:
            continue
        seg = np.stack([_note_audio(X, total, model[k], int(notes[k][0] * SR) - pre, int(0.16 * SR) + 2 * pre)[0] for k in ks])
        lab, _ = same_pieces(seg, pre, 0.66, 12)
        size = np.bincount(lab[lab >= 0], minlength=1)
        real = [g for g in np.argsort(-size) if size[g] >= max(3, 0.12 * len(ks))]
        if len(real) < 2 or size[real].sum() < 0.55 * len(ks):
            continue
        mid = [np.median(np.abs(np.fft.rfft(seg[lab == g].sum(1), 8192)), 0) for g in real]
        mid = [m / np.linalg.norm(m) for m in mid]
        kept = [0]                                          # same tone, only a different start: not a second instrument
        for g in range(1, len(real)):
            if max(float(mid[g] @ mid[h]) for h in kept) < 0.93:
                kept.append(g)
        if len(kept) < 2:
            continue
        spec = np.abs(np.fft.rfft(seg.sum(1), 8192))
        spec /= np.linalg.norm(spec, axis=1, keepdims=True)
        to = np.argmax(np.stack([spec @ mid[g] for g in kept], 1), 1)
        for a, g in enumerate(kept):
            to[lab == real[g]] = a
        own = [float(model[k][2].sum()) for k in ks]        # how loud are notes that sit on this one's overtones?
        over = np.array([db(1e-4 + sum(float(model[j][2].sum()) for j, q in enumerate(notes)
                                       if abs(q[0] - notes[k][0]) < 0.05 and q[2] - key[0] in (12, 19, 24, 28, 31, 36)) / (z + 1e-9))
                         for k, z in zip(ks, own)])
        part = [np.median(over[to == a]) for a in range(len(kept)) if (to == a).any()]
        if max(part) - min(part) > 7:                       # it only sounds different when another note is on top of it
            continue
        groups.pop(key)
        for a in range(len(kept)):
            groups[key + (a,)] = [k for k, z in zip(ks, to) if z == a]
    out = []
    for (p, fam, *_), ks in groups.items():
        ks = sorted(ks)
        if not ks:
            continue
        hold = np.array([notes[k][1] - notes[k][0] for k in ks])
        L = int((min(longest, np.percentile(hold, 95) + 0.35)) * SR)
        start = np.array([int(notes[k][0] * SR) for k in ks])
        lead = np.array([float(model[k][2].sum()) for k in ks])
        clear = np.array([float((model[k][2] ** 2 / total[:, model[k][0]:model[k][1]]).sum()) for k in ks]) / (lead + 1e-9)
        # exact start: where this note's own loudness climbs
        A = np.stack([_note_audio(X, total, model[k], s - pre, pre * 2 + int(0.06 * SR)) for k, s in zip(ks, start)])
        for i in range(len(ks)):
            e = envelope(A[i, 0], 4)
            top = int(np.argmax(e))
            low = e[:top + 1].min()
            r = np.where(e[:top + 1] <= low + 0.18 * (e[top] - low))[0]
            start[i] += int(np.clip((r[-1] if len(r) else pre) - pre, -pre, pre))
        body = np.stack([cut(A[i, 0], 0, A.shape[-1]) for i in range(len(ks))])
        loud = np.sqrt((body ** 2).sum((1, 2)) + 1e-12)
        g = np.clip(loud / np.percentile(loud, 90), 0.03, 1.6)
        room = np.minimum(hold * SR / L, 1)
        o = np.argsort(-(clear * (0.3 + 0.7 * room) * np.sqrt(np.minimum(g, 1))))[:most]
        rough = np.stack([_note_audio(X, total, model[ks[i]], start[i] - 60, L + 60) for i in o])
        y, u = rough[:, 0], rough[:, 1]
        m = int(0.16 * SR)
        ref = y[0, :, :m]
        for reach in (700, 300):                            # line the repeats up on the wave itself
            sh, rho = align(y[..., :m], ref, reach)
            for i, j in enumerate(o):
                if rho[i] > 0.6 and sh[i]:
                    y[i], u[i] = cut(y[i], int(sh[i]), L + 60), cut(u[i], int(sh[i]), L + 60)
                    start[j] += int(sh[i])
            w = np.maximum(rho, 0.05) ** 4 * g[o]
            ref = (y[..., :m] * w[:, None, None]).sum(0) / (w * g[o]).sum()
        _, rho = align(y[..., :m], ref, 40)
        lv = np.clip((y[..., :m] * ref).sum((1, 2)) / ((ref ** 2).sum() + 1e-12), 0.03, 3)
        g[o] = np.where(rho > 0.7, lv, g[o])                # loudness from the match, where there is one
        r = np.stack([cut(rest, int(start[i]) - 60, L + 60) for i in o])
        gg = (g[o] ** 2)[:, None, None]
        Py = spread(y)
        own = (Py / gg).mean(0, keepdims=True)
        t = np.arange(own.shape[-1]) * H
        held = t[None] < (hold[o] * SR)[:, None] + 0.03 * SR                      # a note says nothing after its end
        err = (0.6 * spread(u) + 0.004 * spread(r)) / gg + 0.02 * own + 1e-7 * own.max() + np.where(held[:, None], 0, 30.0) * own
        src = Source(y / g[o][:, None, None], err)
        S, e, left, exact = combine([src], played=float(np.median(rho)) < 0.6)
        if len(o) >= 3:
            S = capped(S, ceiling(Py / gg, held & (g[o] > 0.25)[:, None], LOW))
        s = istft(bridged(S), L + 60, N, H)
        L2 = max(int(0.09 * SR), useful_length(s, -46, longest))
        s = fades(s[:, :L2], 0.0012, min(0.05, L2 / SR / 4))
        w = body.shape[-1] - pre + 60                       # no two strokes of a real player are the same wave, which makes the combined copy
        g = g * np.clip(loud / np.sqrt((s[:, :w] ** 2).sum() + 1e-12) / np.maximum(g, 1e-3), 1.0, 1.6)     # a little quiet: undo that
        out.append(dict(part=fam, pitch=int(p), t=start - 60, g=g, dur=hold, rho=np.ones(len(ks)), s=s, L=L2, left=left, exact=exact, err=2 * e,
                        clear=float(np.average(clear, weights=lead + 1e-9)), e=float((s ** 2).sum()), n_seen=len(o),
                        strength=float(np.mean([notes[k][3] for k in ks]))))
    return (out, _background(X, back, n)) if leftover else out
