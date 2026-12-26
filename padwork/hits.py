"""Pulls the individual hits out of the drum layer: which drum sounds there are, every place each one plays,
and one clean copy of each."""
import numpy as np
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from .dsp import SR, db, envelope, fades, istft, melbank, onsets, power, stft
from .repeats import (H, N, Places, Prints, Source, align, capped, ceiling, combine, cut, distance, fading, same_wave, sort_out, spread,
                      useful_length)

LONGEST = {'kick': 1.0, 'snare': 1.1, 'toms': 1.6, 'hats': 1.4, 'ride': 2.2, 'crash': 3.2, 'perc': 1.6, 'fx': 2.5}
DOUBT, PULL, CROSS, SELF = 0.06, 0.2, 0.01, 0.02
LEAD = 88                                                   # 2 ms of room before each hit


def _spectrum(s):
    e = melbank(2048, 32) @ (np.abs(stft(s[:, :int(0.2 * SR)], 2048, 512)) ** 2).sum((0, 2))
    return np.sqrt(e / (e.sum() + 1e-12))


def _coincide(a, b, tol):
    """share of a's times that b also has, and the usual offset"""
    if not len(a) or not len(b):
        return 0.0, 0
    b = np.sort(b)
    i = np.searchsorted(b, a)
    i0, i1 = np.clip(i - 1, 0, len(b) - 1), np.clip(i, 0, len(b) - 1)
    d = np.where(np.abs(b[i0] - a) < np.abs(b[i1] - a), b[i0] - a, b[i1] - a)
    ok = np.abs(d) < tol
    return float(ok.mean()), int(np.median(d[ok])) if ok.any() else 0


def _owned(x, D, s, L=int(0.08 * SR)):
    """how much of what is heard at a hit's own pitches really belongs to this part (0-1)"""
    B, out = melbank(1024, 36), []
    for i in range(0, len(s), 128):
        q = s[i:i + 128]
        a, b = [np.einsum('bf,kft->kbt', B, spread(np.stack([cut(y, int(t), L) for t in q])), optimize=True) for y in (x, D)]
        out.append((a * a).sum((1, 2)) / ((a * b).sum((1, 2)) + 1e-15))
    return np.clip(np.concatenate(out), 0, 1)


def _find(part, x, D, quiet=36.0):
    """hits in one drum part, grouped by sound"""
    s, _ = onsets(x)
    if not len(s):
        return []
    P = Prints(x, s)
    own = _owned(x, D, s)
    keep = np.where((P.peak > P.peak.max() - quiet) & (own > 0.2))[0]
    if not len(keep):
        return []
    s, P, own = s[keep], P.take(keep), own[keep]
    lab, sh = same_wave(x, s)
    s = s + sh
    return [dict(part=part, t=s[g].astype(int), pk=P.peak[g], own=float(np.median(own[g]))) for g in sort_out(P, lab)]


def _level(c, x, seconds=0.1):
    """lines the repeats of one group up with each other to the sample, and measures how loud each one is"""
    L = int(seconds * SR)
    t = c['t'] - LEAD
    seg = np.stack([cut(x, int(u), L) for u in t])
    ref = seg[np.argmax((seg ** 2).sum((1, 2)))]
    for reach in (900, 300, 300):                           # low drums can be detected up to 20 ms off at first
        sh, r = align(seg, ref, reach)
        t = t + np.where((np.abs(sh) < reach) & (r > 0.35), sh, 0)
        seg = np.stack([cut(x, int(u), L) for u in t])
        w = np.maximum(r, 0.02) ** 4
        g = np.clip((seg * ref).sum((1, 2)) / (ref ** 2).sum(), 0.03, 4)
        ref = (seg * (w * g)[:, None, None]).sum(0) / ((w * g * g).sum() + 1e-9)
    e = np.sqrt((seg ** 2).sum((1, 2)) / ((ref ** 2).sum() + 1e-12))
    g = np.where(r > 0.5, g, e)
    c['t'], c['rho'], c['g'] = t, r, np.clip(g / np.percentile(g, 95), 0.03, 1.6)
    o = np.argsort(c['t'])                                  # merge doubles that landed on the same spot
    keep = [o[0]]
    for i in o[1:]:
        if c['t'][i] - c['t'][keep[-1]] < 0.02 * SR:
            if c['g'][i] > c['g'][keep[-1]]:
                keep[-1] = i
        else:
            keep.append(i)
    for q in ('t', 'rho', 'g', 'pk'):
        c[q] = c[q][keep]


def _natural(x, t, top):
    """How long a sound rings on its own: the loudness curve after a hit, ignoring everything that rises again
    (later hits can only add loudness, so the lowest level reached so far is what the sound itself allows)."""
    e = np.minimum.accumulate(envelope(cut(x, int(t) + int(0.012 * SR), int(top * SR)), 14))
    k = np.where(e > e[0] * 10 ** (-46 / 20))[0]
    return int(k[-1]) + int(0.03 * SR) if len(k) else int(0.06 * SR)


def _template(c, x, others, n):
    """first estimate of the sound: average of the repeats, each used mostly until the next hit starts"""
    j = np.searchsorted(others, c['t'] + int(0.03 * SR))
    free = np.where(j < len(others), others[np.minimum(j, len(others) - 1)], n) - c['t']
    top = LONGEST[c['part']]
    best = np.argsort(-np.minimum(free, top * SR) * np.minimum(c['g'], 1))[:7]
    L = int(np.clip(np.median([_natural(x, c['t'][i], top) for i in best]), 0.07 * SR, top * SR))
    num, den = np.zeros((2, L), 'f4'), np.full(L, 1e-9, 'f4')
    for t, g, f, r in zip(c['t'], c['g'], free, c['rho']):
        w = np.full(L, 0.003, 'f4')
        w[:max(0, int(f) - LEAD)] = 1
        w *= g * max(r, 0.1) ** 2
        num += cut(x, int(t), L) * w
        den += w * g
    S = stft(num / den, N, H)
    c['L'], c['s'] = L, _tidy(istft(fading(S, np.zeros(S.shape[1:], 'f4'), slack=4.0), L, N, H))


def _tidy(s):
    return fades(s, 0.0008, min(0.02, s.shape[1] / SR / 4))


def _join(C):
    """the splitter sometimes spreads one drum over two parts; pieces that always play together are put back together"""
    tol = 0.022 * SR
    for c in C:
        c['e'] = float((c['s'] ** 2).sum())
        c['spec'] = _spectrum(c['s'])
        c['cent'] = float(np.exp((np.log(np.geomspace(60, 16000, 32)) * c['spec'] ** 2).sum()))
        c['pieces'] = [(c['part'], c['s'], 0)]
    changed = True
    while changed:
        changed = False
        C.sort(key=lambda c: -c['e'])
        for i, a in enumerate(C):
            for b in C[i + 1:]:
                if a['part'] == b['part'] and min(len(a['t']), len(b['t'])) > 2:
                    continue
                ab, _ = _coincide(a['t'], b['t'], tol)
                ba, off = _coincide(b['t'], a['t'], tol)
                like = float((a['spec'] * b['spec']).sum())
                far = abs(np.log2(a['cent'] / b['cent']))
                small = db(b['e'] / a['e'])
                together = ba > 0.84 and ab > 0.84 and not (far > 2 and small > -22)
                leak = ba > 0.84 and small < -7 and like > 0.62
                faint = ba > 0.9 and small < -24 and len(b['t']) > 2
                if together or leak or faint:
                    if ab > 0.6:
                        a['pieces'].append((b['part'], b['s'], -off))
                    C[:] = [c for c in C if c is not b]
                    changed = True
                    break
            if changed:
                break
    return C


def _put(shape, C):
    """the drum layer rebuilt from the sounds"""
    y = np.zeros(shape, 'f4')
    _add(y, C)
    return y


def _expected(C):
    """How loud each hit should be. When two drums land together, the splitter shares their energy out badly, so for
    those hits the loudness that the same drum has when it plays alone is the better guide."""
    goal, pull = [], []
    for c in C:
        busy = np.zeros(len(c['t']), bool)
        for q in C:
            if q is c or (q['s'] ** 2).sum() < 0.05 * (c['s'] ** 2).sum():
                continue
            i = np.clip(np.searchsorted(q['t'], c['t']), 0, len(q['t']) - 1)
            busy |= np.minimum(np.abs(q['t'][i] - c['t']), np.abs(q['t'][np.maximum(i - 1, 0)] - c['t'])) < 0.02 * SR
        alone = c['g'][~busy] if (~busy).sum() >= 2 else c['g']
        goal.append(np.where(busy, 0.3 * c['g'] + 0.7 * np.median(alone), c['g']))
        pull.append(np.where(busy, 1.0, PULL))
    return goal, pull


def _doubt(c):
    return float(np.sqrt(np.clip(c['left'], DOUBT, 0.2)))


def _refine(D, rest, parts, C, most=40):
    """Improves every sound once. Each moment and pitch of a sound is taken mainly from the repeats, and from the
    version of the audio (whole drum layer minus the other sounds, or the splitter's own part), where the least
    else was going on."""
    n = D.shape[1]
    X = [c for c in C if c['exact'] > 0.6]
    if X:                                                   # how loud every hit is, solved for all hits together
        who = np.concatenate([np.full(len(c['t']), j) for j, c in enumerate(X)])
        P = Places(n, [c['L'] for c in X], who, np.concatenate([c['t'] for c in X]), np.concatenate([c['g'] for c in X]))
        goal, pull = _expected(X)
        P.loudness(D - _put(D.shape, [c for c in C if c['exact'] <= 0.6]), [c['s'] for c in X], np.concatenate(goal), np.concatenate(pull))
        for j, c in enumerate(X):
            g = np.clip(P.gain[who == j], 0.6 * c['g'], 1.6 * c['g'])   # one step at a time
            q = np.percentile(g, 95)
            c['s'], c['g'] = c['s'] * q, g / q
    Y, U = np.zeros_like(D), np.zeros_like(D)               # the rebuild so far, and how much of it is in doubt
    _add(Y, C)
    _add(U, C, True)
    for c in sorted(C, key=lambda c: -(c['s'] ** 2).sum()):
        L, s, t, g, q0 = c['L'], c['s'], c['t'], c['g'], _doubt(c)
        A = sum(parts[p] for p in dict.fromkeys(q[0] for q in c['pieces']))
        room = np.append(np.diff(t), n - t[-1])
        o = np.argsort(-(g * (0.4 + np.minimum(room / L, 1)) * np.maximum(c['rho'], 0.1)))[:most]
        mine = np.stack([s * g[k] for k in o])
        d, x, r, y, u = [np.stack([cut(q, int(t[k]), L) for k in o]) for q in (D, A, rest, Y, U)]
        y, u = y - mine, u - mine * q0
        lv, gg = g[o][:, None, None], (g[o] ** 2)[:, None, None]
        own = spread(s[None])
        Pd, Px, Pr = spread(d), spread(x), spread(r)
        share = np.clip(Px / (Pd + 1e-12), 0, 1)
        whole = Source((d - y) / lv, (spread(u) + 0.03 * Pr) / gg + 0.002 * own + 1e-6 * own.max())
        split = Source(x / lv, (CROSS * spread(d - x) + 0.012 * Pr + spread(y) * share) / gg + SELF * own + 1e-6 * own.max())
        S, err, left, exact = combine([whole, split] if c['exact'] > 0.6 or c['fresh'] else [split], c['rho_med'] < 0.6)
        fit = np.where((g[o] > 0.3) & (t[o] + L < n))[0]
        if len(fit) >= 2:
            cap = ceiling(Pd[fit] / gg[fit])
            m = max(2, int(0.05 * SR / H))                  # repeats the splitter caught properly
            got = (Px[:, :, :m].sum((1, 2)) / gg[:, 0, 0]) / (own[:, :, :m].sum() + 1e-12)
            ok = fit[got[fit] > 0.55]
            if len(ok) >= 2:
                tail = np.clip((np.arange(own.shape[-1]) * H / SR - 0.04) / 0.06, 0, 1)[None]
                c2 = 1.4 * ceiling(Px[ok] / gg[ok])
                cap = np.minimum(cap, c2 * 10 ** (3 * (1 - tail)))
            S = capped(S, cap)
        new = _tidy(istft(fading(S, err), L, N, H))
        c['left'], c['exact'], c['fresh'], c['err'] = left, exact, False, 2 * err
        for v, w in ((Y, 1.0), (U, None)):                  # keep the running rebuild up to date
            _add(v, [dict(c, s=new * (w or _doubt(c)) - s * (w or q0))])
        c['s'] = new
    top = max(float((c['s'] ** 2).sum()) for c in C)
    for c in C:
        L = max(int(0.06 * SR), useful_length(c['s'], -50))  # drop silent tails
        if L < 0.92 * c['L']:
            c['s'], c['L'] = _tidy(c['s'][:, :L]), L
        c['e'] = float((c['s'] ** 2).sum())
    C[:] = [c for c in C if len(c['t']) and c['e'] > top * 1e-5]
    return _put(D.shape, C)


def _drop_leaks(C):
    """groups that are only the shadow of a louder drum: they never play without it and most of what is heard at
    their pitches belongs to it, or it is so much louder that they cannot be heard at all"""
    out = []
    for c in C:
        lv = float(np.median(c['pk']))
        bad = c['own'] < 0.4 and lv < max(float(np.median(q['pk'])) for q in C) - 38
        for q in C:
            d = float(np.median(q['pk'])) - lv
            if q is c or q['part'] == c['part'] or d < 3:
                continue
            w, _ = _coincide(c['t'], q['t'], 0.022 * SR)
            if w > 0.84 and (c['own'] < 0.45 or d > 30):
                bad = True
        if not bad:
            out.append(c)
    return out


def _same(C):
    """once cleaned up, two groups can turn out to be the same sound after all"""
    C.sort(key=lambda c: -len(c['t']))
    i = 0
    while i < len(C):
        a = C[i]
        for b in C[i + 1:]:
            if a['cls'] != b['cls']:
                continue
            m = min(a['L'], b['L'], int(0.12 * SR))
            sh, r = align(b['s'][None, :, :m], a['s'][:, :m], 300)
            if r[0] < 0.8:
                pa, pb = [Prints(cut(q['s'], -300, m + 900), np.array([300 + LEAD])) for q in (a, b)]
                if distance(pa, pb)[0, 0] > (4.0 if len(b['t']) > 2 else 6.0):
                    continue
                k = np.sqrt((b['s'][:, :m] ** 2).sum() / (a['s'][:, :m] ** 2).sum())
            else:
                k = r[0] * np.sqrt((b['s'][:, :m] ** 2).sum() / (a['s'][:, :m] ** 2).sum())
            a['t'] = np.concatenate([a['t'], b['t'] + int(sh[0])])
            a['g'] = np.concatenate([a['g'], b['g'] * k])
            a['rho'] = np.concatenate([a['rho'], b['rho']])
            o = np.argsort(a['t'])
            o = o[np.append(True, np.diff(a['t'][o]) > 0.015 * SR)]
            for q in ('t', 'g', 'rho'):
                a[q] = a[q][o]
            a['pieces'] = a['pieces'] + [p for p in b['pieces'] if p[0] not in [z[0] for z in a['pieces']]]
            C[:] = [c for c in C if c is not b]
        i += 1


def _add(y, C, doubt=False):
    n = y.shape[1]
    for c in C:
        s = c['s'] * _doubt(c) if doubt else c['s']
        for t, g in zip(c['t'], c['g']):
            a, b = max(0, int(t)), min(n, int(t) + s.shape[1])
            if b > a:
                y[:, a:b] += s[:, a - int(t):b - int(t)] * g


def _missed(D, Y, C):
    """slides each known sound along what is left over, to find places it plays that were missed"""
    R = D - Y
    n = D.shape[1]
    found = 0
    for c in C:
        if c['exact'] < 0.8 or len(c['t']) < 5 or c['left'] > 0.12:
            continue
        m = min(c['L'], int(0.08 * SR))
        ref = c['s'][:, :m]
        e = float((ref ** 2).sum()) + 1e-9
        size = 1 << 17
        hop = size - m
        F = np.conj(np.fft.rfft(ref, size))
        amp = np.zeros(n, 'f4')
        for a in range(0, n, hop):
            blk = np.fft.irfft((np.fft.rfft(cut(R, a, size)) * F).sum(0), size)[:hop]
            amp[a:a + hop] = (blk / e)[:min(hop, n - a)]
        loc = np.sqrt(np.maximum(uniform_filter1d(np.square(R).sum(0), m, origin=-(m // 2), mode='constant') * m, 1e-9) / e)
        rho = amp / np.maximum(loc, 1e-6)
        pk = (amp == maximum_filter1d(amp, int(0.03 * SR))) & (amp > 0.35 * np.median(c['g'])) & (rho > 0.6)
        new = [t for t in np.where(pk)[0] if np.abs(c['t'] - t).min() > 0.025 * SR]
        if new:
            found += len(new)
            c['t'] = np.concatenate([c['t'], new]).astype(int)
            c['g'] = np.concatenate([c['g'], np.clip(amp[new], 0.03, 1.5)])
            c['rho'] = np.concatenate([c['rho'], rho[new]])
            o = np.argsort(c['t'])
            for q in ('t', 'g', 'rho'):
                c[q] = c[q][o]
    return found


def extract(D, parts, rest=None, rounds=3):
    """D: the drum layer (2, samples). parts: name -> audio of each drum part, adding up to D. rest: the other layers."""
    n = D.shape[1]
    rest = np.zeros_like(D) if rest is None else rest
    full = power(D) + 1e-12
    C = []
    for part, x in parts.items():
        if db(power(x) / full) > -42:
            C += _find(part, x, D)
    C = _drop_leaks(C)
    if not C:
        return [], np.zeros_like(D)
    for part, x in parts.items():
        G = [c for c in C if c['part'] == part]
        for c in G:
            _level(c, x)
        if G:
            every = np.sort(np.concatenate([c['t'] for c in G]))
            for c in G:
                _template(c, x, every, n)
    top = max(float((c['s'] ** 2).sum()) for c in C)
    C = [c for c in C if db((c['s'] ** 2).sum() / top) > -42]
    C = _join(C)
    for c in C:
        L = max(s.shape[1] + max(0, o) for _, s, o in c['pieces'])
        a = np.zeros((2, L), 'f4')
        for _, s, o in c['pieces']:
            a[:, max(0, o):max(0, o) + s.shape[1] - max(0, -o)] += s[:, max(0, -o):]
        c['s'], c['L'], c['net'], c['cls'] = a, L, a.copy(), c['part']
        c['rho_med'], c['exact'], c['left'], c['fresh'] = float(np.median(c['rho'])), 0.0, 0.08, True
    for c, g in zip(C, _expected(C)[0]):
        c['g'] = g
    Y = _put(D.shape, C)
    for k in range(rounds):
        Y = _refine(D, rest, parts, C)
        if k < rounds - 1:
            _same(C)
            _missed(D, _put(D.shape, C), C)
    return C, Y
