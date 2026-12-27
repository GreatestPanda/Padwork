"""Finds every hit in the drum layer: in which part of the kit it is heard, and which hits are the same drum."""
import warnings
import numpy as np
from .dsp import SR, db, istft, melbank, onsets, power, stft
from .repeats import Prints, cut, distance, same_wave, sort_out
from .strokes import STEP, _rise, semitones

_bands = semitones(1024, 45, 15000, 3)
LEAD = 88                                                   # 2 ms of room before each hit
PLATES, SKINS = ('hats', 'ride', 'crash'), ('snare', 'toms', 'perc')
LOOSE = {'kick': 9.0, 'snare': 8.0, 'toms': 8.5, 'hats': 8.0, 'ride': 9.0, 'crash': 9.0, 'perc': 8.0}


def _ear(bands=36):
    """how much less the ear notices low and very high sounds (A-weighting, dB), for the bands of Prints"""
    B = melbank(1024, bands)
    f = np.maximum((B * np.fft.rfftfreq(1024, 1 / SR)).sum(1) / B.sum(1), 20.0) ** 2
    r = 12194.0 ** 2 * f ** 2 / ((f + 20.6 ** 2) * np.sqrt((f + 107.7 ** 2) * (f + 737.9 ** 2)) * (f + 12194.0 ** 2))
    return 20 * np.log10(r) + 2.0


def _owned(x, D, s, L=int(0.08 * SR)):
    """how much of what is heard at a hit's own pitches really belongs to this part (0-1)"""
    B, out = melbank(1024, 36), []
    for i in range(0, len(s), 128):
        q = s[i:i + 128]
        a, b = [np.einsum('bf,kft->kbt', B, (np.abs(stft(np.stack([cut(y, int(t), L) for t in q]), 1024, 256)) ** 2).sum(1), optimize=True) for y in (x, D)]
        out.append((a * a).sum((1, 2)) / ((a * b).sum((1, 2)) + 1e-15))
    return np.clip(np.concatenate(out), 0, 1)


def _together(a, b, tol=int(0.022 * SR)):
    """for every time in a: the number of the nearest one in b, or -1 when none is close"""
    if not len(b):
        return np.full(len(a), -1)
    o = np.argsort(b)
    i = np.clip(np.searchsorted(b[o], a), 1, len(b) - 1) if len(b) > 1 else np.zeros(len(a), int)
    j = np.where(np.abs(b[o[i - 1]] - a) < np.abs(b[o[i]] - a), i - 1, i) if len(b) > 1 else i
    return np.where(np.abs(b[o[j]] - a) < tol, o[j], -1)


def _groups(part, x, s, P, own, loud, top):
    """sorts the hits of one part of the kit by sound. What is rare or faint joins the sound it is closest to."""
    lab, shift = same_wave(x, s)
    G = sort_out(P, lab, loose=LOOSE[part], most=24)
    size = 10 ** ((loud - top) / 20) * own
    whole = size.sum()
    G = sorted(G, key=lambda g: -size[g].sum())
    keep = []
    for i, g in enumerate(G):                               # often enough, or loud and clearly this part, or like none of the others
        other = distance(P.merge([g]), P.merge(keep)).min() if keep else 99
        if i == 0 or (len(g) > 2 and (size[g].sum() > .05 * whole or other > 10)) or (loud[g].max() > top - 14 and own[g].max() > .65 and other > 6):
            keep.append(g)
    keep = keep[:6]
    D = distance(P.merge(G), P.merge(keep))
    for g, d in zip(G, D):
        if not any(g is k for k in keep):
            i = int(np.argmin(d))
            keep[i] = np.append(keep[i], g)
    out = []
    for g in keep:
        g = np.sort(g)
        same = np.bincount(lab[g][lab[g] >= 0], minlength=1).max() / len(g) if (lab[g] >= 0).any() else 0.0
        out.append(dict(part=part, t=(s + shift)[g].astype(int), loud=loud[g], own=own[g], size=float(size[g].sum()), same=float(same)))
    return out


def find(D, parts):
    """D: the drum layer (2, samples), parts: name -> audio of each part of the kit, adding up to D. Returns the drums: part, t (samples), and
    where: for every part of the kit it is heard in, (sample, number of the hit)."""
    ear, full, seen = _ear(), power(D) + 1e-12, {}
    for part, x in parts.items():
        if db(power(x) / full) < -45:
            continue
        s, _ = onsets(x)
        r = _rise(x, 1024, _bands, 2, 16)                   # a real hit rises above what rang before; the shimmer of a long crash does not
        s = np.array([t for t in s if r[max(0, int(t) // STEP - 1):int(t) // STEP + 6].max(initial=0) > 4], int)
        if len(s):
            P = Prints(x, s)
            pic = P.pic.reshape(len(s), 36, -1).max(2)
            seen[part] = [x, s, P, _owned(x, D, s), P.peak + (pic + ear).max(1)]
    if not seen:
        return []
    top = max(float(np.percentile(v[4], 95)) for v in seen.values())
    C = []
    for part, (x, s, P, own, loud) in seen.items():
        k = np.flatnonzero((loud > top - 34) & (own > .2))
        if len(k):
            C += _groups(part, x, s[k], P.take(k), own[k], loud[k], top)
    for c in C:
        c['where'] = {c['part']: [(int(t), j) for j, t in enumerate(c['t'])]}
    # a drum that the splitter has spread over two parts: a group that hardly ever plays without a louder one belongs to it
    for c in sorted(C, key=lambda c: c['size']):
        best = None
        for q in C:
            if q is c or q['part'] == c['part'] or q.get('gone'):
                continue
            j = _together(c['t'], q['t'])
            hit = j >= 0
            plates = c['part'] in PLATES and q['part'] in PLATES        # two kinds of cymbals at the same moments are one that was split in two
            skins = c['part'] in SKINS and q['part'] in SKINS and len(hit) > 5 and hit.mean() > .9      # so is a tom that only plays with the snare
            if hit.mean() > (.7 if plates else .8) and np.median(q['loud'][j[hit]] - c['loud'][hit]) > (0 if plates or skins else 3 if c['own'].mean() < .6 else 8) \
                    and (best is None or hit.sum() > best[1].sum()):
                best = (q, hit, j)
        if best is not None:
            q, hit, j = best
            for p, v in c['where'].items():
                q['where'].setdefault(p, []).extend((t, int(j[i])) for t, i in v if hit[i])
            c['gone'] = True
    C = [c for c in C if not c.get('gone')]
    whole = sum(c['size'] for c in C)
    # a part of the kit that adds next to nothing is bleed, not a drum
    by = {}
    for c in C:
        by.setdefault(c['part'], []).append(c)
    out = []
    for part, S in by.items():
        if sum(c['size'] for c in S) > .03 * whole or any((c['loud'].max() > top - 14 and c['own'].max() > .65) for c in S):
            out += S
    return out


def clean_copy(cuts, starts):
    """One clean copy of a drum sample that is repeated exactly: of every pitch and moment the value most repeats agree on,
    which leaves out whatever leaked into single ones. cuts: (begin, audio), starts: where each hit begins."""
    off = [int(t) - LEAD - p[0] for p, t in zip(cuts, starts)]
    m = int(.09 * SR)
    head = np.stack([cut(p[1], a, m) for p, a in zip(cuts, off)])
    e = np.sqrt((head ** 2).sum((1, 2))) + 1e-9
    C = np.einsum('ict,jct->ij', head, head, optimize=True) / (e[:, None] * e[None])
    k = int(np.argmax(np.median(C, 1)))                     # the most typical one
    good = [i for i in np.argsort(-C[k])[:40] if C[k, i] > .6]
    if len(good) < 3:
        return None
    room = np.array([cuts[i][1].shape[1] - off[i] for i in good])
    L = int(np.percentile(room, 80))
    seg = np.stack([cut(cuts[i][1], off[i], L) for i in good])
    g = C[k, good] * e[good] / e[k]
    Y = stft(seg / g[:, None, None], 1024, 256)
    T = np.arange(Y.shape[-1]) * 256
    Y[np.broadcast_to((T[None] > room[:, None] - 900)[:, None, None], Y.shape)] = np.nan       # over already: has no say in the rest
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        Z = np.nanmedian(Y.real, 0) + 1j * np.nanmedian(Y.imag, 0)
    return istft(np.nan_to_num(Z).astype('c8'), L, 1024, 256).astype('f4')
