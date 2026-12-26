"""Cuts sung or spoken parts into phrases at the breaths, and spots phrases that are repeated exactly."""
import numpy as np
from .dsp import SR, db, envelope, fades, istft
from .repeats import H, N, Source, align, combine, cut, spread


def pieces(x, longest=3.6, shortest=0.13, gap=0.17, quiet=-30.0):
    """(start, end) samples of every phrase"""
    e = db(envelope(x, 24)[::256] ** 2)
    top = np.percentile(e, 97)
    if top < -58:
        return []
    hop = 256 / SR
    on = e > top + quiet
    strong = e > top + quiet + 9
    edge = np.flatnonzero(np.diff(np.r_[0, on.astype(int), 0]))
    runs = [[a, b] for a, b in edge.reshape(-1, 2) if strong[a:b].any()]
    out = []
    for a, b in runs:                                       # breaths shorter than this stay inside a phrase
        if out and (a - out[-1][1]) * hop < gap and (b - out[-1][0]) * hop < longest:
            out[-1][1] = b
        else:
            out.append([a, b])
    final = []
    todo = [r for r in out if (r[1] - r[0]) * hop > shortest]
    while todo:
        a, b = todo.pop(0)
        if (b - a) * hop <= longest:
            final.append((a, b))
            continue
        m = int(0.45 / hop)                                 # too long for one pad: split at the quietest moment
        seg = e[a + m:b - m]
        mid = 1 - 0.25 * np.abs(np.linspace(-1, 1, len(seg)))
        k = a + m + int(np.argmin(seg - 6 * mid))
        todo = [[a, k], [k, b]] + todo
    return sorted((max(0, int(a * 256 - 0.012 * SR)), min(x.shape[1], int(b * 256 + 0.03 * SR))) for a, b in final)


def extract(x, rest, part, top=None):
    """one sound per phrase; a phrase that comes back exactly (a copied chorus, a vocal chop) is one sound"""
    P = pieces(x)
    if not P:
        return []
    m = int(0.35 * SR)
    left = list(range(len(P)))
    out = []
    while left:
        i = left[0]
        a, b = P[i]
        L = b - a
        same, shift = [i], [0]
        for j in left[1:]:
            a2, b2 = P[j]
            if abs((b2 - a2) - L) > 0.12 * L + 0.05 * SR:
                continue
            k = min(L, max(m, L // 2))
            sh, r = align(cut(x, a2 - 1500, k + 3000)[None][:, :, 1500:1500 + k], cut(x, a, k), 1400)
            if r[0] > 0.72:
                same.append(j)
                shift.append(int(sh[0]))
        t = np.array([P[j][0] + s for j, s in zip(same, shift)])
        seg = np.stack([cut(x, int(u), L) for u in t])
        ref = seg[0]
        g = np.array([float((s * ref).sum()) for s in seg]) / (float((ref ** 2).sum()) + 1e-9)
        g = np.clip(g, 0.2, 2)
        q = g.max()
        r = np.stack([cut(rest, int(u), L) for u in t])
        gg = ((g / q) ** 2)[:, None, None]
        Y = seg / (g / q)[:, None, None]
        own = spread(Y).mean(0, keepdims=True)
        S, err, doubt, exact = combine([Source(Y, 0.008 * spread(r) / gg + 0.01 * own + 1e-7 * own.max())], played=False)
        s = fades(istft(S, L, N, H), 0.006, 0.03)
        out.append(dict(part=part, t=t, g=g / q, dur=None, rho=np.ones(len(t)), s=s, L=L, left=doubt, exact=exact, clear=1.0, err=2 * err,
                        e=float((s ** 2).sum())))
        left = [j for j in left if j not in same]
    return out
