"""Cuts a voice into lines at the breaths, and into words, and spots lines that come back."""
from difflib import SequenceMatcher
import numpy as np
from .dsp import SR, db, envelope
from .repeats import align, cut


def pieces(x, mix=None, longest=3.6, shortest=0.13, gap=0.17, quiet=-30.0):
    """(start, end) samples of every line. mix: the whole song, to leave out what nobody can hear in it. A voice may say only
    a word or two in a whole song, so how loud it is counts where it is there, not on average."""
    e = db(envelope(x, 24)[::256] ** 2)
    hop = 256 / SR
    k = min(len(e), int(.15 / hop))
    top = np.percentile(e[e > np.partition(e, -k)[-k] - 25], 94)
    if top < -58:
        return []
    under = -200.0 if mix is None else db(envelope(mix, 60)[::256] ** 2) + quiet
    on = e > np.maximum(top + quiet, under)
    strong = e > np.maximum(top + quiet, under) + 9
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


def _alike(x, a, b):
    """is this line the same recording again (a copied chorus, a vocal chop)?"""
    k = min(a[1] - a[0], max(int(0.35 * SR), (a[1] - a[0]) // 2))
    return align(cut(x, b[0], k)[None], cut(x, a[0], k), 1400)[1][0] > 0.72


def _plain(t):
    return ''.join(q for q in t.lower() if q.isalnum() or q == ' ').split()


def same_lines(x, P, text):
    """groups the lines of a voice: the same recording again, or the same words sung again in about the same time"""
    left, out = list(range(len(P))), []
    while left:
        i, g = left[0], [left[0]]
        L, w = P[i][1] - P[i][0], _plain(text.get(i, ''))
        for j in left[1:]:
            M, v = P[j][1] - P[j][0], _plain(text.get(j, ''))
            if len(w) > 1 and len(v) > 1 and max(L, M) < 1.5 * min(L, M) and SequenceMatcher(None, w, v, False).ratio() > .8:
                g.append(j)
            elif abs(M - L) < 0.12 * L + 0.05 * SR and _alike(x, P[i], P[j]):
                g.append(j)
        out.append(g)
        left = [j for j in left if j not in g]
    return out


def word_starts(x, W):
    """The reader tells the beginning of a word to about a tenth of a second. The cut goes to the quietest moment around it.
    Returns [word, sample, ends, sure]."""
    e = envelope(x, 14)
    out = []
    for w, s, t, p in W:
        a, b = max(0, int((s - .11) * SR)), min(len(e), int((s + .07) * SR))
        i = a + 32 * int(np.argmin(e[a:b:32])) if b - a > 64 else int(s * SR)
        if out and i - out[-1][1] < .06 * SR:
            i = out[-1][1] + int(.06 * SR)
        out.append([w, max(0, i), int(t * SR), p])
    return out


def between_words(P, S, reach=.4):
    """A line that is too long for one pad has to be cut where nobody breathes. This moves such a cut to the beginning of the
    nearest word. S: what word_starts returned."""
    P = [list(p) for p in P]
    for a, b in zip(P, P[1:]):
        if S and b[0] - a[1] < .03 * SR:
            t = min((w[1] for w in S), key=lambda t: abs(t - b[0]))
            if abs(t - b[0]) < reach * SR and a[0] + .3 * SR < t < b[1] - .3 * SR:
                a[1] = b[0] = t
    return [tuple(p) for p in P]
