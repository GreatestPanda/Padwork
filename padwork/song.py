"""The whole journey from a song file to a playable board."""
import numpy as np
from . import hits, notes, phrases
from .dsp import SR, db, envelope, fades, istft, melbank, power, stft
from .repeats import H, N, Source, align, bridged, capped, ceiling, combine, cut, gate, spread, useful_length

VERSION = 1
KIT = ('kick', 'snare', 'toms', 'hats', 'ride', 'crash', 'perc')
LAYER_OF = {**{k: 'Drums' for k in KIT}, 'fx': 'Effects', 'lead': 'Vocals', 'back': 'Backing vocals'}
COLOUR = {'kick': (1, .05, .02), 'snare': (1, .30, 0), 'toms': (1, .08, .28), 'hats': (1, .78, 0), 'ride': (.75, .95, .05),
          'crash': (.95, .9, .35), 'perc': (.85, .45, .1), 'Bass': (.02, .12, 1), 'Guitar': (.05, 1, .10), 'Keys': (0, .85, .95),
          'Synth': (.50, .05, 1), 'Strings': (.25, .45, 1), 'Wind': (.1, .9, .5), 'Bells': (.6, 1, .9), 'Other': (.35, .75, .75),
          'Vocals': (1, .05, .75), 'Backing vocals': (.65, .15, .55), 'Effects': (.8, .8, .8)}
ORDER = ['Drums', 'Bass', 'Guitar', 'Keys', 'Synth', 'Strings', 'Wind', 'Bells', 'Other', 'Vocals', 'Backing vocals', 'Effects']


# ---------------------------------------------------------------- taking the layers apart

def _labeller(fam, rest, scale):
    P = (np.abs(stft(rest * scale, 2048, 512)) ** 2).sum(0)
    T = P.shape[1]
    keep = {f: v for f, v in fam.items() if db(np.minimum(v[:, :T], P[:, :v.shape[1]]).sum() / (P.sum() + 1e-9)) > -17}

    def evidence(q):
        a = int(q[0] * SR / 512)
        b = max(a + 3, int(min(q[1], q[0] + 0.6) * SR / 512))
        f0 = 440 * 2 ** ((q[2] - 69) / 12)
        bins = np.unique([int(round(h * f0 * 2048 / SR)) for h in range(1, 9) if h * f0 < 9000])
        whole = float(P[bins, a:b].sum()) + 1e-9
        e = {f: float(np.minimum(v[bins, a:b], P[bins, a:min(b, v.shape[1])] if v.shape[1] >= b else 0).sum()) if v.shape[1] >= b else 0.0
             for f, v in keep.items()}
        return {f: v / whole for f, v in e.items()}

    def label(notes):
        """names the instrument of every note: the splitter's best guess, but only among instruments that carry a real
        part of the song, so that one instrument does not end up under five names"""
        ev = [evidence(q) for q in notes]
        size = [q[3] * (q[1] - q[0] + 0.1) for q in notes]
        tot = {}
        for e, z in zip(ev, size):
            if e:
                b = max(e, key=e.get)
                if e[b] > 0.18:
                    tot[b] = tot.get(b, 0) + z
        real = [f for f in tot if tot[f] > 0.2 * max(tot.values())][:3]
        if not real or sum(tot.values()) < 0.25 * sum(size):
            return ['Other'] * len(notes)
        return [max(real, key=lambda f: e.get(f, 0)) for e in ev]
    return label


def take_apart(mix, L, tell=lambda *_: None):
    """L: what layers.split returned. Returns the list of sounds."""
    out = []
    loud = power(mix) + 1e-12
    heard = lambda x, floor=-36: x is not None and db(power(x) / loud) > floor
    if L['parts'] and heard(L['drums'], -38):
        tell(0.02, 'Matching up every drum hit')
        C, _ = hits.extract(L['drums'], L['parts'], mix - L['drums'])
        out += C
    if heard(L['bass'], -34):
        tell(0.40, 'Separating the bass notes')
        out += notes.extract(L['bass'], mix - L['bass'], lambda ns: ['Bass'] * len(ns), lo=23, hi=67, one=True)
    rest = L['rest']
    if heard(rest):
        tell(0.50, 'Separating the notes of the instruments')
        C, left = notes.extract(rest, mix - rest, _labeller(L['families'], rest, L['scale']), leftover=True)
        out += C
        if db(power(left) / (power(rest) + 1e-12)) > -13 and heard(left, -30):
            tell(0.75, 'Searching what is left for effects and noises')
            F, _ = hits.extract(left, {'fx': left}, mix - left, rounds=2)
            out += sorted([c for c in F if c['own'] > 0.3 and c['left'] < 0.4], key=lambda c: -c['e'] * (c['g'] ** 2).sum())[:16]
    for key in ('lead', 'back'):
        if heard(L[key], -32):
            tell(0.82, 'Cutting the vocals into phrases')
            out += phrases.extract(L[key], mix - L[key], key)
    return out


# ---------------------------------------------------------------- checking: does it add up to the song again?

def rebuild(sounds, n, only=None):
    y = np.zeros((2, n), 'f4')
    for c in sounds:
        if only is not None and c['layer'] not in only:
            continue
        for k, (t, g) in enumerate(zip(c['t'], c['g'])):
            s = c['s']
            hold = None if c.get('dur') is None else (c['dur'][k] * SR + 60)
            m = s.shape[1] if hold is None else min(s.shape[1], int(hold + 0.35 * SR))
            a, b = max(0, int(t)), min(n, int(t) + m)
            if b > a:
                p = s[:, a - int(t):b - int(t)] * g
                if hold is not None and hold < m:
                    p = p * gate(m, hold, 0.06)[a - int(t):b - int(t)]
                y[:, a:b] += p
    return y


def _bands(x):
    return melbank(2048, 48) @ (np.abs(stft(x, 2048, 1024)) ** 2).sum(0)


def explained(x, y):
    """share of what is heard in x that is also there in y (0-1), judged by loudness per band and moment"""
    a, b = _bands(x) ** 0.3, _bands(y) ** 0.3
    return float(np.minimum(a, b).sum() / (np.maximum(a, b).sum() + 1e-9))


def judge(c, source, mix):
    """compares one sound with the places in the song where it plays. match: how alike they are, alone: how much
    of what is heard at its own pitches is this sound"""
    B = melbank(1024, 40)
    o = np.argsort(-c['g'])[:14]
    L = min(c['L'], int(0.8 * SR))
    s = B @ (np.abs(stft(c['s'][:, :L], 1024, 256)) ** 2).sum(0)
    w = s ** 0.3
    w[s < s.max() * 1e-5] = 0
    m, a = [], []
    for k in o:
        g = c['g'][k] ** 2 + 1e-9
        d = c['dur'][k] if c.get('dur') is not None else 9
        T = max(2, min(s.shape[1], int(d * SR / 256) + 2))
        P = B @ (np.abs(stft(cut(source, int(c['t'][k]), L), 1024, 256)) ** 2).sum(0) / g
        Q = B @ (np.abs(stft(cut(mix, int(c['t'][k]), L), 1024, 256)) ** 2).sum(0) / g
        p, q = P ** 0.3, s ** 0.3
        r = (np.minimum(p, q) / (np.maximum(p, q) + 1e-9))[:, :T]
        m.append(float((r * w[:, :T]).sum() / (w[:, :T].sum() + 1e-9)))
        a.append(float((np.minimum(s / (Q + 1e-12), 1)[:, :T] * w[:, :T]).sum() / (w[:, :T].sum() + 1e-9)))
    return float(np.mean(m)), float(np.mean(a))


def features(c):
    return np.array([1.0, np.clip(-db(c['left']), 0, 30) / 10, c['exact'], np.log2(1 + min(len(c['t']), 32)) / 5, c.get('clear', 1.0),
                     c['match'], c['alone'], 1.0 if c['layer'] == 'Drums' else 0.0])


# fitted on two test songs built from 90 known sounds: predicts how far everything foreign lies below the sound, in dB.
# Fitted on one song and checked on the other, it is typically 3 to 5 dB off.
FIT = np.array([-11.49, 6.28, 5.45, 0.0, 0.0, 3.48, 7.62, 0.0])


def guess(c):
    f = features(c)
    if len(c['t']) == 1 and c['layer'] in ('Vocals', 'Backing vocals', 'Effects'):
        f[2] = 0.75                                         # sung once: there is nothing to compare it with
    return float(f @ FIT)


def clean_score(c):
    """0-100: how much of the sound is really that sound"""
    return int(np.clip(round((guess(c) + 6) / 22 * 100), 1, 99))


# ---------------------------------------------------------------- names, chords, tempo

def finish(sounds, L, mix, tell=lambda *_: None):
    """puts every sound in its layer, scores it, names it, and drops what nobody could hear"""
    src = {'Drums': L['drums'], 'Bass': L['bass'], 'Vocals': L['lead'], 'Backing vocals': L['back']}
    good = []
    for c in sounds:
        c['layer'] = LAYER_OF.get(c['part'], c['part'])
        c['t'] = np.asarray(c['t'], int)
        c['g'] = np.asarray(c['g'], 'f4')
        c['share'] = float((c['g'] ** 2).sum() * c['e'])
        if c['s'].shape[1] < 200 or not np.isfinite(c['s']).all() or c['e'] <= 0:
            continue
        good.append(c)
    if not good:
        return []
    by = {}
    for c in good:
        by[c['layer']] = by.get(c['layer'], 0) + c['share']
    whole = float((mix ** 2).sum())
    good = [c for c in good if db(c['share'] / by[c['layer']]) > -34 and db(c['share'] / whole) > -62]
    for c in good:
        c['match'], c['alone'] = judge(c, src.get(c['layer'], L['rest']), mix)
    # what scores below this was, on songs with known sounds, nearly always not a sound at all but a smear of others
    good = [c for c in good if c['layer'] in ('Vocals', 'Backing vocals') or (guess(c) > (-4 if c['layer'] in ('Drums', 'Effects') else -6) and c['match'] > (0.5 if c['part'] == 'fx' else 0.3))]
    if not good:
        return []
    for c in good:
        c['clean'] = clean_score(c)
        c['level'] = float(np.abs(c['s']).max())
    _name(good)
    good.sort(key=lambda c: (ORDER.index(c['layer']), -c['share']))
    for i, c in enumerate(good):
        c['id'] = i
    return good


def _name(C):
    first = lambda c: int(np.min(c['t']))
    count = {}

    def nth(base, only=False):
        count[base] = count.get(base, 0) + 1
        return base if only else f'{base} {count[base]}'
    parts = {}
    for c in sorted(C, key=lambda c: -c['share']):
        parts.setdefault(c['part'], []).append(c)
    for part, cs in parts.items():
        one = len(cs) == 1
        if part in ('kick', 'snare', 'ride', 'crash', 'perc'):
            for c in cs:
                c['name'] = nth({'perc': 'Percussion'}.get(part, part.capitalize()), one)
        elif part == 'hats':
            for c in cs:
                e = envelope(c['s'], 8)
                long = np.where(e > e.max() * 0.06)[0][-1] / SR > 0.24
                c['name'] = nth('Open hat' if long else 'Closed hat')
        elif part == 'toms':
            f = lambda c: float((np.abs(np.fft.rfft(c['s'].sum(0), 65536)) ** 2 * (np.arange(32769) < 900)).argmax())
            for c in sorted(cs, key=f):
                c['name'] = nth('Tom', one)
        elif part in ('lead', 'back', 'fx'):
            for c in sorted(cs, key=first):
                c['name'] = nth({'lead': 'Vocal', 'back': 'Backing', 'fx': 'Effect'}[part])
        else:
            pitch = {}
            for c in sorted(cs, key=lambda c: (c['pitch'], -c['share'])):
                pitch[c['pitch']] = pitch.get(c['pitch'], 0) + 1
                k = pitch[c['pitch']]
                c['name'] = f"{part if part != 'Other' else 'Note'} {notes.name_of(c['pitch'])}" + (f' ({k})' if k > 1 else '')


def tempo(mix, sounds):
    """beats per minute and where the first beat falls (or None when there is no steady beat)"""
    on = np.zeros(int(mix.shape[1] / 441) + 2)              # 10 ms steps
    for c in sounds:
        w = {'kick': 1.0, 'snare': 1.0}.get(c['part'], 0.35 if c['layer'] == 'Drums' else 0.25 if c['layer'] in ('Bass', 'Guitar', 'Keys') else 0.05)
        for t, g in zip(c['t'], c['g']):
            on[min(len(on) - 1, max(0, int(t / 441)))] += w * min(float(g), 1)
    if on.sum() < 6:
        return None
    on = np.convolve(on, [.25, .7, 1, .7, .25], 'same')
    best = (0, 0, 0)
    T = np.arange(len(on))
    for bpm in np.arange(68, 176, 0.25):
        p = 6000.0 / bpm
        z = (on * np.exp(-2j * np.pi * T / p)).sum() + 0.5 * (on * np.exp(-4j * np.pi * T / p)).sum()
        s = np.abs((on * np.exp(-2j * np.pi * T / p)).sum()) * np.exp(-0.5 * (np.log2(bpm / 112) / 0.55) ** 2)
        if s > best[0]:
            best = (s, bpm, (-np.angle((on * np.exp(-2j * np.pi * T / p)).sum()) / (2 * np.pi)) % 1 * p)
    s, bpm, ph = best
    for step in (0.05, 0.01):                               # sharpen
        for b in np.arange(bpm - step * 6, bpm + step * 6.5, step):
            z = np.abs((on * np.exp(-2j * np.pi * T / (6000.0 / b))).sum())
            if z > np.abs((on * np.exp(-2j * np.pi * T / (6000.0 / bpm))).sum()):
                bpm = b
    p = 6000.0 / bpm
    z = (on * np.exp(-2j * np.pi * T / p)).sum()
    sure = float(np.abs(z) / on.sum())
    if sure < 0.12:
        return None
    ph = (np.angle(z) / (-2 * np.pi)) % 1 * p
    ph = (np.angle(z.conjugate()) / (2 * np.pi)) % 1 * p
    return dict(bpm=round(float(bpm), 2), first=round(float(ph) / 100, 4), sure=round(sure, 2))


def chords(sounds):
    """Notes of an instrument that keep starting together. Each becomes a pad of its own that plays them all."""
    out = []
    for layer in ORDER:
        S = [c for c in sounds if c['layer'] == layer and c.get('pitch') is not None]
        if layer == 'Bass' or len(S) < 3:
            continue
        ev = sorted((int(t), k, c['id']) for c in S for k, t in enumerate(c['t']))
        groups, cur = [], []
        for e in ev:
            if cur and e[0] - cur[0][0] > 0.055 * SR:
                groups.append(cur)
                cur = []
            if e[2] not in [q[2] for q in cur]:
                cur.append(e)
        groups.append(cur)
        big = [g for g in groups if len(g) > 1]
        if sum(len(g) for g in big) < 0.4 * len(ev) or len(big) < 3:
            continue
        sets = [frozenset(q[2] for q in g) for g in big]
        pop = {}
        for s in sets:
            pop[s] = pop.get(s, 0) + 1
        kinds = []
        for s in sorted(pop, key=lambda s: (-pop[s], -len(s))):  # nearly the same chord counts as the same chord
            if not any(len(s & k) / len(s | k) >= 0.6 for k in kinds):
                kinds.append(s)
        byid = {c['id']: c for c in S}
        found = {}
        for g, s in zip(big, sets):
            k = max(kinds, key=lambda k: len(s & k) / len(s | k))
            found.setdefault(k, []).append(g)
        for k, gs in found.items():
            lv = {i: [] for i in k}
            off = {i: [] for i in k}
            t, g, d = [], [], []
            for q in gs:
                t0 = q[0][0]
                p = np.sqrt(sum(float(byid[i]['g'][j]) ** 2 * byid[i]['e'] for _, j, i in q))
                t.append(t0)
                g.append(p)
                d.append(max(float(byid[i]['dur'][j]) for _, j, i in q))
                for u, j, i in q:
                    if i in lv:
                        lv[i].append(float(byid[i]['g'][j]) / p)
                        off[i].append(u - t0)
            top = max(g)
            tones = [(i, float(np.median(lv[i])) * top, int(np.median(off[i]))) for i in sorted(k) if lv[i]]
            out.append(dict(layer=layer, tones=tones, t=np.array(t), g=np.array(g, 'f4') / top, dur=np.array(d),
                            covers=[(i, j) for q in gs for _, j, i in q], each=[[(i, j) for _, j, i in q] for q in gs],
                            share=sum(byid[i]['share'] for i in k)))
    name = {}
    for c in sorted(out, key=lambda c: int(c['t'].min())):
        p = [sounds[i]['pitch'] for i, _, _ in c['tones']]
        c['name'] = f"{c['layer'] if c['layer'] != 'Other' else 'Chord'} {_chord(p)}"
        name[c['name']] = name.get(c['name'], 0) + 1
        if name[c['name']] > 1:
            c['name'] += f" ({name[c['name']]})"
    return out


def whole_chords(chs, sounds, L, mix, most=14):
    """Gives every chord a sound of its own, taken from the song in one piece. Inside a chord it does not matter which
    note an overtone belongs to, so this comes out cleaner than adding up its notes. From every place where the chord is
    played, everything else that was found in that layer is taken away first; then the repeats are combined."""
    rest = L['rest']
    tonal = [c for c in sounds if c.get('pitch') is not None and c['layer'] != 'Bass']
    ev = [(int(t), c, j) for c in tonal for j, t in enumerate(c['t'])]
    for c in chs:
        longest = int((min(4.0, float(np.percentile(c['dur'], 95))) + 0.35) * SR)
        o = np.argsort(-(c['g'] * np.minimum(1, c['dur'] * SR / longest) ** 0.5))[:most]
        Y, E, R = [], [], []
        for k in o:
            a = int(c['t'][k]) - 60
            mine = set(c['each'][k])
            other = np.zeros((2, longest + 60), 'f4')
            for t, s, j in ev:
                if t < a + longest and t + s['L'] > a and (s['id'], j) not in mine:
                    one = dict(s, t=np.array([t - a]), g=s['g'][j:j + 1], dur=s['dur'][j:j + 1])
                    other += rebuild([one], longest + 60)
            Y.append(cut(rest, a, longest + 60) - other)
            E.append(other)
            R.append(cut(mix, a, longest + 60) - cut(rest, a, longest + 60))
        Y, E, R = np.stack(Y), np.stack(E), np.stack(R)
        g = np.clip(c['g'][o], 0.05, 1.5)
        m = min(int(0.2 * SR), longest)
        shift = np.zeros(len(o), int)
        if len(o) > 1:
            ref = Y[0, :, :m]
            for reach in (900, 300):
                sh, rho = align(Y[..., :m], ref, reach)
                for i in range(len(o)):
                    if rho[i] > 0.5 and sh[i]:
                        Y[i], E[i], R[i] = [cut(q[i], int(sh[i]), q.shape[-1]) for q in (Y, E, R)]
                        shift[i] += int(sh[i])
                w = np.maximum(rho, 0.05) ** 4 * g
                ref = (Y[..., :m] * w[:, None, None]).sum(0) / (w * g).sum()
            _, rho = align(Y[..., :m], ref, 40)
            lv = np.clip((Y[..., :m] * ref).sum((1, 2)) / ((ref ** 2).sum() + 1e-12), 0.05, 2)
            g = np.where(rho > 0.7, lv, g)
        else:
            rho = np.ones(1)
        gg = (g ** 2)[:, None, None]
        P = spread(Y)
        own = (P / gg).mean(0, keepdims=True)
        t = np.arange(own.shape[-1]) * H
        held = t[None] < (c['dur'][o] * SR)[:, None] + 0.03 * SR
        err = (0.15 * spread(E) + 0.004 * spread(R)) / gg + 0.02 * own + 1e-7 * own.max() + np.where(held[:, None], 0, 30.0) * own
        S, e, left, exact = combine([Source(Y / g[:, None, None], err)], played=float(np.median(rho)) < 0.6)
        if len(o) >= 3:
            S = capped(S, ceiling(P / gg, held & (g > 0.25)[:, None], notes.LOW))
        s = istft(bridged(S), longest + 60, N, H)
        L2 = max(int(0.12 * SR), useful_length(s, -46, 4.35))
        old = c['t']
        c['t'] = np.asarray(old) - 60
        c['t'][o] += shift
        c.update(s=fades(s[:, :L2], 0.0015, min(0.05, L2 / SR / 4)), L=L2, left=left, exact=exact, clear=1.0, part=c['layer'])
        c['match'], c['alone'] = judge(c, rest, mix)
        # a pair of notes that both came out clean by themselves is better off added up
        w = np.array([b ** 2 * sounds[a]['e'] for a, b, _ in c['tones']])
        alone = -db((w * 10 ** (-np.array([guess(sounds[a]) for a, _, _ in c['tones']]) / 10)).sum() / w.sum())
        if alone > guess(c) + 1:
            z = min(p for _, _, p in c['tones'])
            y = np.zeros((2, max(sounds[a]['L'] + p - z for a, _, p in c['tones'])), 'f4')
            for a, b, p in c['tones']:
                y[:, p - z:p - z + sounds[a]['L']] += sounds[a]['s'][:, :sounds[a]['L']] * b
            c.update(s=y, L=y.shape[1], t=np.asarray(old) + z, clean=int(np.clip(round((alone + 6) / 22 * 100), 1, 99)), pieces=True)
        else:
            c.update(clean=clean_score(c), pieces=False)
        c['e'] = float((c['s'] ** 2).sum())
    return chs


SHAPES = {(0, 4, 7): '', (0, 3, 7): 'm', (0, 4, 7, 11): 'maj7', (0, 3, 7, 10): 'm7', (0, 4, 7, 10): '7', (0, 3, 6): 'dim', (0, 4, 8): 'aug',
          (0, 5, 7): 'sus4', (0, 2, 7): 'sus2', (0, 4, 7, 9): '6', (0, 3, 7, 9): 'm6', (0, 2, 4, 7): 'add9', (0, 2, 3, 7): 'madd9',
          (0, 3, 6, 10): 'm7b5', (0, 7): '5', (0, 4): '3rd', (0, 3): 'm3rd'}


def _chord(p):
    pc = sorted({q % 12 for q in p})
    if len(pc) == 1:
        return notes.NAMES[pc[0]] + ' octave'
    for root in [min(p) % 12] + pc:
        s = tuple(sorted((q - root) % 12 for q in pc))
        if s in SHAPES:
            return notes.NAMES[root] + SHAPES[s]
    return '+'.join(notes.NAMES[q % 12] for q in sorted(p)[:4])


# ---------------------------------------------------------------- the library

def compare(sounds, lib, tell=lambda f: None):
    """finds the closest clean sound for everything except voices, tunes it to fit, and decides which version to use"""
    from .library import likeness, repair, tune
    out, tones = {}, {}
    todo = [c for c in sounds if c['layer'] not in ('Vocals', 'Backing vocals')]
    pitched = {}
    for c in todo:
        if c.get('pitch') is not None:
            pitched.setdefault(c['layer'], []).append(c)
    for l, S in pitched.items():
        r = lib.match_layer(S)
        if r:
            tones[l] = dict(name=r[0][2], like=likeness(r[1]), tone=r[0])
    for k, c in enumerate(todo):
        tell(k / len(todo))
        if c.get('pitch') is not None:
            if c['layer'] not in tones:
                continue
            tone = tones[c['layer']]['tone']
            y = lib.note(tone, c)
            name, like = tone[2], tones[c['layer']]['like']
        else:
            r = lib.match_hit(c)
            if r is None:
                continue
            name, like, y = r[1], likeness(r[0]), r[2]
        z = tune(y, c)
        v = dict(library=(z, dict(name=name, like=like)), use='song')
        if c.get('err') is not None and c['clean'] < 75:
            fixed, kept = repair(c, z)
            v['repaired'] = (fixed, dict(name=name, like=like, kept=round(100 * kept)))
            # on songs with known sounds this is where the repaired version came out closer to the real thing
            if (c['clean'] < 56 and like >= 35) if c.get('pitch') is not None else (c['clean'] < 38 and like >= 55):
                v['use'] = 'repaired'
        out[c['id']] = v
    for t in tones.values():
        t.pop('tone')
    return out, tones
