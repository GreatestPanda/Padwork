"""The whole journey from the layers of a song to its pads.

Every layer is cut where something new begins: at every drum hit, every stroke of an instrument, every line that is sung.
Pieces that are the same sound share a pad. Nothing is imitated: the pieces are the recording itself, and together they
are the whole song again."""
import traceback
import numpy as np
from scipy.ndimage import uniform_filter1d
from . import cutup, hits, notes, phrases, strokes, words
from .dsp import SR, db, envelope, loudness, melbank, power, stft
from .repeats import cut

VERSION = 2
HIDDEN = {'Drums': .05, 'Vocals': .05, 'Backing vocals': .05}   # below this share of what is heard at its pitches and moments, nobody hears a sound
KIT = ('kick', 'snare', 'toms', 'hats', 'ride', 'crash', 'perc')
COLOUR = {'kick': (1, .05, .02), 'snare': (1, .30, 0), 'toms': (1, .08, .28), 'hats': (1, .78, 0), 'ride': (.75, .95, .05),
          'crash': (.95, .9, .35), 'perc': (.85, .45, .1), 'Bass': (.02, .12, 1), 'Guitar': (.05, 1, .10), 'Keys': (0, .85, .95),
          'Synth': (.50, .05, 1), 'Strings': (.25, .45, 1), 'Wind': (.1, .9, .5), 'Bells': (.6, 1, .9), 'Other': (.35, .75, .75),
          'Vocals': (1, .05, .75), 'Backing vocals': (.65, .15, .55), 'Effects': (.8, .8, .8)}
ORDER = ['Drums', 'Bass', 'Guitar', 'Keys', 'Synth', 'Strings', 'Wind', 'Bells', 'Other', 'Vocals', 'Backing vocals', 'Effects']



# ---------------------------------------------------------------- finding the sounds

def _drums(L):
    """every drum: which hits are the same drum, and in which parts of the kit it is heard"""
    return [dict(layer='Drums', part=c['part'], t=c['t'], where=c['where'], same=c['same']) for c in hits.find(L['drums'], L['parts'])] if L['parts'] else []


def _played(x, layer):
    """a layer with an instrument: its strokes, sorted by what is played"""
    t, _ = strokes.find(x)
    t = np.sort(np.concatenate([t, strokes.openings(x, t)])).astype(int)
    if not len(t):
        return []
    end = np.append(t[1:], x.shape[1])
    keys = notes.heard(x)
    out = []
    tone = strokes.tones(x, t, end) if layer == 'Bass' else None
    G = strokes.alike(strokes.pictures(x, t, end, layer == 'Bass'), tone)
    longer = [g for g in G if len(g) > 1 or end[g[0]] - t[g[0]] > .13 * SR]
    for g in longer or G:                                   # a flick that comes only once stays with the stroke before it
        K = np.mean([keys[int((t[i] / SR + .03) / notes.FRAME):max(int((t[i] / SR + .03) / notes.FRAME) + 3, int(min(end[i] / SR, t[i] / SR + .35) / notes.FRAME))].mean(0)
                     if int((t[i] / SR + .03) / notes.FRAME) < len(keys) else np.zeros(88) for i in g], 0)
        known = tone is not None and np.isfinite(tone[g]).mean() >= .5
        out.append(dict(layer=layer, part=layer, t=t[g], keys=[int(round(float(np.nanmedian(tone[g]))))] if known else _keys(K, layer == 'Bass')))
    return out


def _keys(K, one):
    """which piano keys (MIDI numbers) a stroke consists of, from how surely each is heard"""
    top = K.max()
    if top < .12:
        return []
    k = [p for p in range(88) if K[p] >= max(.12, .42 * top) and K[p] >= K[max(0, p - 1)] and K[p] >= K[min(87, p + 1)]]
    if one:                                                 # a bass plays one note, and the lower octave is the real one
        k = [q for q in k if K[q] > .5 * top][:1]
    return [p + 21 for p in k]


def _single_notes(x, layer):
    """the same layer once more, note by note. Only offered where the notes explain most of what is heard."""
    N, total, model, known = notes.single(x)
    if known < .6:
        return []
    by = {}
    for k, q in enumerate(N):
        by.setdefault(q[2], []).append(k)
    return [dict(layer=layer, part=layer, fine=1, t=np.array([int(N[k][0] * SR) for k in ks]), k=ks, keys=[p], of=(total, model)) for p, ks in by.items()]


def _plain(w):
    return ''.join(q for q in w.lower() if q.isalnum() or q == "'").strip("'")


def _voice(x, mix, layer, part, reader, tell):
    """a voice, line by line, and word by word if the words can be read"""
    P = phrases.pieces(x, mix)
    if not P:
        return []
    W = []
    if reader is not None:
        try:
            W = [w for w in words.read(x, P, reader(), tell) if _plain(w[0])]
        except Exception:                                   # without its words the line is still a line
            traceback.print_exc()
    unsure = bool(W) and np.median([w[3] for w in W]) < .6  # a language the reader does not know, or no words at all
    W = [w for w in W if w[3] > (.8 if unsure else .35)]
    S = phrases.word_starts(x, W)
    P = phrases.between_words(P, S)
    of = {i: [] for i in range(len(P))}
    for w in W:
        m = int((w[1] + w[2]) / 2 * SR)
        of[min(of, key=lambda i: max(P[i][0] - m, m - P[i][1], 0))].append(w)
    text = {i: ' '.join(w[0] for w in v).strip(' ,;:-.') if v and np.mean([w[3] for w in v]) > .5 else '' for i, v in of.items()}
    out = [dict(layer=layer, part=part, t=np.array([P[i][0] for i in g]), end=np.array([P[i][1] + int(.25 * SR) for i in g]), text=max((text[i] for i in g), key=len)) for g in phrases.same_lines(x, P, text)]
    if len(W) > 3:
        by = {}
        for w in S:
            by.setdefault(_plain(w[0]), []).append(w)
        out += [dict(layer=layer, part=part, fine=1, t=np.array([w[1] for w in v]), text=max((w[0].strip(' ,;:-.?!') for w in v), key=len)) for v in by.values()]
    return out


def take_apart(mix, L, tell=lambda *_: None, reader=None):
    """L: what layers.split returned. reader: gives a words.Reader when it is needed, or None. Returns the list of sounds, each
    with the places it plays at (samples). A layer can come twice: as chords or lines, and finer, as notes or words (fine=1)."""
    loud = power(mix) + 1e-12
    heard = lambda x, floor: x is not None and db(power(x) / loud) > floor
    # a voice that says two words in the whole song is next to nothing on average, so its loudest moment counts
    speaks = lambda x: x is not None and db(uniform_filter1d((x.astype('f8') ** 2).mean(0), int(.3 * SR))[::1024].max() / loud) > -28
    out = []
    if heard(L['drums'], -42):
        tell(0.02, 'Finding every drum hit')
        out += _drums(L)
    todo = ([('Bass', L['bass'])] if heard(L['bass'], -40) else []) + [(f, x) for f, x in L['families'].items() if heard(x, -44)]
    for k, (f, x) in enumerate(todo):
        tell(0.45 + 0.3 * k / len(todo), f'Finding every {"bass note" if f == "Bass" else "stroke of the " + f.lower()}')
        S = _played(x, f)
        out += S
        if f != 'Bass' and S:
            out += _single_notes(x, f)
    for key, layer in (('lead', 'Vocals'), ('back', 'Backing vocals')):
        if speaks(L[key]):
            tell(0.76, 'Reading the lyrics' if reader is not None else 'Cutting the vocals into lines')
            out += _voice(L[key], mix, layer, key, reader, lambda f: tell(0.76 + .2 * f, 'Reading the lyrics'))
    return out


# ---------------------------------------------------------------- cutting

def source(L, layer):
    return {'Drums': L['drums'], 'Bass': L['bass'], 'Vocals': L['lead'], 'Backing vocals': L['back']}.get(layer, L['families'].get(layer))


def cut_up(L, sounds, hearing):
    """gives every place of every sound its own piece of the song: (begin, audio), or None where nothing is heard"""
    by = {}
    for i, c in enumerate(sounds):
        c['cut'] = [None] * len(c['t'])
        by.setdefault((c['layer'], c.get('fine', 0)), []).append(i)
    for (layer, fine), I in by.items():
        ev = lambda i: [(int(t), (i, j)) for j, t in enumerate(sounds[i]['t'])]
        if layer == 'Drums':                                # every part of the kit is cut at the hits that are heard in it
            stems, rest = [], 0
            for p, x in L['parts'].items():
                E = [(t, (i, j)) for i in I for t, j in sounds[i]['where'].get(p, [])]
                if E:
                    stems.append((x, E))
                else:
                    rest = rest + x                         # bleed without a hit of its own goes along with whatever is played
            if not isinstance(rest, int):
                stems.append((rest, [e for i in I for e in ev(i)]))
            got = cutup.in_time(stems, hearing, 88, hits.LEAD)
        elif fine and 'of' in sounds[I[0]]:
            total, model = sounds[I[0]]['of']
            got = cutup.in_pitch(source(L, layer), total, model, [(k, (i, j), t) for i in I for (t, (i, j)), k in zip(ev(i), sounds[i]['k'])], hearing)
        else:
            E = [(t, k) if sounds[k[0]].get('end') is None else (t, k, int(sounds[k[0]]['end'][k[1]])) for i in I for t, k in ev(i)]
            got = cutup.in_time([(source(L, layer), E)], hearing, 264, 220)
        for (i, j), p in got.items():
            sounds[i]['cut'][j] = p
    return sounds


def _loudness(y, ms=25):
    return float(envelope(y[:, :int(.5 * SR)], ms).max()) if y.shape[1] > 64 else 0.0


def finish(sounds, L, mix, tell=lambda *_: None):
    """cuts the song up, drops places where nothing can be heard, and finds out about every sound what the pads need to know"""
    sounds = _worth_a_pad([c for c in sounds if len(c['t'])], L, float(np.abs(mix).max()) * 10 ** (cutup.FLOOR / 20) + 1e-9)
    hearing = cutup.Hearing(mix)
    cut_up(L, sounds, hearing)
    seen = [_stands_out(c, mix) > HIDDEN.get(c['layer'], .09) for c in sounds]
    if not all(seen):                                       # what the rest of the song drowns out needs no pad either
        again = {(c['layer'], c.get('fine', 0)) for c, ok in zip(sounds, seen) if not ok}
        sounds = [c for c, ok in zip(sounds, seen) if ok]
        cut_up(L, [c for c in sounds if (c['layer'], c.get('fine', 0)) in again], hearing)
    out = []
    for c in sounds:
        keep = [j for j, p in enumerate(c['cut']) if p is not None]
        if not keep:
            continue
        o = np.array(keep)[np.argsort(np.asarray(c['t'])[keep])]
        c['t'], c['cut'] = np.asarray(c['t'], int)[o], [c['cut'][j] for j in o]
        lv = np.array([_loudness(p[1]) for p in c['cut']])
        c['ref'] = float(np.percentile(lv, 90)) + 1e-9
        c['g'] = np.clip(lv / c['ref'], .02, 1.5).astype('f4')
        c['dur'] = np.array([(p[0] + p[1].shape[1] - t) / SR for p, t in zip(c['cut'], c['t'])], 'f4')
        c['share'] = float(sum((p[1] ** 2).sum() for p in c['cut']))
        out.append(c)
    for c in out:
        _sample(c, source(L, c['layer']), mix)
    _name(out)
    out.sort(key=lambda c: (c.get('fine', 0), ORDER.index(c['layer']), -c['share']))
    for i, c in enumerate(out):
        c['id'] = i
    return out


def _worth_a_pad(sounds, L, floor):
    """what is so faint that nobody could play it does not get a pad; its moments go to the piece before"""
    out = []
    for layer, fine in {(c['layer'], c.get('fine', 0)) for c in sounds}:
        S = [c for c in sounds if c['layer'] == layer and c.get('fine', 0) == fine]
        x = source(L, layer)
        e = envelope(x, 25)
        lv = [np.array([e[int(t):int(t) + int(.3 * SR)].max(initial=0) for t in c['t']]) for c in S]
        top = max(float(v.max()) for v in lv)
        for c, v in zip(S, lv):
            ok = (v > top * 10 ** (-(46 if layer == 'Drums' else 40) / 20)) & (v > 2 * floor)
            if ok.any():
                c['t'] = np.asarray(c['t'])[ok]
                if 'k' in c:
                    c['k'] = [k for k, z in zip(c['k'], ok) if z]
                if 'end' in c:
                    c['end'] = c['end'][ok]
                if 'where' in c:
                    new = {int(j): i for i, j in enumerate(np.flatnonzero(ok))}
                    c['where'] = {p: [(t, new[j]) for t, j in v if j in new] for p, v in c['where'].items()}
                out.append(c)
    return out


# ---------------------------------------------------------------- one sound for every pad

def _alone(y, begin, mix):
    """how much of what is heard in the song at this sound's own pitches and moments is this sound (0-1)"""
    m = min(y.shape[1], int(.6 * SR))
    if m < 600:
        return 0.0
    B = melbank(1024, 40)
    P = lambda z: B @ (np.abs(stft(z, 1024, 256)) ** 2).sum(0)
    s, q = P(y[:, :m]), P(cut(mix, begin, m))
    w = s ** .5
    w[s < s.max() * 1e-5] = 0
    return float((np.minimum(s / (q + 1e-12), 1) * w).sum() / (w.sum() + 1e-9))


def _stands_out(c, mix):
    """the same for a whole sound: the average of the three places where it is heard best"""
    o = [q for q in c['cut'] if q is not None]
    o = sorted(o, key=lambda q: -float((q[1][:, :int(.6 * SR)] ** 2).sum()))[:12]
    return float(np.mean(sorted(_alone(y, a, mix) for a, y in o)[-3:])) if o else 0.0


def _sample(c, x, mix):
    """the piece that a pad plays when it is pressed on its own: the one that stands out most from everything else and
    rings longest. Drum samples that repeat exactly are combined instead, which removes what leaked into single hits."""
    n = len(c['cut'])
    o = np.argsort(-np.array([p[1].shape[1] for p in c['cut']]) * np.minimum(c['g'], 1))[:12]
    best, clean = None, []
    for j in o:
        a, y = c['cut'][j]
        at = max(0, c['t'][j] - a)
        before = _loudness(cut(x, c['t'][j] - 2600, 2200), 20) / (_loudness(y[:, at:]) + 1e-9)
        al = _alone(y, a, mix)
        ring = min(1.0, (y.shape[1] - at) / SR / (0.35 if c['layer'] == 'Drums' else 1.2)) if c['layer'] not in ('Vocals', 'Backing vocals') else 1.0
        clean.append(al)
        v = (al + .15) * ring ** .5 * min(1.0, float(c['g'][j])) ** .5 / (1 + before)
        if best is None or v > best[0]:
            best = (v, j, al)
    _, j, al = best
    a, y = c['cut'][j]
    at = max(0, int(c['t'][j]) - a - 90)
    s = y[:, at:].copy()
    k = min(90, s.shape[1] // 4)
    s[:, :k] *= cutup.ramp(k)
    tail = min(int((.03 if c['layer'] == 'Drums' else .09) * SR), s.shape[1] // 3)
    s[:, -tail:] *= cutup.ramp(tail)[::-1]
    if c['layer'] == 'Drums' and n >= 4 and c.get('same', 0) > .7:
        m = hits.clean_copy(c['cut'], c['t'])
        if m is not None:
            m = m[:, :max(1000, cutup.sounding(m))]
            m[:, -400:] *= cutup.ramp(400)[::-1]
            s = m * (_loudness(s) / (_loudness(m) + 1e-9))
    c['s'] = s[:, :int(8 * SR)]
    c['L'] = c['s'].shape[1]
    c['alone'] = float(np.mean(sorted(clean)[-3:]))
    c['clean'] = int(np.clip(round(100 * c['alone']), 1, 99))


# ---------------------------------------------------------------- names

def _name(C):
    first = lambda c: int(np.min(c['t']))
    count = {}

    def nth(base, only=False):
        count[base] = count.get(base, 0) + 1
        return base if only else f'{base} {count[base]}'
    parts = {}
    for c in sorted(C, key=lambda c: -c['share']):
        parts.setdefault((c['part'], c.get('fine', 0)), []).append(c)
    for (part, fine), cs in parts.items():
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
        elif part in ('lead', 'back'):
            for c in sorted(cs, key=first):
                c['name'] = c.get('text') or nth({'lead': 'Voice', 'back': 'Backing'}[part])
        else:
            seen = {}
            for c in cs:
                k = c.get('keys') or []
                c['pitch'] = k[0] if len(k) == 1 else None
                base = notes.name_of(k[0]) if len(k) == 1 else _chord(k) if k else 'Sound'
                seen[base] = seen.get(base, 0) + 1
                c['name'] = f'{part} {base}' + (f' ({seen[base]})' if seen[base] > 1 else '')


SHAPES = {(0, 4, 7): '', (0, 3, 7): 'm', (0, 4, 7, 11): 'maj7', (0, 3, 7, 10): 'm7', (0, 4, 7, 10): '7', (0, 3, 6): 'dim', (0, 4, 8): 'aug',
          (0, 5, 7): 'sus4', (0, 2, 7): 'sus2', (0, 4, 7, 9): '6', (0, 3, 7, 9): 'm6', (0, 2, 4, 7): 'add9', (0, 2, 3, 7): 'madd9',
          (0, 3, 6, 10): 'm7b5', (0, 7): '5', (0, 4): '3rd', (0, 3): 'm3rd'}


def _chord(p):
    """the name of a chord from the piano keys that are heard: the shape that explains them best"""
    pc = sorted({q % 12 for q in p})
    if len(pc) == 1:
        return notes.NAMES[pc[0]] + (' octave' if len(p) > 1 else '')
    low, best = min(p) % 12, None
    for root in pc:
        for s, name in SHAPES.items():
            have = {(q - root) % 12 for q in pc}
            v = len(have & set(s)) - .8 * len(have - set(s)) - .55 * len(set(s) - have) + (.4 if root == low else 0) - .02 * len(s)
            if best is None or v > best[0]:
                best = (v, notes.NAMES[root] + name)
    return best[1]


# ---------------------------------------------------------------- does it add up to the song again?

def pack(sounds, mix):
    """puts the pieces of every layer into one long recording, and finds out what of the song no piece contains.
    Every sound gets 'at': where each of its pieces begins in the song, where it is in the recording, and how long it is."""
    pools = {}
    for c in sounds:
        p = pools.setdefault((c['layer'], c.get('fine', 0)), cutup.Pool())
        c['at'] = [(int(a), p.add(y), y.shape[1]) for a, y in c['cut']]
    for p in pools.values():
        p.finish()
    n = mix.shape[1]
    y = np.zeros_like(mix)
    for c in sounds:
        if not c.get('fine'):
            p = pools[c['layer'], 0]
            for a, k, m in c['at']:
                b = min(n, a + m)
                y[:, a:b] += p.pcm[k:k + b - a].T * (p.gain / 32767.0)
    return pools, y


def rebuild(sounds, n, only=None, fine=()):
    """every piece at its place. fine: the layers that are played note by note or word by word"""
    y = np.zeros((2, n), 'f4')
    for c in sounds:
        if (only is None or c['layer'] in only) and c.get('fine', 0) == (c['layer'] in fine):
            for a, p in c['cut']:
                b = min(n, a + p.shape[1])
                y[:, a:b] += p[:, :b - a]
    return y


def _bands(x):
    return loudness(x, 2048, 1024, melbank(2048, 48))


def explained(x, y):
    """share of what is heard in x that is also there in y (0-1), judged by loudness per band and moment"""
    a, b = _bands(x) ** 0.3, _bands(y) ** 0.3
    return float(np.minimum(a, b).sum() / (np.maximum(a, b).sum() + 1e-9))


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
    T = np.flatnonzero(on > 0)
    pulse = lambda bpm, k: (on[T] * np.exp(-2j * np.pi * k * T * bpm / 6000)).sum()     # how well everything falls on this beat divided by k
    fits = lambda bpm: abs(pulse(bpm, 1)) + abs(pulse(bpm, 2)) + .6 * abs(pulse(bpm, 4))
    bpm = max(np.arange(68, 176, 0.25), key=lambda b: fits(b) * np.exp(-0.5 * (np.log2(b / 112) / 0.55) ** 2))
    for step in (0.05, 0.01):                               # sharpen
        bpm = max(np.arange(bpm - step * 6, bpm + step * 6.5, step), key=fits)
    if fits(bpm) / on.sum() < 0.3:
        return None
    ph = -np.angle(pulse(bpm, 2)) / (2 * np.pi) % 1 * 3000 / bpm                        # the half beats are clearest; one of two is the beat
    late = ph + 3000 / bpm
    near = lambda p: sum(on[max(0, int(p + i * 6000 / bpm) - 4):int(p + i * 6000 / bpm) + 5].sum() for i in range(int((len(on) - p) * bpm / 6000)))
    ph = late if near(late) > near(ph) * 1.02 else ph
    return dict(bpm=round(float(bpm), 2), first=round(float(ph) / 100, 4), sure=round(float(min(1, fits(bpm) / on.sum() / 2)), 2))


# ---------------------------------------------------------------- the library

def compare(sounds, lib, tell=lambda f: None):
    """finds the closest clean library sound for every drum, note and chord, and tunes it to fit. Returns sound -> (audio, facts)."""
    from .library import likeness, tune
    out, tones = {}, {}
    todo = [c for c in sounds if c['layer'] == 'Drums' or c.get('keys')]
    for layer in {c['layer'] for c in todo if c['layer'] != 'Drums'}:
        one = [c for c in todo if c['layer'] == layer and c.get('pitch') is not None]
        r = lib.match_layer(one) if one else None
        if r:
            tones[layer] = r[0], likeness(r[1])
    for k, c in enumerate(todo):
        tell(k / len(todo))
        if c['layer'] == 'Drums':
            r = lib.match_hit(c)
            if r is not None:
                out[c['id']] = tune(r[2], c), dict(name=r[1], like=likeness(r[0]))
        elif c['layer'] in tones:
            tone, like = tones[c['layer']]
            Y = [lib.note(tone, dict(c, pitch=p)) for p in c['keys'][:6]]
            y = np.zeros((2, max(q.shape[1] for q in Y)), 'f4')
            for q in Y:
                y[:, :q.shape[1]] += q / len(Y) ** .5
            out[c['id']] = tune(y, c), dict(name=tone[2], like=like)
    return out, {l: dict(name=t[2], like=q) for l, (t, q) in tones.items()}
