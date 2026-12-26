"""A finished board: saving it as plain files, loading it, laying sounds out on the pads, and the list of what plays when."""
import json
import os
import re
import shutil
import time
import numpy as np
import soundfile as sf
from . import midifile
from .dsp import SR, db
from .song import COLOUR, ORDER

GM = {'kick': 36, 'snare': 38, 'hats': 42, 'toms': 45, 'ride': 51, 'crash': 49, 'perc': 56}
GM_PROGRAM = {'Bass': 33, 'Guitar': 25, 'Keys': 0, 'Synth': 81, 'Strings': 48, 'Wind': 65, 'Bells': 11, 'Other': 0}


def safe(name, longest=80):
    s = re.sub(r'[^\w \-().]', ' ', name, flags=re.UNICODE)
    s = re.sub(r'\s+', ' ', s).strip(' .')
    return s[:longest].strip(' .') or 'Untitled'


def _write(path, x, rate=SR, kind='PCM_24'):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    sf.write(path, np.clip(x.T, -1, 1), rate, kind)


def colour(c, all_of_part=1, index=0):
    r = np.array(COLOUR.get(c.get('part'), COLOUR.get(c['layer'], (.8, .8, .8))), 'f8')
    return [round(float(v), 3) for v in r]


# ---------------------------------------------------------------- pads

def pages(sounds, chords):
    """Which sound sits on which pad. Page 1 has the best of everything, one corner per group, laid out like a drum
    machine: drums bottom left, bass bottom right. After that, a page for every layer. A pad is numbered from the top
    left; values are slot numbers (sounds first, then chords)."""
    S = len(sounds)
    items = [dict(c, slot=i, chord=False) for i, c in enumerate(sounds)] + \
            [dict(c, slot=S + i, chord=True, part=c['layer']) for i, c in enumerate(chords)]
    worth = lambda c: c['share'] * (0.3 + c['clean'] / 100.0) * (1 + 0.15 * np.log2(1 + len(c['t'])))
    layers = [l for l in ORDER if any(c['layer'] == l for c in items)]
    of = {l: [c for c in items if c['layer'] == l] for l in layers}
    main = {}
    for l in layers:
        ch = [c for c in of[l] if c['chord']]
        main[l] = ch if ch else [c for c in of[l] if not c['chord']]
    size = lambda l: sum(c['share'] for c in main[l])
    tonal = sorted([l for l in layers if l not in ('Drums', 'Bass', 'Vocals', 'Backing vocals', 'Effects')], key=size, reverse=True)
    voices = [l for l in ('Vocals', 'Backing vocals') if l in layers]
    low = [l for l in ('Drums', 'Bass') if l in layers]
    high = tonal[:1] + voices[:1]
    for l in tonal[1:] + voices[1:] + (['Effects'] if 'Effects' in layers else []):
        if len(high) < 2:
            high.append(l)
    if len(low) == 1 and len(high) > 1:
        low.append(high.pop()) if len(high) > 2 else None
    first = [None] * 64

    def fill(names, r0, c0, h, w):
        if names in ('Drums',):
            grid = _kit(main['Drums'], h, w, worth)
        elif names in ('Vocals', 'Backing vocals', 'Effects'):
            best = sorted(sorted(main[names], key=worth, reverse=True)[:h * w], key=lambda c: int(np.min(c['t'])))
            grid = [[None] * w for _ in range(h)]
            for k, c in enumerate(best):
                grid[k // w][k % w] = c['slot']
        else:
            grid = _tonal(sorted(main[names], key=worth, reverse=True)[:h * w], h, w)
        for r in range(h):
            for c in range(w):
                first[(r0 + r) * 8 + c0 + c] = grid[r][c]
    rows_low = 4 if low and high else 8
    for names, r0, h in ((high, 0, 8 - rows_low if low else 8), (low, 8 - rows_low if high else 0, rows_low if high else 8)):
        if names:
            w = 8 // len(names)
            for k, l in enumerate(names):
                fill(l, r0, k * w, h, w)
    out = [dict(name='Main', layer=None, pads=first)]
    for l in layers:                                        # one page (or more) per layer
        ch = [c for c in of[l] if c['chord']]
        one = [c for c in of[l] if not c['chord']]
        k = 0
        while (ch or one) and k < 3:
            g = [None] * 64
            if l == 'Drums':
                take = sorted(one, key=worth, reverse=True)[:64]
                grid = _kit(take, 8, 8, worth)
            elif l in ('Vocals', 'Backing vocals', 'Effects'):
                take = sorted(one, key=lambda c: int(np.min(c['t'])))[:64]
                grid = [[None] * 8 for _ in range(8)]
                for i, c in enumerate(take):
                    grid[i // 8][i % 8] = c['slot']
            else:
                rows = min(4, int(np.ceil(len(ch) / 8))) if ch else 0
                top = sorted(ch, key=worth, reverse=True)[:rows * 8]
                take = sorted(one, key=worth, reverse=True)[:(8 - rows) * 8]
                grid = (_tonal(top, rows, 8) if rows else []) + _tonal(take, 8 - rows, 8)
                ch = [c for c in ch if c['slot'] not in {q['slot'] for q in top}] if k == 0 else []
                ch = []
            done = {c['slot'] for c in take}
            one = [c for c in one if c['slot'] not in done]
            for r in range(8):
                for c in range(8):
                    g[r * 8 + c] = grid[r][c]
            out.append(dict(name=l if k == 0 else f'{l} {k + 1}', layer=l, pads=g))
            k += 1
    return out[:8] if len(out) <= 8 else out[:8]


def _kit(items, h, w, worth):
    """drum machine order: kicks and snares on the bottom row, hats above, then cymbals, then toms and the rest"""
    grid = [[None] * w for _ in range(h)]
    want = [('kick', 'snare'), ('hats',), ('ride', 'crash'), ('toms', 'perc')]
    left = sorted(items, key=worth, reverse=True)[:h * w]
    if h * w <= 16:
        for k, kinds in enumerate(want[:h]):
            row = h - 1 - k
            if len(kinds) == 2 and k == 0:
                a = [c for c in left if c['part'] == 'kick'][:w // 2]
                b = [c for c in left if c['part'] == 'snare'][:w - w // 2]
                line = a + [None] * (w // 2 - len(a)) + b
            else:
                line = sorted([c for c in left if c['part'] in kinds][:w], key=lambda c: (kinds.index(c['part']), c['name']))
            for i, c in enumerate(line[:w]):
                if c is not None:
                    grid[row][i] = c['slot']
                    left = [q for q in left if q is not c]
        spots = [(r, c) for r in range(h - 1, -1, -1) for c in range(w) if grid[r][c] is None]
        for (r, c), q in zip(spots, left):
            grid[r][c] = q['slot']
    else:
        kinds = ['kick', 'snare', 'hats', 'ride', 'crash', 'toms', 'perc']
        line = sorted(left, key=lambda c: (kinds.index(c['part']) if c['part'] in kinds else 9, c['name']))
        r, col, last = h - 1, 0, None
        roomy = len({c['part'] for c in line}) <= h and all(sum(q['part'] == p for q in line) <= w for p in {c['part'] for c in line})
        for c in line:
            if last is not None and roomy and c['part'] != last and col:
                r, col = r - 1, 0
            if col >= w:
                r, col = r - 1, 0
            if r < 0:
                break
            grid[r][col] = c['slot']
            col += 1
            last = c['part']
    return grid


def _tonal(items, h, w):
    """low notes bottom left, rising to the right and up; chords in the order the song brings them"""
    grid = [[None] * w for _ in range(h)]
    if items and items[0]['chord']:
        line = sorted(items, key=lambda c: int(np.min(c['t'])))
    else:
        line = sorted(items, key=lambda c: (c.get('pitch') or 0, c['name']))
    for k, c in enumerate(line[:h * w]):
        grid[h - 1 - k // w][k % w] = c['slot']
    return grid


# ---------------------------------------------------------------- saving

def save(folder, sounds, chords, info, stems, versions):
    """Everything is written as ordinary files: WAV and FLAC audio, a MIDI file, an SFZ instrument and one JSON file.
    It is written beside the final place first, so an older board of the same song is only replaced by a complete one."""
    final, folder = folder, folder + '.part'
    shutil.rmtree(folder, ignore_errors=True)
    os.makedirs(folder)
    out = dict(format='padwork-board', version=1, **info)
    S = []
    for c in sounds:
        base = f"{c['id'] + 1:03d} {safe(c['name'], 40)}"
        peak = max(float(np.abs(c['s']).max()), 1e-6)
        k = 0.891 / peak
        f = f'sounds/{base}.wav'
        _write(os.path.join(folder, f), c['s'] * k)
        d = dict(id=c['id'], name=c['name'], layer=c['layer'], part=c['part'], file=f, level=round(1 / k, 6), clean=c['clean'],
                 match=round(100 * c['match']), plays=len(c['t']), length=round(c['s'].shape[1] / SR, 3), colour=colour(c),
                 tap=round(float(np.percentile(c['g'], 75)), 3), use='song')
        if c.get('pitch') is not None:
            d.update(pitch=c['pitch'], held=round(float(np.median(c['dur'])), 3))
        for kind, label in (('repaired', 'Repaired'), ('library', 'Library')):
            v = versions.get(c['id'], {}).get(kind)
            if v is not None:
                y, extra = v
                g = f'sounds/{kind}/{base}.wav'
                p = 0.891 / max(float(np.abs(y).max()), 1e-6)
                _write(os.path.join(folder, g), y * p)
                d[kind] = dict(file=g, level=round(1 / p, 6), **extra)
        d['use'] = versions.get(c['id'], {}).get('use', 'song')
        S.append(d)
    out['sounds'] = S
    n = len(S)
    out['chords'] = []
    for i, c in enumerate(chords):
        p = 0.891 / max(float(np.abs(c['s']).max()), 1e-6)
        f = f"sounds/chords/{n + i + 1:03d} {safe(c['name'], 40)}.wav"
        _write(os.path.join(folder, f), c['s'] * p)
        out['chords'].append(dict(id=n + i, name=c['name'], layer=c['layer'], part=c['layer'], file=f, level=round(1 / p, 6), clean=c['clean'],
                                  notes=[a for a, _, _ in c['tones']], plays=len(c['t']), length=round(c['s'].shape[1] / SR, 3), colour=colour(c),
                                  held=round(float(np.median(c['dur'])), 3), tap=round(float(np.percentile(c['g'], 75)), 3)))
    ev = []
    for c in sounds:
        for i, (t, g) in enumerate(zip(c['t'], c['g'])):
            ev.append([round(max(0, int(t)) / SR, 5), c['id'], round(float(g), 3), round(float(c['dur'][i]), 3) if c.get('dur') is not None else 0])
    ev.sort()
    out['events'] = ev
    cov = {}
    for i, c in enumerate(chords):
        for a, j in c['covers']:
            cov.setdefault(c['layer'], []).append([round(max(0, int(sounds[a]['t'][j])) / SR, 5), a])
    out['chord_events'] = {l: sorted([round(max(0, int(t)) / SR, 5), n + i, round(float(g), 3), round(float(d), 3)]
                                     for i, c in enumerate(chords) if c['layer'] == l for t, g, d in zip(c['t'], c['g'], c['dur']))
                           for l in {c['layer'] for c in chords}}
    out['chord_covers'] = {l: sorted(v) for l, v in cov.items()}
    out['pages'] = [dict(p, pads=[None if v is None else int(v) for v in p['pads']]) for p in pages(sounds, chords)]
    for name, x in stems.items():
        if x is not None:
            _write(os.path.join(folder, 'layers', safe(name) + '.flac'), x, kind='PCM_16')
    with open(os.path.join(folder, 'board.json.new'), 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, separators=(',', ':'))
    os.replace(os.path.join(folder, 'board.json.new'), os.path.join(folder, 'board.json'))
    write_midi(folder, out)
    write_sfz(folder, out)
    return _swap(folder, final)


def _patient(do, *a):
    """virus scanners hold on to fresh files for a moment, so a refusal is tried again for a few seconds"""
    for k in range(24):
        try:
            return do(*a)
        except PermissionError:
            if k == 23:
                raise
            time.sleep(0.25)


def _swap(new, final):
    """puts the finished folder in its place; recordings made with an older board are kept"""
    old = final + '.old'
    shutil.rmtree(old, ignore_errors=True)
    if os.path.exists(final):
        try:
            _patient(os.rename, final, old)
            if os.path.isdir(os.path.join(old, 'takes')):
                shutil.move(os.path.join(old, 'takes'), os.path.join(new, 'takes'))
        except OSError:                                     # something in it is open elsewhere: keep both
            k = 2
            while os.path.exists(f'{final} ({k})'):
                k += 1
            final = f'{final} ({k})'
    _patient(os.rename, new, final)
    shutil.rmtree(old, ignore_errors=True)
    return final


def write_midi(folder, b):
    title = safe(b['title'], 60)
    bpm = (b.get('tempo') or {}).get('bpm', 120)
    by = {s['id']: s for s in b['sounds']}
    music, pads = {}, []
    for t, i, g, d in b['events']:
        s = by[i]
        v = 30 + 97 * min(1.0, g) ** 0.7
        key = s.get('pitch') if s.get('pitch') is not None else GM.get(s['part'], 60 + i % 24)
        if s['name'].startswith('Open hat'):
            key = 46
        music.setdefault(s['layer'], []).append((t, t + (d or min(s['length'], 0.2)), key, v))
        pads.append((t, t + (d or min(s['length'], 0.5)), i % 128, v, i // 128))
    tr, ch = [], 0
    for l in ORDER:
        if l in music:
            c = 9 if l == 'Drums' else ch
            tr.append(dict(name=l, channel=c, program=None if l == 'Drums' else GM_PROGRAM.get(l, 0), notes=music[l]))
            if l != 'Drums':
                ch += 1
                ch += ch == 9
    midifile.write(os.path.join(folder, title + ' - music.mid'), tr, bpm)
    banks = sorted({p[4] for p in pads})
    midifile.write(os.path.join(folder, title + ' - pads.mid'),
                   [dict(name='Pads' if k == 0 else f'Pads {k + 1}', channel=k, notes=[p[:4] for p in pads if p[4] == k]) for k in banks], bpm)


def write_sfz(folder, b):
    title = safe(b['title'], 60)
    for bank in range((len(b['sounds']) + 127) // 128):
        L = ['// Made by Padwork. Every key plays one sound from the song; it matches the "pads" MIDI file.',
             '<global> ampeg_release=0.06', '']
        for s in b['sounds'][bank * 128:(bank + 1) * 128]:
            v = s if s['use'] == 'song' else s[s['use']]
            vol = db(v['level'] ** 2)
            one = '' if s.get('pitch') is not None else ' loop_mode=one_shot'
            choke = ' group=1 off_by=1' if s['part'] == 'hats' else ''
            L.append(f"// {s['name']}\n<region> sample={v['file'].replace('/', chr(92))} key={s['id'] % 128} pitch_keycenter={s['id'] % 128} "
                     f'volume={vol:.2f} amp_veltrack=80{one}{choke}')
        with open(os.path.join(folder, title + (f' {bank + 1}' if bank else '') + '.sfz'), 'w', encoding='utf-8') as f:
            f.write('\n'.join(L) + '\n')


# ---------------------------------------------------------------- playing

class Board:
    """a saved board, ready to be put into the sound engine"""

    def __init__(self, folder):
        self.folder = folder
        with open(os.path.join(folder, 'board.json'), encoding='utf-8') as f:
            self.b = json.load(f)
        self.sounds, self.chords = self.b['sounds'], self.b['chords']
        self.items = self.sounds + self.chords
        self.layers = [l for l in ORDER if any(s['layer'] == l for s in self.sounds)]
        self.use_chords = {l: l in self.b['chord_events'] for l in self.layers}
        self.length = self.b['length']

    def keep(self):
        p = os.path.join(self.folder, 'board.json')
        with open(p + '.new', 'w', encoding='utf-8') as f:
            json.dump(self.b, f, ensure_ascii=False, separators=(',', ':'))
        _patient(os.replace, p + '.new', p)
        write_sfz(self.folder, self.b)

    def version(self, s, kind=None):
        kind = kind or s.get('use', 'song')
        return s if kind == 'song' or kind not in s else s[kind]

    def audio(self, s, kind=None):
        v = self.version(s, kind)
        x, r = sf.read(os.path.join(self.folder, v['file']), always_2d=True, dtype='float32')
        return x.T[:2] if x.shape[1] > 1 else np.repeat(x.T, 2, 0), r, v['level']

    def events(self):
        """what plays when: (seconds, held seconds or 0, loudness, slot)"""
        lay = {s['id']: s['layer'] for s in self.sounds}
        hidden = {l: {(t, i) for t, i in map(tuple, v)} for l, v in self.b['chord_covers'].items() if self.use_chords.get(l)}
        ev = [(t, d, g, i) for t, i, g, d in self.b['events'] if not (lay[i] in hidden and (t, i) in hidden[lay[i]])]
        for l, v in self.b['chord_events'].items():
            if self.use_chords.get(l):
                ev += [(t, d, g, i) for t, i, g, d in v]
        return sorted(ev)

    def load(self, engine, progress=lambda f: None):
        """puts every sound into the engine"""
        L = engine.L
        L.pw_clear(engine.e)
        cache = self.cache = {}
        n = len(self.items)
        for k, s in enumerate(self.items):
            x, r, lv = self.audio(s)
            cache[s['id']] = (x, r, lv)
            self.put(engine, s, x, r, lv)
            progress(k / n)
        engine.events(self.events(), self.length)

    def put(self, engine, s, x=None, r=SR, lv=None):
        if x is None:
            x, r, lv = self.audio(s)
        tone = s.get('pitch') is not None or 'notes' in s
        engine.sample(s['id'], x, r)
        engine.slot(s['id'], lv, s['tap'], tone, 0.12 if tone else 0.05, 1 if s['part'] == 'hats' else 0, self.layers.index(s['layer']), s['colour'])
