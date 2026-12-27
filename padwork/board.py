"""A finished board: saving it as plain files, loading it, laying sounds out on the pads, and the list of what plays when."""
import json
import os
import re
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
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

def pages(sounds, fine=()):
    """Which sound sits on which pad. Page 1 has the best of everything, one corner per group, laid out like a drum machine:
    drums bottom left, bass bottom right. After that, a page (or more) for every layer. A pad is numbered from the top left;
    values are the numbers of the sounds. fine: the layers that are played note by note or word by word."""
    items = [c for c in sounds if bool(c.get('fine')) == (c['layer'] in fine)]
    worth = lambda c: c['share'] * (0.3 + c['clean'] / 100.0) * (1 + 0.15 * np.log2(1 + c['plays']))
    layers = [l for l in ORDER if any(c['layer'] == l for c in items)]
    of = {l: [c for c in items if c['layer'] == l] for l in layers}
    voices = [l for l in ('Vocals', 'Backing vocals') if l in layers]
    tonal = sorted([l for l in layers if l not in ('Drums', 'Bass', 'Vocals', 'Backing vocals')], key=lambda l: -sum(c['share'] for c in of[l]))
    low = [l for l in ('Drums', 'Bass') if l in layers]
    high = (tonal[:1] + voices[:1] + tonal[1:] + voices[1:])[:2]
    if len(low) == 1 and len(high) > 1 and len(layers) > 2:
        low.append(high.pop())
    first = [None] * 64

    def grid(l, items, h, w):
        if l == 'Drums':
            return _kit(items, h, w, worth)
        if l in voices:
            g = [[None] * w for _ in range(h)]
            for k, c in enumerate(sorted(items, key=lambda c: c['first'])[:h * w]):
                g[k // w][k % w] = c['id']
            return g
        return _tonal(items[:h * w], h, w)
    split = 4 if low and high else 0 if low else 8
    for names, r0, h in ((high, 0, split), (low, split, 8 - split)):
        for k, l in enumerate(names):
            w = 8 // len(names)
            for r, line in enumerate(grid(l, sorted(of[l], key=worth, reverse=True)[:h * w], h, w)):
                first[(r0 + r) * 8 + k * w:(r0 + r) * 8 + (k + 1) * w] = line
    out = [dict(name='Main', layer=None, pads=first)]
    for l in layers:
        S = sorted(of[l], key=(lambda c: c['first']) if l in voices else worth, reverse=l not in voices)
        for k in range(min(3, (len(S) + 63) // 64)):
            out.append(dict(name=l if k == 0 else f'{l} {k + 1}', layer=l, pads=[p for line in grid(l, S[k * 64:(k + 1) * 64], 8, 8) for p in line]))
    while len(out) > 8:                                     # eight buttons: second pages go first, then the quietest layers
        extra = [p for p in out if p['name'][-1:].isdigit()]
        out.remove(extra[-1] if extra else min(out[1:], key=lambda p: sum(c['share'] for c in of[p['layer']])))
    return out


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
                    grid[row][i] = c['id']
                    left = [q for q in left if q is not c]
        spots = [(r, c) for r in range(h - 1, -1, -1) for c in range(w) if grid[r][c] is None]
        for (r, c), q in zip(spots, left):
            grid[r][c] = q['id']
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
            grid[r][col] = c['id']
            col += 1
            last = c['part']
    return grid


def _tonal(items, h, w):
    """low notes bottom left, rising to the right and up; chords in the order the song brings them"""
    grid = [[None] * w for _ in range(h)]
    single = [c for c in items if c.get('pitch') is not None]
    line = sorted(items, key=(lambda c: (c.get('pitch') or 0, c['first'])) if len(single) > .7 * len(items) else (lambda c: c['first']))
    for k, c in enumerate(line[:h * w]):
        grid[h - 1 - k // w][k % w] = c['id']
    return grid


# ---------------------------------------------------------------- saving

def save(folder, sounds, pools, info, stems, versions):
    """Everything is written as ordinary files: WAV and FLAC audio, a MIDI file, an SFZ instrument and one JSON file.
    pools: (layer, fine) -> cutup.Pool with all pieces of that layer. It is written beside the final place first, so an older
    board of the same song is only replaced by a complete one."""
    final, folder = folder, folder + '.part'
    shutil.rmtree(folder, ignore_errors=True)
    os.makedirs(folder)
    out = dict(format='padwork-board', version=2, **info)
    S, ev = [], []
    for c in sounds:
        base = f"{c['id'] + 1:03d} {safe(c['name'], 40)}"
        k = 0.891 / max(float(np.abs(c['s']).max()), 1e-6)
        f = f"sounds/{'single/' if c.get('fine') else ''}{base}.wav"
        _write(os.path.join(folder, f), c['s'] * k)
        d = dict(id=c['id'], name=c['name'], layer=c['layer'], part=c['part'], file=f, level=round(1 / k, 6), clean=c['clean'], plays=len(c['t']),
                 length=round(c['s'].shape[1] / SR, 3), colour=colour(c), tap=1.0, use='song', share=float(f"{c['share']:.4g}"), first=round(int(c['t'][0]) / SR, 3))
        if c.get('fine'):
            d['fine'] = 1
        if c.get('keys'):
            d.update(keys=[int(q) for q in c['keys']], held=round(float(np.median(c['dur'])), 3))
        if c.get('pitch') is not None:
            d['pitch'] = int(c['pitch'])
        v = versions.get(c['id'])
        if v is not None:
            y, extra = v
            g = 'sounds/library/' + base + '.wav'
            p = 0.891 / max(float(np.abs(y).max()), 1e-6)
            _write(os.path.join(folder, g), y * p)
            d['library'] = dict(file=g, level=round(1 / p, 6), **extra)
        S.append(d)
        ev += [[int(t), c['id'], round(float(g), 3), round(float(u), 3), *p] for t, g, u, p in zip(c['t'], c['g'], c['dur'], c['at'])]
    out['sounds'] = S
    out['events'] = sorted(ev)                              # sample, sound, loudness, seconds, then its piece: begins at, taken from, how many
    out['pools'] = []
    for (layer, fine), p in pools.items():
        f = f"pieces/{safe(layer)}{' single' if fine else ''}.flac"
        os.makedirs(os.path.join(folder, 'pieces'), exist_ok=True)
        sf.write(os.path.join(folder, f), p.pcm, SR, 'PCM_16')
        out['pools'].append(dict(layer=layer, fine=fine, file=f, gain=p.gain))
    for name, x in stems.items():
        if x is not None:
            _write(os.path.join(folder, 'layers', safe(name) + '.flac'), x, kind='PCM_16')
    with open(os.path.join(folder, 'board.json.new'), 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, separators=(',', ':'))
    os.replace(os.path.join(folder, 'board.json.new'), os.path.join(folder, 'board.json'))
    write_midi(folder, out)
    write_sfz(folder, out)
    return swap(folder, final)


def _patient(do, *a):
    """virus scanners hold on to fresh files for a moment, so a refusal is tried again for a few seconds"""
    for k in range(24):
        try:
            return do(*a)
        except PermissionError:
            if k == 23:
                raise
            time.sleep(0.25)


def swap(new, final):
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
    single = {s['layer'] for s in b['sounds'] if s.get('fine') and s.get('keys')}       # these layers are known note by note
    music, pads = {}, []
    for t, i, g, d, *_ in b['events']:
        s, t = by[i], t / SR
        v = 30 + 97 * min(1.0, g) ** 0.7
        drum = s['layer'] == 'Drums'
        if bool(s.get('fine')) == (s['layer'] in single):
            for key in ([46 if s['name'].startswith('Open hat') else GM.get(s['part'], 60)] if drum else s.get('keys') or [60 + i % 24]):
                music.setdefault(s['layer'], []).append((t, t + (0.1 if drum else max(.05, d)), key, v))
        if not s.get('fine'):
            pads.append((t, t + (min(d, 0.5) if drum else max(.05, d)), i % 128, v, i // 128))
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
        self.old = self.b['version'] < 2                    # boards made before pieces of the song were kept
        self.sounds = self.b['sounds']
        self.items = self.sounds + self.b.get('chords', [])
        self.layers = [l for l in ORDER if any(s['layer'] == l for s in self.sounds)]
        self.finer = {l for l in self.layers if (l in self.b['chord_events'] if self.old else any(s.get('fine') and s['layer'] == l for s in self.sounds))}
        self.fine = set()                                   # the layers that are played note by note or word by word
        self.length = self.b['length']

    def pages(self):
        return self.b['pages'] if self.old else pages(self.sounds, self.fine)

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

    def places(self):
        """every place in the song where something plays: seconds, sound, loudness, how long (seconds). For the picture of the song."""
        if self.old:
            return [tuple(q[:4]) for q in self.b['events']]
        return [(q[0] / SR, q[1], q[2], q[3]) for q in self.b['events'] if bool(self.sounds[q[1]].get('fine')) == (self.sounds[q[1]]['layer'] in self.fine)]

    def events(self):
        """what plays when, for the engine: (sample, 0, 1, sound, its piece of the song), or (seconds, held seconds, loudness, sound)
        for a sound that is taken from the library"""
        if self.old:
            return self._old_events()
        pool = {(p['layer'], p['fine']): i for i, p in enumerate(self.b['pools'])}
        out = []
        for t, i, g, d, begin, start, n in self.b['events']:
            s = self.sounds[i]
            fine = int(bool(s.get('fine')))
            if fine != (s['layer'] in self.fine):
                continue
            if s.get('use', 'song') == 'song':
                out.append((t, 0.0, 1.0, i, [(pool[s['layer'], fine], begin, start, n)]))
            else:
                out.append((t / SR, 0.0 if s['layer'] == 'Drums' else d, g, i))
        return out

    def _old_events(self):
        lay = {s['id']: s['layer'] for s in self.sounds}
        chords = {l for l in self.b['chord_events'] if l not in self.fine}
        hidden = {l: {(t, i) for t, i in map(tuple, v)} for l, v in self.b['chord_covers'].items() if l in chords}
        ev = [(t, d, g, i) for t, i, g, d in self.b['events'] if not (lay[i] in hidden and (t, i) in hidden[lay[i]])]
        for l in chords:
            ev += [(t, d, g, i) for t, i, g, d in self.b['chord_events'][l]]
        return sorted(ev)

    def load(self, engine):
        """puts every sound and every piece into the engine"""
        engine.L.pw_clear(engine.e)
        self.cache = {}
        read = lambda s: (s, self.audio(s))
        pool = lambda q: (q[0], q[1], sf.read(os.path.join(self.folder, q[1]['file']), always_2d=True, dtype='int16')[0])
        with ThreadPoolExecutor(4) as ex:
            waves = ex.map(read, self.items)
            for i, p, x in ex.map(pool, enumerate(self.b.get('pools', []))):
                engine.pool(i, x, p['gain'], p['layer'] != 'Drums')
            for s, (x, r, lv) in waves:
                self.cache[s['id']] = (x, r, lv)
                self.put(engine, s, x, r, lv)

    def put(self, engine, s, x=None, r=SR, lv=None):
        if x is None:
            x, r, lv = self.audio(s)
        tone = s.get('pitch') is not None or 'notes' in s or 'keys' in s
        engine.sample(s['id'], x, r)
        engine.slot(s['id'], lv, s['tap'], tone, 0.12 if tone else 0.05, 1 if s['part'] == 'hats' else 0, self.layers.index(s['layer']), s['colour'])
