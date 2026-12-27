"""Turns one song into a board, in its own process so the window stays quick and a song can be stopped at any time.
Run as:  python -m padwork.worker song.mp3 "Boards folder"      Progress is printed as one JSON line at a time."""
import argparse
import json
import os
import re
import shutil
import sys
import time
import traceback
import numpy as np


def say(**k):
    if 'step' in k:
        if 'download' not in k:
            clock(k['step'])
            if k['step'] != 'Done' and on_battery():
                k['step'] += ' (much faster when plugged in)'
    sys.stdout.write(json.dumps(k, ensure_ascii=True) + '\n')
    sys.stdout.flush()


def settle_in():
    """Work in the background without slowing the computer down, but at full speed. On battery, Windows runs programs
    without a window at a low clock speed unless they ask for more, and it lets the PC fall asleep while they work."""
    if sys.platform != 'win32':
        os.nice(5)
        return
    import ctypes
    from ctypes import wintypes as w

    class Throttling(ctypes.Structure):
        _fields_ = [('Version', w.ULONG), ('ControlMask', w.ULONG), ('StateMask', w.ULONG)]
    k = ctypes.WinDLL('kernel32')
    k.GetCurrentProcess.restype = w.HANDLE
    k.SetPriorityClass.argtypes = [w.HANDLE, w.DWORD]
    me = k.GetCurrentProcess()
    k.SetPriorityClass(me, 0x4000)                          # below normal: whatever you do on the PC goes first
    try:
        k.SetProcessInformation.argtypes = [w.HANDLE, ctypes.c_int, ctypes.c_void_p, w.DWORD]
        full = Throttling(1, 1, 0)
        k.SetProcessInformation(me, 4, ctypes.byref(full), ctypes.sizeof(full))
    except AttributeError:                                  # Windows before 8
        pass
    k.SetThreadExecutionState.argtypes = [w.DWORD]
    k.SetThreadExecutionState(0x80000001)                   # stay awake until this process ends; the screen may still turn off


def on_battery():
    if sys.platform != 'win32':
        return False
    import ctypes
    b = (ctypes.c_ubyte * 12)()
    return bool(ctypes.WinDLL('kernel32').GetSystemPowerStatus(ctypes.byref(b))) and b[0] == 0


class Clock:
    """notes in log.txt how long every stage takes, so a slow computer can be understood"""

    def __init__(self):
        self.t, self.stage = time.time(), None

    def __call__(self, stage):
        if stage != self.stage:
            now = time.time()
            if self.stage:
                print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {self.stage}: {(now - self.t) / 60:.1f} minutes{', on battery' if on_battery() else ''}",
                      file=sys.stderr, flush=True)
            self.t, self.stage = now, stage


clock = Clock()


def main():
    p = argparse.ArgumentParser(description='Take a song apart and save it as a Padwork board.')
    p.add_argument('song')
    p.add_argument('boards')
    p.add_argument('--data', default=None, help='where the splitter is kept once it is downloaded')
    p.add_argument('--quick', action='store_true', help='faster, a little less clean')
    p.add_argument('--samples', action='append', default=[], help='a folder with your own samples to compare with')
    p.add_argument('--device', default=None, choices=[None, 'cpu', 'cuda'])
    a = p.parse_args()
    settle_in()
    t0 = time.time()
    try:
        run(a, t0)
    except KeyboardInterrupt:
        say(error='Stopped.')
        sys.exit(2)
    except Exception as e:
        traceback.print_exc()
        text = str(e) if isinstance(e, RuntimeError) else f'{type(e).__name__}: {e}'
        if 'out of memory' in text.lower() or isinstance(e, MemoryError):
            text = 'There was not enough memory for this song. Close other programs and try again.'
        say(error=text)
        sys.exit(1)


def _place(folder, song):
    """the same song again replaces its board; another song with the same name gets a folder of its own"""
    base, k = folder, 1
    while True:
        try:
            with open(os.path.join(folder, 'board.json'), encoding='utf-8') as f:
                there = json.load(f).get('source', '')
        except (OSError, ValueError):
            return folder
        if os.path.normcase(there) == os.path.normcase(song):
            return folder
        k += 1
        folder = f'{base} ({k})'


def run(a, t0):
    from . import layers, library, words
    from .audiofile import load
    from .board import safe
    from .dsp import SR
    data = a.data or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')
    say(step='Opening the song', done=0.0)
    mix, tags = load(a.song)
    n = mix.shape[1]
    if n > 15 * 60 * SR:
        raise RuntimeError('This is longer than 15 minutes. Please cut it down to one song first.')
    if np.abs(mix).max() < 1e-3:
        raise RuntimeError('This file is silent.')
    title, artist = tags['title'].strip(), tags['artist'].strip()
    if not title:                                           # no tags: read them from the file's name
        title = re.sub(r'^\d{1,3}[ .)_-]+(?=\S)', '', re.sub(r'_+', ' ', os.path.splitext(os.path.basename(a.song))[0])).strip() or 'Untitled'
        if not artist and ' - ' in title:
            artist, title = [q.strip() for q in title.split(' - ', 1)]
    folder = _place(os.path.join(a.boards, safe(f'{artist} - {title}' if artist else title)), os.path.abspath(a.song))
    models = os.path.join(data, 'splitter')
    missing = any(not os.path.exists(os.path.join(models, m[0])) for m in layers.MODELS.values())
    if missing:
        layers.fetch(models, lambda f, s: say(step=s, done=0.0, download=round(f, 4)))
    lyrics, wordless = os.path.join(data, 'lyrics'), []

    def fetch():
        if not words.there(lyrics):
            words.fetch(lyrics, lambda f, s: say(step=s, download=round(f, 4)))

    def reader():                                           # only opened for a song that has a voice
        try:
            fetch()
            return words.Reader(lyrics)
        except Exception:
            wordless.append(1)
            raise
    try:
        fetch()                                             # right away, while somebody is there who can check the internet connection
    except Exception:                                       # without it the song only lacks its words, and there is another try later
        traceback.print_exc()
    dev, dname = (a.device, a.device) if a.device else layers.pick_device()
    A, B, C = 0.80, 0.14, 0.06                              # rough share of the time each stage takes on a processor
    if dev == 'cuda':
        A, B, C = 0.45, 0.42, 0.13
    say(step='Splitting the song', done=0.01, device=dname, title=title, artist=artist, length=n / SR)

    def tell(f, text, left=None):                           # (A is looked up each time, because it can change below)
        say(step=text, done=round(0.01 + 0.98 * A * f, 4), left=None if left is None else round(left / A * (1 - A * f) / max(1 - f, 0.05) if f < 0.95 else left + 30))
    work = os.path.join(data, 'work')
    layers.forget_old_pieces(work)
    try:
        L = layers.split(mix, models, tell, quick=a.quick, device=dev, keep=work)
    except Exception:
        if dev != 'cuda':
            raise
        traceback.print_exc()                               # the card is too small, too old or too new: the processor can do it too
        A, B, C, dname = 0.80, 0.14, 0.06, 'processor'
        say(step='The graphics card could not do it, so the processor takes over', done=0.01)
        L = layers.split(mix, models, tell, quick=a.quick, device='cpu', keep=work)
    pieces = L.pop('pieces')
    build(mix, L, folder, dict(title=title, artist=artist, source=os.path.abspath(a.song), quick=a.quick, device=dname), library.FOLDER,
          a.samples, t0, A, B, C, reader)
    if wordless:                                            # what is done already stays, so the second time is quick
        say(note='The lyrics reader could not be loaded, so this song has no words yet. Check the internet connection and add the song again. '
                 'That only takes a few minutes, because the song is split already.')
    else:
        shutil.rmtree(pieces, ignore_errors=True)


def build(mix, L, folder, about, lib, own, t0, A=0.8, B=0.14, C=0.06, reader=None):
    """from layers to a finished board on disk"""
    from . import library, song
    from .board import colour, save
    from .dsp import SR, db, power
    n = mix.shape[1]
    sounds = song.take_apart(mix, L, lambda f, text: say(step=text, done=round(0.01 + 0.98 * (A + B * f), 4)), reader)
    say(step='Cutting the song into its pieces', done=round(0.01 + 0.98 * (A + 0.97 * B), 4))
    sounds = song.finish(sounds, L, mix)
    if not sounds:
        raise RuntimeError('No separate sounds were found in this song.')
    versions, tones = {}, {}
    if os.path.isdir(lib) or own:
        say(step='Comparing with the sample library', done=round(0.01 + 0.98 * (A + B), 4))
        versions, tones = song.compare(sounds, library.Library(lib, own),
                                       lambda f: say(step='Comparing with the sample library', done=round(0.01 + 0.98 * (A + B + C * 0.8 * f), 4)))
    say(step='Putting the song together again', done=0.97)
    pools, Y = song.pack(sounds, mix)
    main = [c for c in sounds if not c.get('fine')]
    per = [dict(name=l, colour=[1, .30, 0] if l == 'Drums' else colour(dict(layer=l)), sounds=sum(c['layer'] == l for c in main),
                fine=sum(c['layer'] == l for c in sounds) - sum(c['layer'] == l for c in main)) for l in song.ORDER if any(c['layer'] == l for c in main)]
    info = dict(about, length=round(n / SR, 3), tempo=song.tempo(mix, main), covered=round(100 * song.explained(mix, Y)), layers=per,
                instruments=tones, minutes=round((time.time() - t0) / 60, 1))
    say(step='Saving the board', done=0.985)
    stems = {'Original': mix, 'Drums': L['drums'], 'Bass': L['bass'], 'Vocals': L['vocals'], **L['families'], 'Left over': mix - Y}
    stems = {k: x for k, x in stems.items() if k in ('Original', 'Left over') or db(power(x) / (power(mix) + 1e-12)) > -45}
    folder = save(folder, sounds, pools, info, stems, versions)
    say(step='Done', done=1.0, folder=folder, covered=info['covered'], sounds=len(main), minutes=info['minutes'])


if __name__ == '__main__':
    main()
