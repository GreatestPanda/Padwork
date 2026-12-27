"""Python's side of the sound engine (native/pw.c): plays sounds, keeps time, talks to the Launchpad."""
import ctypes as C
import os
import sys
import threading
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
_lib = None
SR = 44100                                                  # the engine always works at this rate
PLAY, PAUSE, SEEK, SPEED, LOOP, WAIT, AUTO, LGAIN, MASTER, ORIG, HIT, LIFT, SILENCE, ALONG, MUTE = range(1, 16)
F = C.c_float
FP, DP, IP, LP, SP = [np.ctypeslib.ndpointer(t, flags='C') for t in ('f4', 'f8', 'i4', 'i8', 'i2')]


def lib():
    global _lib
    if _lib is None:
        name = 'pw.dll' if sys.platform == 'win32' else 'libpw.so'
        _lib = L = C.CDLL(os.path.join(HERE, name))
        P, I = C.c_void_p, C.c_int
        sig = {'pw_new': (P, [I]), 'pw_free': (None, [P]), 'pw_audio_open': (I, [P, I, I, I]), 'pw_audio_start': (I, [P]),
               'pw_audio_stop': (None, [P]), 'pw_audio_devices': (I, [P, C.c_char_p, I]), 'pw_audio_name': (C.c_char_p, [P]),
               'pw_audio_period': (I, [P]), 'pw_lights_start': (None, [P]), 'pw_midi_open': (I, [P]), 'pw_midi_ok': (I, [P]),
               'pw_midi_check': (I, [P]), 'pw_midi_in': (None, [P, I, I, I]),
               'pw_midi_note': (C.c_char_p, [P, C.POINTER(I), C.POINTER(I), C.POINTER(I)]), 'pw_sample': (None, [P, I, P, I, I]),
               'pw_slot': (None, [P, I, F, F, I, F, I, I, F, F, F]), 'pw_pool': (None, [P, I, P, C.c_int64, F, I]),
               'pw_events': (None, [P, LP, LP, FP, FP, IP, IP, IP, I, IP, IP, LP, IP, I, C.c_double]),
               'pw_clear': (None, [P]), 'pw_map': (None, [P, IP]), 'pw_buttons': (None, [P, FP]), 'pw_idle': (None, [P, F]),
               'pw_send': (None, [P, I, I, F, F]), 'pw_leds': (None, [P, P]), 'pw_paint': (None, [P, F]),
               'pw_poll': (I, [P, C.POINTER(I), C.POINTER(I)]), 'pw_state': (None, [P, DP]), 'pw_score_reset': (None, [P]),
               'pw_record': (None, [P, I]), 'pw_recorded': (I, [P, DP, IP, FP, FP, I]), 'pw_render': (None, [P, FP, I]), 'pw_render_at': (None, [P, FP, I, I]), 'pw_captured': (I, [P, FP, I]),
               'pw_sf_open': (P, [P, I]), 'pw_sf_close': (None, [P]), 'pw_sf_has': (I, [P, I, I]), 'pw_sf_name': (C.c_char_p, [P, I, I]),
               'pw_sf_render': (I, [P, I, I, I, F, I, I, FP])}
        for k, (r, a) in sig.items():
            f = getattr(L, k)
            f.restype, f.argtypes = r, a
    return _lib


class Engine:
    """state(): dict with position, playing, waiting, peaks, hits..."""
    KEYS = ('pos', 'playing', 'waiting', 'left', 'right', 'hits', 'misses', 'early', 'load', 'late', 'rate', 'voices', 'rec_time',
            'rec_count', 'spread', 'quiet')

    def __init__(self, rate=44100):
        self.L = lib()
        self.e = self.L.pw_new(rate)
        self._s = np.zeros(16)
        self._led = np.zeros((80, 3), 'u1')
        self._watch, self._over = None, threading.Event()

    def close(self):
        self._over.set()
        if self._watch:
            self._watch.join(5)
            if self._watch.is_alive():
                return                                      # Windows does not let go of the port. The end of the program will.
        if self.e:
            self.L.pw_free(self.e)
            self.e = None

    def watch(self, tell):
        """Looks after the connection to the Launchpad and calls tell(state, ports, what has been heard) about every two seconds.
        It has a thread of its own, because opening and closing a port can take a while and the window must not wait for that."""
        def run():
            last = None
            while not self._over.is_set():
                r = self.L.pw_midi_check(self.e) or self.L.pw_midi_open(self.e)
                if not self._over.is_set():
                    tell(r, *self.midi_note())
                self._over.wait(0.7 if r == 2 and last != 2 else 2)     # a new connection is looked at sooner: does it answer?
                last = r
        self._watch = threading.Thread(target=run, daemon=True)
        self._watch.start()

    def open_audio(self, device=-1, period=256, silent=False):
        r = self.L.pw_audio_open(self.e, device, period, int(silent))
        return r > 0 and bool(self.L.pw_audio_start(self.e))

    def devices(self):
        b = C.create_string_buffer(16384)
        self.L.pw_audio_devices(self.e, b, len(b))
        return [q for q in b.value.decode('utf-8', 'replace').split('\n') if q]

    def device_name(self):
        return self.L.pw_audio_name(self.e).decode('utf-8', 'replace')

    def sample(self, slot, audio, rate=44100):
        """audio (2, n) or None"""
        if audio is None or audio.shape[1] < 2:
            self.L.pw_sample(self.e, slot, None, 0, rate)
        else:
            a = np.ascontiguousarray(audio.T, 'f4')
            self.L.pw_sample(self.e, slot, a.ctypes.data, len(a), rate)

    def slot(self, i, gain, tap, gate, release, choke, layer, colour):
        self.L.pw_slot(self.e, i, gain, tap, int(gate), release, choke, layer, *[float(v) for v in colour])

    def pool(self, i, audio=None, gain=1.0, stretch=True):
        """a long recording (frames, 2) of 16 bit samples that the pieces of events are taken from. gain: what a full sample stands for,
        stretch: its pieces get longer when the song is slowed down"""
        a = np.ascontiguousarray(audio if audio is not None and len(audio) else np.zeros((0, 2)), 'i2')
        self.L.pw_pool(self.e, i, a.ctypes.data, len(a), gain, int(stretch))

    def events(self, ev, length):
        """What plays when. ev: list of (seconds, held seconds or 0, loudness, slot), or of (sample, 0, 1, slot, pieces) with
        pieces = [(pool, begins at this sample of the song, taken from this sample of the pool, how many samples)]."""
        full = []
        for q in ev:
            t = int(round(q[0] * SR)) if len(q) < 5 else int(q[0])
            p = q[4] if len(q) > 4 else ()
            full.append((min([r[1] for r in p] + [t]), t, q[1], q[2], q[3], p))
        full.sort(key=lambda q: q[:2])
        n = len(full)
        col = lambda k, t: np.array([q[k] for q in full] or [0], t)
        count = np.array([len(q[5]) for q in full] or [0], 'i4')
        first = np.concatenate([[0], np.cumsum(count)[:-1]]).astype('i4')
        pc = [(r[0], r[1] - q[0], r[2], r[3]) for q in full for r in q[5]] or [(0, 0, 0, 0)]
        c = lambda k, t: np.array([r[k] for r in pc], t)
        self.L.pw_events(self.e, col(0, 'i8'), col(1, 'i8'), col(2, 'f4'), col(3, 'f4'), col(4, 'i4'), first, count, n,
                         c(0, 'i4'), c(1, 'i4'), c(2, 'i8'), c(3, 'i4'), int(count.sum()), float(length))

    def send(self, what, a=0, f=0.0, g=0.0):
        self.L.pw_send(self.e, what, int(a), float(f), float(g))

    def map(self, slots):
        self.L.pw_map(self.e, np.array([-1 if s is None else s for s in slots], 'i4'))

    def buttons(self, rgb):
        self.L.pw_buttons(self.e, np.ascontiguousarray(np.array(rgb, 'f4').reshape(48)))

    def leds(self):
        self.L.pw_leds(self.e, self._led.ctypes.data)
        return self._led

    def state(self):
        self.L.pw_state(self.e, self._s)
        return dict(zip(self.KEYS, self._s.tolist()))

    def poll(self):
        t, a = C.c_int(), C.c_int()
        while self.L.pw_poll(self.e, C.byref(t), C.byref(a)):
            yield t.value, a.value

    def midi_note(self):
        """what is known about the connection to the Launchpad, for the log: (ports found and used, what has come in)"""
        n = [C.c_int() for _ in range(3)]
        t = (self.L.pw_midi_note(self.e, *[C.byref(q) for q in n]) or b'').decode('utf-8', 'replace')
        return t, f"{n[0].value} short and {n[1].value} long messages heard, {'it answers' if n[2].value else 'no answer yet'}"

    def recorded(self):
        n = 200000
        t, s, g, d = np.zeros(n), np.zeros(n, 'i4'), np.zeros(n, 'f4'), np.zeros(n, 'f4')
        k = self.L.pw_recorded(self.e, t, s, g, d, n)
        return list(zip(t[:k].tolist(), s[:k].tolist(), g[:k].tolist(), d[:k].tolist()))

    def captured(self):
        """the sound that has been heard since the last call, while recording"""
        out = np.zeros(2 << 18, 'f4')
        n = self.L.pw_captured(self.e, out, 1 << 18)
        return out[:2 * n].reshape(-1, 2)

    def render(self, frames):
        out = np.zeros(frames * 2, 'f4')
        self.L.pw_render(self.e, out, frames)
        return out.reshape(-1, 2).T


class SoundFont:
    """clean instrument samples from an .sf2 file"""

    def __init__(self, path):
        self.L = lib()
        with open(path, 'rb') as f:
            self.data = f.read()
        self.f = self.L.pw_sf_open(self.data, len(self.data))
        if not self.f:
            raise RuntimeError('Could not open the sound library.')

    def presets(self):
        return [(b, p, self.L.pw_sf_name(self.f, b, p).decode('latin-1').strip()) for b in (0, 1, 2, 3, 4, 5, 8, 11, 12, 13, 16, 128) for p in range(128)
                if self.L.pw_sf_has(self.f, b, p) >= 0]

    def render(self, bank, preset, key, hold, total, vel=0.85):
        out = np.zeros(int(total * 44100) * 2, 'f4')
        ok = self.L.pw_sf_render(self.f, bank, preset, int(key), vel, int(hold * 44100), len(out) // 2, out)
        return out.reshape(-1, 2).T if ok else None
