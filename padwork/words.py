"""Reads the words of the singing, so a pad can say what it sings. Runs on this computer with NVIDIA's Parakeet recognizer,
which knows 25 European languages. It listens to the separated voice only."""
import os
import shutil
import tarfile
import numpy as np
from scipy.signal import resample_poly

NAME = 'sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8'
PACK = (NAME + '.tar.bz2', 488140948, '45894326b0394a80b928be7f80dad937e94275acd0ebbd8de356c95f4d539f9d', 'https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/' + NAME + '.tar.bz2')
FILES = ('encoder.int8.onnx', 'encoder.int8.weights', 'decoder.int8.onnx', 'joiner.int8.onnx', 'tokens.txt')
RATE, BLANK, FRAME = 16000, 8192, 0.08


def there(folder):
    return all(os.path.exists(os.path.join(folder, f)) for f in FILES)


def _mel(bands=128, n=512, top=8000.0):
    """triangles on the mel scale, the way the recognizer was trained (Slaney's version)"""
    lin, per, knee = 200 / 3, np.log(6.4) / 27, 1000.0
    mel = lambda f: np.where(f < knee, f / lin, knee / lin + np.log(np.maximum(f, 1e-9) / knee) / per)
    hz = lambda m: np.where(m < knee / lin, m * lin, knee * np.exp(per * (m - knee / lin)))
    e = hz(np.linspace(0, float(mel(np.array(top))), bands + 2))
    f = np.arange(n // 2 + 1) * RATE / n
    B = np.maximum(0, np.minimum((f[None] - e[:-2, None]) / (e[1:-1] - e[:-2])[:, None], (e[2:, None] - f[None]) / (e[2:] - e[1:-1])[:, None]))
    return (B * (2 / (e[2:] - e[:-2]))[:, None]).astype('f4')


def _features(y):
    y = np.append(y[:1], y[1:] - 0.97 * y[:-1])
    w = np.zeros(512)
    w[56:456] = np.hanning(400)
    y = np.pad(y, 256)
    n = 1 + (len(y) - 512) // 160
    S = np.lib.stride_tricks.sliding_window_view(y, 512)[::160][:n] * w
    P = np.abs(np.fft.rfft(S, axis=1)) ** 2
    M = np.log(P @ _mel().T + 2.0 ** -24).T
    return ((M - M.mean(1, keepdims=True)) / (M.std(1, ddof=1, keepdims=True) + 1e-5)).astype('f4')


class Reader:
    def __init__(self, folder, threads=0):
        import onnxruntime as o
        opt = o.SessionOptions()
        opt.log_severity_level = 3
        opt.intra_op_num_threads = threads
        opt.add_session_config_entry('session.disable_prepacking', '1')
        run = lambda f: o.InferenceSession(os.path.join(folder, f), opt, providers=['CPUExecutionProvider'])
        self.enc, self.dec, self.join = run('encoder.int8.onnx'), run('decoder.int8.onnx'), run('joiner.int8.onnx')
        self.tok = {}
        with open(os.path.join(folder, 'tokens.txt'), encoding='utf-8') as f:
            for line in f:
                a, b = line.rstrip('\n').rsplit(' ', 1)
                self.tok[int(b)] = a

    def _predict(self, last, state):
        a = [i.name for i in self.dec.get_inputs()]
        r = self.dec.run(None, {a[0]: np.array([[last]], 'i4'), a[1]: np.array([1], 'i4'), a[2]: state[0], a[3]: state[1]})
        return r[0], (r[2], r[3])

    def read(self, y):
        """y: up to about half a minute of voice at 16 kHz. Returns [word, begins, ends (seconds), how sure (0-1)]."""
        X = _features(y)[None]
        a = [i.name for i in self.enc.get_inputs()]
        E, n = self.enc.run(None, {a[0]: X, a[1]: np.array([X.shape[2]], 'i8')})
        state = (np.zeros((2, 1, 640), 'f4'),) * 2
        g, state = self._predict(BLANK, state)
        t, stay, got = 0, 0, []
        while t < int(n[0]):
            z = self.join.run(None, {'encoder_outputs': E[:, :, t:t + 1], 'decoder_outputs': g})[0].reshape(-1)
            k, step = int(z[:BLANK + 1].argmax()), int(z[BLANK + 1:].argmax())
            if k != BLANK:
                p = z[:BLANK + 1] - z[k]
                got.append((k, t, step, 1 / float(np.exp(p).sum())))
                g, state = self._predict(k, state)
            stay = stay + 1 if step == 0 and k != BLANK else 0
            if step == 0 and (k == BLANK or stay > 8):
                step, stay = 1, 0
            t += step
        out = []
        for k, t, step, p in got:
            s = self.tok.get(k, '')
            if s.startswith('<'):
                continue
            if s.startswith('\u2581') or not out:
                out.append([s.lstrip('\u2581'), t * FRAME, (t + max(1, step)) * FRAME, [p]])
            else:
                out[-1][0] += s
                out[-1][2] = (t + max(1, step)) * FRAME
                out[-1][3].append(p)
        return [[w, a, b, float(np.mean(p))] for w, a, b, p in out if w]


def read(x, lines, reader, tell=lambda f: None, longest=24.0, pause=0.6):
    """x: the separated voice (2, samples at 44.1 kHz), lines: where somebody sings (samples). Long pauses are left out, because
    the recognizer gets lost in silence. Returns [word, begins, ends (seconds in the song), how sure (0-1)]."""
    if not len(lines):
        return []
    y = resample_poly(x.mean(0), 160, 441).astype('f4')
    y = np.clip(y / (np.percentile(np.abs(y), 99.9) + 1e-9) * .7, -1, 1)
    lines = [(max(0, int(a / 44100 * RATE) - 1600), min(len(y), int(b / 44100 * RATE) + 1600)) for a, b in sorted(lines)]
    packs, cur, size = [], [], 0
    for a, b in lines:                                      # as many lines together as fit: the words around help
        if cur and size + b - a > longest * RATE:
            packs.append(cur)
            cur, size = [], 0
        cur.append((a, b))
        size += b - a + int(pause * RATE)
    packs.append(cur)
    out = []
    for i, pack in enumerate(packs):
        z, where, n = [np.zeros(int(.3 * RATE), 'f4')], [], int(.3 * RATE)
        for (a, b), after in zip(pack, pack[1:] + [None]):
            where.append((n, n + b - a, a))
            gap = int(pause * RATE) if after is None else int(min(pause * RATE, max(0, after[0] - b)))
            z += [y[a:b], np.zeros(gap, 'f4')]
            n += b - a + gap
        for w, s, t, p in reader.read(np.concatenate(z)):
            q = min(where, key=lambda q: max(q[0] - s * RATE, s * RATE - q[1], 0))
            s = float(np.clip(s * RATE, q[0], q[1])) - q[0] + q[2]
            out.append([w, s / RATE, max(s / RATE + .05, (t * RATE - q[0] + q[2]) / RATE), p])
        tell((i + 1) / len(packs))
    return out


def fetch(folder, tell=lambda *_: None):
    """gets the reader once (490 MB)"""
    from .layers import download
    os.makedirs(folder, exist_ok=True)
    name, size, sha, url = PACK
    path = os.path.join(folder, name)
    download(path, size, sha, url, lambda b: tell(.95 * b / size, f'Getting the lyrics reader, one time only: {b / 1e6:.0f} of {size / 1e6:.0f} MB'), 'the lyrics reader')
    with tarfile.open(path, 'r|bz2') as t:
        for m in t:
            n = os.path.basename(m.name)
            if m.isfile() and n in FILES:
                tell(.97, 'Unpacking the lyrics reader')
                with t.extractfile(m) as src, open(os.path.join(folder, n + '.part'), 'wb') as f:
                    shutil.copyfileobj(src, f, 1 << 20)
    for n in FILES:                                         # only now, so half a set is never mistaken for a whole one
        os.replace(os.path.join(folder, n + '.part'), os.path.join(folder, n))
    os.remove(path)
