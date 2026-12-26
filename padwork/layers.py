"""Step 1: splits a finished song into layers with three neural networks, on the graphics card if there is a
suitable one, otherwise on the processor."""
import hashlib
import os
import time
import urllib.request
import numpy as np
from .dsp import db, istft, power, stft
from .families import FAMILIES, SDR, trust

GH = 'https://github.com/'
MODELS = {
    'four': ('scnet_xl_ihf.ckpt', 214063778, 'ac25975f0f5704f3d1a3c3c251505b7a0f417a22eafe82773440ee4f7e14b74f',
             GH + 'ZFTurbo/Music-Source-Separation-Training/releases/download/v1.0.15/model_scnet_ep_36_sdr_10.0891.ckpt'),
    'instruments': ('instruments53.ckpt', 1368919887, 'c62820893bbf86d4e734f966bd142d9157cfc8bb8e79e9d8f9ea553f3ff3519f',
                    GH + 'ZFTurbo/Music-Source-Separation-Training/releases/download/v1.0.21/mvsep_mega_model_bs_roformer_53_stems_v1.ckpt'),
    'kit': ('drumkit_mdx23c.ckpt', 437652699, 'd2a4aa53eb584d21eead358a4e66d1882ad182911be018f052b5da73be9096d0',
            GH + 'nomadkaraoke/python-audio-separator/releases/download/model-configs/MDX23C-DrumSep-aufr33-jarredou.ckpt'),
}


class Stopped(Exception):
    pass


def fetch(folder, tell=lambda *_: None, stopped=lambda: False):
    """downloads whatever is missing (2 GB, once). An interrupted download carries on where it stopped."""
    os.makedirs(folder, exist_ok=True)
    todo = [m for m in MODELS.values() if not os.path.exists(os.path.join(folder, m[0]))]
    total = sum(m[1] for m in todo)
    done = 0
    for name, size, sha, url in todo:
        path = os.path.join(folder, name)
        part = path + '.part'
        for attempt in range(8):
            have = os.path.getsize(part) if os.path.exists(part) else 0
            if have >= size:
                break
            try:
                req = urllib.request.Request(url, headers={'User-Agent': 'Padwork', 'Range': f'bytes={have}-'})
                with urllib.request.urlopen(req, timeout=60) as r, open(part, 'ab' if r.status == 206 else 'wb') as f:
                    if r.status != 206:
                        have = 0
                    while True:
                        if stopped():
                            raise Stopped()
                        b = r.read(1 << 20)
                        if not b:
                            break
                        f.write(b)
                        have += len(b)
                        tell((done + have) / total, f'Getting the splitter, one time only: {(done + have) / 1e9:.2f} of {total / 1e9:.2f} GB')
            except (OSError, ValueError) as e:
                if attempt == 7:
                    raise RuntimeError(f'Could not download the splitter ({e}). Check the internet connection and try again; it carries on where it stopped.')
                time.sleep(2 + 3 * attempt)
        h = hashlib.sha256()
        with open(part, 'rb') as f:
            for b in iter(lambda: f.read(1 << 22), b''):
                h.update(b)
        if h.hexdigest() != sha:
            os.remove(part)
            raise RuntimeError(f'The downloaded file {name} was damaged. Please try again.')
        os.replace(part, path)
        done += size


def pick_device():
    import torch
    if torch.cuda.is_available():
        mem = torch.cuda.get_device_properties(0).total_memory / 1e9
        if mem > 3.5:
            return 'cuda', torch.cuda.get_device_name(0)
    return 'cpu', f'processor ({os.cpu_count()} threads)'


def _load(folder, key):
    import torch
    sd = torch.load(os.path.join(folder, MODELS[key][0]), map_location='cpu', weights_only=(key == 'instruments'), mmap=True)
    return sd.get('state_dict', sd) if isinstance(sd, dict) else sd


def _windows(n, chunk, hop):
    """overlapping stretches of the song with cross-fades that add up to one"""
    fade = chunk - hop
    env = np.ones(chunk, 'f4')
    up = np.linspace(0, 1, fade + 2, dtype='f4')[1:-1]
    env[:fade] = up
    env[-fade:] = up[::-1]
    out, s = [], 0
    while True:
        last = s + chunk >= n
        e = env.copy()
        if s == 0:
            e[:fade] = 1
        if last:
            e[-fade:] = 1
        out.append((s, e))
        if last:
            return out
        s += hop


def split(mix, folder, tell=lambda *_: None, stopped=lambda: False, quick=False, device=None):
    """mix: (2, samples) float32 44.1 kHz. Returns dict: layers name -> audio, plus the drum parts and instrument map."""
    import torch
    from .nets import INSTRUMENTS53, BandSplit, FourLayer, KitNet
    torch.set_grad_enabled(False)
    dev = device or pick_device()[0]
    cuda = dev == 'cuda'
    n = mix.shape[1]
    level = 0.9 / max(1e-4, float(np.abs(mix).max()))
    x = (mix * level).astype('f4')
    I = {k: i for i, k in enumerate(INSTRUMENTS53)}
    t0 = time.time()
    W1 = [] if quick else _windows(n, FourLayer.chunk, int(FourLayer.chunk * 0.75))
    W2 = _windows(n, 441000, int(441000 * (0.85 if quick else 0.75)))
    W3 = _windows(n, KitNet.chunk, int(KitNet.chunk * (0.8 if quick else 0.6)))
    cost = [len(W1) * 11.0 * 2.9, len(W2) * 10.0 * 4.6, len(W3) * 2.96 * 1.15]
    whole, spent = sum(cost), 0.0

    def step(c, text):
        nonlocal spent
        spent += c
        if stopped():
            raise Stopped()
        f = spent / whole
        el = time.time() - t0
        left = el / f * (1 - f) if spent > 0 and el > 4 else None
        tell(f, text, left)

    fast = [cuda]                                           # half precision on the card, as long as it behaves

    def careful(f, *a):
        if fast[0]:
            try:
                with torch.autocast('cuda', dtype=torch.float16):
                    y = f(*a)
                if all(bool(torch.isfinite(torch.view_as_real(q) if q.is_complex() else q).all()) for q in (y if isinstance(y, tuple) else (y,))):
                    return y
            except torch.cuda.OutOfMemoryError:
                raise
            except RuntimeError:
                fast[0] = False
        return f(*a)

    def run(net, y):
        return careful(net, y)

    # 1. four broad layers
    four = None
    if W1:
        tell(0, 'Splitting the song into drums, bass, vocals and instruments', None)
        net = FourLayer()
        net.load_state_dict(_load(folder, 'four'))
        net.eval().to(dev)
        four = np.zeros((3, 2, n), 'f4')                    # drums, bass, vocals
        for s, e in W1:
            c = np.zeros((2, FourLayer.chunk), 'f4')
            seg = x[:, s:s + FourLayer.chunk]
            c[:, :seg.shape[1]] = seg
            y = run(net, torch.from_numpy(c)[None].to(dev))[0].float().cpu().numpy()
            four[:, :, s:s + seg.shape[1]] += y[[0, 1, 3], :, :seg.shape[1]] * e[:seg.shape[1]]
            step(cost[0] / len(W1), 'Splitting the song into drums, bass, vocals and instruments')
        del net
    # 2. fifty-three instruments
    net = BandSplit(53)
    net.load_state_dict(_load(folder, 'instruments'), strict=False, assign=True)
    net.ready(dev)
    names = ['drums', 'bass', 'vocal', 'lead', 'back', 'kick', 'snare', 'toms', 'hats', 'perc']
    A = {k: np.zeros((2, n), 'f4') for k in names}
    frames = 1 + int(np.ceil(n / 512))
    fam = {f: np.zeros((1025, frames), 'f4') for f in FAMILIES}
    famw = np.zeros(frames, 'f4')
    active = None
    order = list(range(len(W2)))
    scan = set(order[::max(1, len(order) // 6)][:8])        # a few stretches first, to see which instruments there are
    heard = np.zeros(53)
    must = [I[k] for k in ('drums', 'bass', 'vocal', 'lead-vocal', 'back-vocal', 'kick', 'snare', 'toms', 'hh', 'percussion',
                           'congas', 'tambourine', 'timpani', 'triangle')]
    size = 441000
    for q in sorted(order, key=lambda k: (k not in scan, k)):
        s, e = W2[q]
        if active is None and q not in scan:
            active = set(must) | {i for i in range(53) if heard[i] > 10 ** (-3.4)}
        c = np.zeros((2, size), 'f4')
        seg = x[:, s:s + size]
        m = seg.shape[1]
        c[:, :m] = seg
        spec, feats = careful(net.trunk, torch.from_numpy(c).to(dev))
        spec = spec.to(torch.complex64)
        base = float((spec.abs() ** 2).sum()) + 1e-6

        def one(i):
            return careful(net.head, i, feats).to(torch.complex64) * spec
        want = range(53) if active is None else sorted(active)
        got = {}
        for i in want:
            if active is None or i in must or INSTRUMENTS53[i] in SDR:
                Z = one(i)
                if active is None:
                    heard[i] = max(heard[i], float((Z.abs() ** 2).sum()) / base)
                got[INSTRUMENTS53[i]] = Z
        P = lambda k: (got[k].abs() ** 2).sum(0) if k in got else 0
        V = got['vocal']
        a, b = P('lead-vocal'), P('back-vocal')
        share = a / (a + b + 1e-9)
        outs = {'drums': got['drums'], 'bass': got['bass'], 'vocal': V, 'lead': V * share, 'back': V * (1 - share),
                'kick': got['kick'], 'snare': got['snare'], 'toms': got['toms'], 'hats': got['hh']}
        perc = [got[k] for k in ('percussion', 'congas', 'tambourine', 'timpani', 'triangle') if k in got]
        st = torch.stack(perc)
        outs['perc'] = torch.gather(st, 0, st.abs().argmax(0, keepdim=True))[0]
        Y = net.to_audio(torch.cat([outs[k] for k in names]), size).float().cpu().numpy().reshape(len(names), 2, size)
        for k, y in zip(names, Y):
            A[k][:, s:s + m] += y[:, :m] * e[:m]
        # how strongly every instrument family is heard at every pitch and moment
        fa = int(round(s / 512))
        T = spec.shape[-1]
        w = np.interp(np.arange(T) * 512, np.arange(size), e).astype('f4')
        t1 = min(T, frames - fa)
        bow = P('bowed_strings')
        for f, ks in FAMILIES.items():
            best = None
            for k in ks:
                if k in got:
                    v = P(k)
                    if k == 'strings':
                        v = torch.clamp(v - 1.5 * bow, min=0)
                    v = v * trust(k)
                    best = v if best is None else torch.maximum(best, v)
            if best is not None:
                fam[f][:, fa:fa + t1] += best.float().cpu().numpy()[:, :t1] * w[:t1]
        famw[fa:fa + t1] += w[:t1]
        step(cost[1] / len(W2), 'Finding every instrument')
        del got, outs, Y
    for f in fam:
        fam[f] /= np.maximum(famw, 1e-3)
    del net
    if cuda:
        torch.cuda.empty_cache()
    if four is not None:                                    # two opinions are better than one
        drums = 0.55 * four[0] + 0.45 * A['drums']
        bass = 0.45 * four[1] + 0.55 * A['bass']
        voc = 0.35 * four[2] + 0.65 * A['vocal']
    else:
        drums, bass, voc = A['drums'], A['bass'], A['vocal']
    rest = x - drums - bass - voc
    # 3. the drum kit
    kit = None
    if db(power(drums) / (power(x) + 1e-12)) > -38:
        net = KitNet()
        net.load_state_dict(_load(folder, 'kit'))
        net.eval().to(dev)
        kit = np.zeros((6, 2, n), 'f4')
        for s, e in W3:
            seg = drums[:, s:s + KitNet.chunk]
            m = seg.shape[1]
            if np.abs(seg).max() > 1e-4:
                c = np.zeros((2, KitNet.chunk), 'f4')
                c[:, :m] = seg
                y = run(net, torch.from_numpy(c)[None].to(dev))[0].float().cpu().numpy()
                kit[..., s:s + m] += y[..., :m] * e[:m]
            step(cost[2] / len(W3), 'Taking the drum kit apart')
        del net
        if cuda:
            torch.cuda.empty_cache()
        parts = _share(drums, {'kick': 0.75 * kit[0] + 0.25 * A['kick'], 'snare': 0.75 * kit[1] + 0.25 * A['snare'],
                               'toms': 0.75 * kit[2] + 0.25 * A['toms'], 'hats': 0.75 * kit[3] + 0.25 * A['hats'],
                               'ride': kit[4], 'crash': kit[5], 'perc': A['perc']})
    else:
        parts = {}
    two = _share(voc, {'lead': A['lead'], 'back': A['back']}) if db(power(A['back']) / (power(A['vocal']) + 1e-12)) > -13 else None
    k = 1.0 / level
    return dict(drums=drums * k, bass=bass * k, vocals=voc * k, rest=rest * k,
                lead=(two['lead'] if two else voc) * k, back=two['back'] * k if two else None,
                parts={p: v * k for p, v in parts.items()}, families=fam, scale=level)


def _share(x, guesses, n=2048, hop=512, block=44100 * 30):
    """divides audio between several guesses so that nothing is lost and nothing is counted twice"""
    out = {k: np.zeros_like(x) for k in guesses}
    L = x.shape[1]
    pad = n * 4
    for a in range(0, L, block):                            # in stretches, to keep memory use low
        lo, hi = max(0, a - pad), min(L, a + block + pad)
        X = stft(x[:, lo:hi], n, hop)
        P = {k: np.abs(stft(v[:, lo:hi], n, hop)) ** 2 for k, v in guesses.items()}
        tot = sum(P.values()) + 1e-12
        for k in P:
            y = istft(X * (P[k] / tot), hi - lo, n, hop)
            b = min(L, a + block)
            out[k][:, a:b] = y[:, a - lo:b - lo]
    return out
