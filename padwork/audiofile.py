"""Opens any common music file (mp3, m4a, flac, wav, ogg, opus, wma, aiff...) as 44.1 kHz stereo."""
import numpy as np
from .dsp import SR

KINDS = ('.mp3', '.m4a', '.aac', '.flac', '.wav', '.ogg', '.opus', '.wma', '.aif', '.aiff', '.mp4', '.alac', '.webm', '.mka')


def load(path):
    """returns (audio (2, samples) float32, dict(title, artist))"""
    if path.lower().endswith('.m4p'):
        raise RuntimeError('This is a copy-protected iTunes file, which no other program can open.')
    tags = {}
    try:
        import av
        with av.open(path) as f:
            tags = {k.lower(): v for k, v in dict(f.metadata).items()}
            st = next((s for s in f.streams if s.type == 'audio'), None)
            if st is None:
                raise RuntimeError('There is no sound in this file.')
            tags = {**{k.lower(): v for k, v in dict(st.metadata).items()}, **tags}
            rs = av.AudioResampler(format='fltp', layout='stereo', rate=SR)
            out = []
            for packet in f.demux(st):
                try:
                    frames = packet.decode()
                except av.error.InvalidDataError:           # a scratch in the file: skip that bit, keep the rest
                    continue
                for frame in frames:
                    frame.pts = None
                    out += [q.to_ndarray() for q in rs.resample(frame)]
            out += [q.to_ndarray() for q in rs.resample(None)]
        if not out:
            raise RuntimeError('This file could not be read. Does it play in other programs?')
        x = np.concatenate(out, 1).astype('f4')
    except ImportError:
        import soundfile as sf
        from scipy.signal import resample_poly
        y, r = sf.read(path, always_2d=True, dtype='float32')
        x = y.T[:2] if y.shape[1] > 1 else np.repeat(y.T, 2, 0)
        if r != SR:
            g = np.gcd(r, SR)
            x = resample_poly(x, SR // g, r // g, axis=1).astype('f4')
    if x.shape[1] < SR:
        raise RuntimeError('This file is shorter than a second.')
    return np.ascontiguousarray(np.nan_to_num(x)), dict(title=tags.get('title') or '', artist=tags.get('artist') or '')
