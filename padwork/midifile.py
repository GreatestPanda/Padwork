"""Reads nothing, writes plain standard MIDI files. No library needed."""
import struct


def _varlen(n):
    out = [n & 0x7F]
    while n > 0x7F:
        n >>= 7
        out.append((n & 0x7F) | 0x80)
    return bytes(reversed(out))


def write(path, tracks, bpm=120.0, ppq=960):
    """tracks: list of dicts(name, channel, program or None, notes=[(start_seconds, end_seconds, pitch, velocity)])"""
    tick = lambda s: int(round(s * bpm / 60.0 * ppq))
    chunks = []
    tempo = int(round(60e6 / bpm))
    chunks.append(_track([(0, 0, b'\xff\x51\x03' + struct.pack('>I', tempo)[1:])]))
    for t in tracks:
        ch = t.get('channel', 0) & 15
        name = t.get('name', '').encode('latin-1', 'replace')
        ev = [(0, 0, b'\xff\x03' + _varlen(len(name)) + name)]
        if t.get('program') is not None:
            ev.append((0, 1, bytes([0xC0 | ch, t['program'] & 127])))
        for a, b, p, v in t['notes']:
            on, off = tick(a), max(tick(b), tick(a) + 1)
            v = max(1, min(127, int(round(v))))
            ev.append((on, 3, bytes([0x90 | ch, p & 127, v])))
            ev.append((off, 2, bytes([0x80 | ch, p & 127, 0])))
        chunks.append(_track(ev))
    with open(path, 'wb') as f:
        f.write(b'MThd' + struct.pack('>IHHH', 6, 1, len(chunks), ppq) + b''.join(chunks))


def _track(events):
    events.sort(key=lambda e: (e[0], e[1]))
    out, last = bytearray(), 0
    for t, _, data in events:
        out += _varlen(t - last) + data
        last = t
    out += b'\x00\xff\x2f\x00'
    return b'MTrk' + struct.pack('>I', len(out)) + bytes(out)
