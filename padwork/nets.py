"""The two neural networks Padwork uses, written out plainly so nothing else is needed but PyTorch.

BandSplit  - the "53 instrument" splitter (BS-RoFormer; weights by ZFTurbo and the MVSep team, MIT licence).
KitNet     - the drum-kit splitter (TFC-TDF v3 / MDX23C; weights by aufr33 and jarredou).

Both take stereo audio at 44.1 kHz and return one stereo track per instrument.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

BANDS = (2,) * 24 + (4,) * 12 + (12,) * 8 + (24,) * 8 + (48,) * 8 + (128, 129)

INSTRUMENTS53 = ['accordion', 'acoustic-guitar', 'back-vocal', 'banjo', 'bass', 'bassoon', 'bells', 'bowed_strings',
                 'brass', 'cello', 'clarinet', 'congas', 'digital-piano', 'dobro', 'double-bass', 'drums',
                 'electric-guitar', 'flute', 'french-horn', 'glockenspiel', 'guitar', 'harmonica', 'harp',
                 'harpsichord', 'hh', 'keys', 'kick', 'lead-vocal', 'mandolin', 'marimba', 'oboe', 'organ',
                 'percussion', 'piano', 'saxophone', 'sitar', 'snare', 'strings', 'synth', 'tambourine', 'timpani',
                 'toms', 'triangle', 'trombone', 'trumpet', 'tuba', 'ukulele', 'viola', 'violin', 'vocal', 'wind',
                 'wind-chimes', 'woodwind']


class RMSNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.scale = dim ** 0.5
        self.gamma = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return x / torch.linalg.vector_norm(x, dim=-1, keepdim=True).clamp_min(1e-12) * (self.gamma * self.scale)


class Attention(nn.Module):
    def __init__(self, dim, heads, dim_head):
        super().__init__()
        self.heads = heads
        inner = heads * dim_head
        self.norm = RMSNorm(dim)
        self.to_qkv = nn.Linear(dim, inner * 3, bias=False)
        self.to_gates = nn.Linear(dim, heads)
        self.to_out = nn.Sequential(nn.Linear(inner, dim, bias=False), nn.Identity())

    def forward(self, x, rot):
        x = self.norm(x)
        b, n, _ = x.shape
        q, k, v = self.to_qkv(x).view(b, n, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        cos, sin = rot
        out = F.scaled_dot_product_attention(_rotate(q, cos, sin), _rotate(k, cos, sin), v)
        out = out * self.to_gates(x).transpose(1, 2).unsqueeze(-1).sigmoid()
        return self.to_out(out.transpose(1, 2).reshape(b, n, -1))


def _as(p, like):
    return p.to(like.device, like.dtype, non_blocking=True)


def _rotate(x, cos, sin):
    if x.device.type == 'cpu' and x.dtype == torch.float32:  # the same in one step
        return torch.view_as_real(torch.view_as_complex(x.unflatten(-1, (-1, 2))) * torch.complex(cos, sin)).flatten(-2)
    a, b = x[..., 0::2], x[..., 1::2]
    return torch.stack((a * cos - b * sin, b * cos + a * sin), -1).flatten(-2)


class FeedForward(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(RMSNorm(dim), nn.Linear(dim, dim * 4), nn.GELU(), nn.Identity(),
                                 nn.Linear(dim * 4, dim), nn.Identity())

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    def __init__(self, dim, heads, dim_head):
        super().__init__()
        self.layers = nn.ModuleList([nn.ModuleList([Attention(dim, heads, dim_head), FeedForward(dim)])])

    def forward(self, x, rot):
        for attn, ff in self.layers:
            x = x + attn(x, rot)
            x = x + ff(x)
        return x


class MaskHead(nn.Module):
    def __init__(self, dim, widths, expand):
        super().__init__()
        self.to_freqs = nn.ModuleList([nn.Sequential(nn.Sequential(
            nn.Linear(dim, dim * expand), nn.Tanh(), nn.Linear(dim * expand, w * 2)), nn.GLU(dim=-1)) for w in widths])

    def forward(self, x):                                   # x: time, band, dim
        return torch.cat([m(x[:, i]) for i, m in enumerate(self.to_freqs)], -1)


class BandSplit(nn.Module):
    """One shared trunk, then a small head per instrument. Heads can be run one at a time to save memory."""
    n_fft, hop = 2048, 512

    def __init__(self, stems, dim=256, depth=12, heads=8, dim_head=64, expand=2):
        super().__init__()
        widths = [b * 4 for b in BANDS]
        self.widths, self.dim_head, self.stems = widths, dim_head, stems
        self.band_split = nn.Module()
        self.band_split.to_features = nn.ModuleList([nn.Sequential(RMSNorm(w), nn.Linear(w, dim)) for w in widths])
        self.layers = nn.ModuleList([nn.ModuleList([Block(dim, heads, dim_head), Block(dim, heads, dim_head)])
                                     for _ in range(depth)])
        self.final_norm = RMSNorm(dim)
        self.mask_estimators = nn.ModuleList([MaskHead(dim, widths, expand) for _ in range(stems)])

    def rot(self, n, like):
        f = 1.0 / (10000 ** (torch.arange(0, self.dim_head, 2, device=like.device).float() / self.dim_head))
        a = torch.arange(n, device=like.device).float()[:, None] * f[None]
        return a.cos().to(like.dtype), a.sin().to(like.dtype)

    def ready(self, device):
        """trunk in full precision on the device; the heads stay in half precision in main memory"""
        for m in (self.band_split, self.layers, self.final_norm):
            m.to(device, torch.float32)
        return self.eval()

    def window(self, dev):
        return torch.hann_window(self.n_fft, device=dev)

    def trunk(self, audio):
        """audio: (2, samples) -> spectrogram (freq, channel, time) complex, features (time, band, dim)"""
        spec = torch.stft(audio, self.n_fft, self.hop, window=self.window(audio.device), return_complex=True)
        z = torch.view_as_real(spec).permute(2, 1, 0, 3).flatten(1)      # time, (freq, channel, re/im)
        x = torch.stack([m(p) for m, p in zip(self.band_split.to_features, z.split(self.widths, -1))], 1)
        rt, rf = self.rot(x.shape[0], x), self.rot(x.shape[1], x)
        for along_time, along_freq in self.layers:
            x = along_time(x.transpose(0, 1), rt).transpose(0, 1)
            x = along_freq(x, rf)
        return spec, self.final_norm(x)

    def head(self, i, feats):
        """complex mask for instrument i, shaped like the spectrogram (channel, freq, time)"""
        h = self.mask_estimators[i]
        m = torch.cat([F.glu(F.linear(torch.tanh(F.linear(feats[:, b], _as(s[0][0].weight, feats), _as(s[0][0].bias, feats))),
                                      _as(s[0][2].weight, feats), _as(s[0][2].bias, feats)), -1)
                       for b, s in enumerate(h.to_freqs)], -1).float()      # heads stay half-size in memory until used
        t = m.shape[0]
        return torch.view_as_complex(m.view(t, -1, 2, 2).contiguous()).permute(2, 1, 0)

    def to_audio(self, spec, length):
        return torch.istft(spec, self.n_fft, self.hop, window=self.window(spec.device), length=length)


# ---------------------------------------------------------------- drum kit network

class _TfcTdf(nn.Module):
    def __init__(self, in_c, c, n, f, bn):
        super().__init__()
        self.blocks = nn.ModuleList()
        N = lambda ch: nn.InstanceNorm2d(ch, affine=True)
        for _ in range(n):
            b = nn.Module()
            b.tfc1 = nn.Sequential(N(in_c), nn.GELU(), nn.Conv2d(in_c, c, 3, 1, 1, bias=False))
            b.tdf = nn.Sequential(N(c), nn.GELU(), nn.Linear(f, f // bn, bias=False),
                                  N(c), nn.GELU(), nn.Linear(f // bn, f, bias=False))
            b.tfc2 = nn.Sequential(N(c), nn.GELU(), nn.Conv2d(c, c, 3, 1, 1, bias=False))
            b.shortcut = nn.Conv2d(in_c, c, 1, 1, 0, bias=False)
            self.blocks.append(b)
            in_c = c

    def forward(self, x):
        for b in self.blocks:
            s = b.shortcut(x)
            x = b.tfc1(x)
            x = x + b.tdf(x)
            x = b.tfc2(x) + s
        return x


class _Scale(nn.Module):
    def __init__(self, in_c, out_c, up):
        super().__init__()
        conv = nn.ConvTranspose2d if up else nn.Conv2d
        self.conv = nn.Sequential(nn.InstanceNorm2d(in_c, affine=True), nn.GELU(),
                                  conv(in_c, out_c, kernel_size=(2, 2), stride=(2, 2), bias=False))

    def forward(self, x):
        return self.conv(x)


class KitNet(nn.Module):
    names = ['kick', 'snare', 'toms', 'hh', 'ride', 'crash']
    n_fft, hop, dim_f, chunk = 2048, 512, 1024, 130560

    def __init__(self, scales=5, blocks=2, c=128, g=128, bn=4, sub=4):
        super().__init__()
        self.sub = sub
        dim_c, f = sub * 4, self.dim_f // sub
        self.first_conv = nn.Conv2d(dim_c, c, 1, 1, 0, bias=False)
        self.encoder_blocks, self.decoder_blocks = nn.ModuleList(), nn.ModuleList()
        for _ in range(scales):
            b = nn.Module()
            b.tfc_tdf = _TfcTdf(c, c, blocks, f, bn)
            b.downscale = _Scale(c, c + g, False)
            f //= 2
            c += g
            self.encoder_blocks.append(b)
        self.bottleneck_block = _TfcTdf(c, c, blocks, f, bn)
        for _ in range(scales):
            b = nn.Module()
            b.upscale = _Scale(c, c - g, True)
            f *= 2
            c -= g
            b.tfc_tdf = _TfcTdf(2 * c, c, blocks, f, bn)
            self.decoder_blocks.append(b)
        self.final_conv = nn.Sequential(nn.Conv2d(c + dim_c, c, 1, 1, 0, bias=False), nn.GELU(),
                                        nn.Conv2d(c, len(self.names) * dim_c, 1, 1, 0, bias=False))

    def forward(self, audio):                               # batch, 2, samples
        b, ch, n = audio.shape
        win = torch.hann_window(self.n_fft, device=audio.device)
        z = torch.stft(audio.reshape(-1, n), self.n_fft, self.hop, window=win, return_complex=True)
        t = z.shape[-1]
        x = torch.view_as_real(z).permute(0, 3, 1, 2).reshape(b, ch * 2, -1, t)[:, :, :self.dim_f]
        k = self.sub
        x = x.reshape(b, ch * 2, k, self.dim_f // k, t).reshape(b, ch * 2 * k, self.dim_f // k, t)
        x = x.to(self.first_conv.weight.dtype)
        mix = x
        first = x = self.first_conv(x)
        x = x.transpose(-1, -2)
        skips = []
        for blk in self.encoder_blocks:
            x = blk.tfc_tdf(x)
            skips.append(x)
            x = blk.downscale(x)
        x = self.bottleneck_block(x)
        for blk in self.decoder_blocks:
            x = blk.tfc_tdf(torch.cat([blk.upscale(x), skips.pop()], 1))
        x = x.transpose(-1, -2) * first
        x = self.final_conv(torch.cat([mix, x], 1)).float()
        s = len(self.names)
        x = x.reshape(b, s, ch, 2, self.dim_f, t)
        x = F.pad(x, (0, 0, 0, self.n_fft // 2 + 1 - self.dim_f))
        x = torch.view_as_complex(x.permute(0, 1, 2, 4, 5, 3).contiguous())
        y = torch.istft(x.reshape(-1, x.shape[-2], t), self.n_fft, self.hop, window=win, length=n)
        return y.reshape(b, s, ch, n)


# ---------------------------------------------------------------- four-layer network (SCNet XL)

class _ConvRes(nn.Module):
    def __init__(self, ch, depth, compress=4, k=3):
        super().__init__()
        h = ch // compress
        self.layers = nn.ModuleList([nn.Sequential(
            nn.GroupNorm(1, ch), nn.Conv1d(ch, h * 2, k, padding=k // 2), nn.GLU(1),
            nn.Conv1d(h, h, k, padding=k // 2, groups=h), nn.GroupNorm(1, h), nn.SiLU(), nn.Conv1d(h, ch, 1))
            for _ in range(depth)])

    def forward(self, x):
        for m in self.layers:
            x = x + m(x)
        return x


class _Down(nn.Module):
    def __init__(self, a, b, cfg, depths):
        super().__init__()
        self.cfg = cfg
        self.SDlayer = nn.Module()
        self.SDlayer.convs = nn.ModuleList([nn.Conv2d(a, b, (k, 1), (s, 1)) for _, s, k in cfg])
        self.conv_modules = nn.ModuleList([_ConvRes(b, d) for d in depths])
        self.globalconv = nn.Conv2d(b, b, 3, 1, 1)

    def forward(self, x):
        n = x.shape[2]
        r0, r1 = self.cfg[0][0], self.cfg[1][0]
        cuts = [0, -int(-n * r0 // 1), -int(-n * (r0 + r1) // 1), n]
        outs, orig = [], []
        for conv, res, (_, s, k), lo, hi in zip(self.SDlayer.convs, self.conv_modules, self.cfg, cuts, cuts[1:]):
            y = x[:, :, lo:hi]
            orig.append(hi - lo)
            pad = k - s if s == 1 else (s - (hi - lo) % s) % s
            y = conv(F.pad(y, (0, 0, pad // 2, pad - pad // 2)))
            b, c, f, t = y.shape
            outs.append(F.gelu(res(y.permute(0, 2, 1, 3).reshape(-1, c, t)).view(b, f, c, t).permute(0, 2, 1, 3)))
        full = torch.cat(outs, 2)
        return self.globalconv(full), full, [o.shape[2] for o in outs], orig


class _Fuse(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.conv = nn.Conv2d(ch * 2, ch * 2, 3, 1, 1)

    def forward(self, x, skip):
        return F.glu(self.conv((x + skip).repeat(1, 2, 1, 1)), dim=1)


class _Up(nn.Module):
    def __init__(self, a, b, cfg):
        super().__init__()
        self.convtrs = nn.ModuleList([nn.ConvTranspose2d(a, b, (k, 1), (s, 1)) for _, s, k in cfg])

    def forward(self, x, lengths, orig):
        cuts = [0, lengths[0], lengths[0] + lengths[1], x.shape[2]]
        outs = []
        for conv, lo, hi, n in zip(self.convtrs, cuts, cuts[1:], orig):
            y = conv(x[:, :, lo:hi])
            d = abs(n - y.shape[2]) // 2
            outs.append(y[:, :, d:d + n])
        return torch.cat(outs, 2)


class _DualPath(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.lstm_layers = nn.ModuleList([nn.LSTM(d, d, batch_first=True, bidirectional=True) for _ in range(2)])
        self.linear_layers = nn.ModuleList([nn.Linear(d * 2, d) for _ in range(2)])
        self.norm_layers = nn.ModuleList([nn.GroupNorm(1, d) for _ in range(2)])

    def forward(self, x):
        b, c, f, t = x.shape
        y = self.norm_layers[0](x).transpose(1, 3).reshape(b * t, f, c)
        y = self.linear_layers[0](self.lstm_layers[0](y)[0])
        x = x + y.view(b, t, f, c).transpose(1, 3)
        y = self.norm_layers[1](x).permute(0, 2, 3, 1).reshape(b * f, t, c)
        y = self.linear_layers[1](self.lstm_layers[1](y)[0])
        return x + y.view(b, f, t, c).permute(0, 3, 1, 2)


class FourLayer(nn.Module):
    """SCNet XL IHF - drums, bass, other, vocals (weights by ZFTurbo, MIT licence)."""
    names = ['drums', 'bass', 'other', 'vocals']
    n_fft, hop, chunk = 4096, 1024, 485100
    dims = (4, 64, 128, 256)

    def __init__(self, cfg=((.230, 1, 3), (.370, 4, 4), (.400, 4, 4)), depths=(3, 3, 3), paths=8):
        super().__init__()
        d = self.dims
        self.encoder = nn.ModuleList([_Down(d[i], d[i + 1], cfg, depths) for i in range(3)])
        self.decoder = nn.ModuleList([nn.Sequential(_Fuse(d[i + 1]), _Up(d[i + 1], d[i] if i else d[0] * 4, cfg))
                                      for i in (2, 1, 0)])
        self.separation_net = nn.Module()
        self.separation_net.dp_modules = nn.ModuleList([_DualPath(d[-1] * (1 + i % 2)) for i in range(paths)])

    def forward(self, audio):                               # batch, 2, samples
        b, ch, n = audio.shape
        pad = self.hop - n % self.hop
        if (n + pad) // self.hop % 2 == 0:
            pad += self.hop
        win = torch.ones(self.n_fft, device=audio.device)
        kw = dict(n_fft=self.n_fft, hop_length=self.hop, window=win, normalized=True)
        z = torch.stft(F.pad(audio, (0, pad)).reshape(b * ch, -1), return_complex=True, **kw)
        fr, t = z.shape[1:]
        x = torch.view_as_real(z).permute(0, 3, 1, 2).reshape(b, ch * 2, fr, t)
        keep = []
        for enc in self.encoder:
            x, *rest = enc(x)
            keep.append(rest)
        for i, m in enumerate(self.separation_net.dp_modules):
            x = m(x)
            x = x.float()
            if i % 2 == 0:
                x = torch.fft.rfft(x, dim=3, norm='ortho')
                x = torch.cat([x.real, x.imag], 1)
            else:
                re, im = x.chunk(2, 1)
                x = torch.fft.irfft(torch.complex(re, im), dim=3, norm='ortho')
        for fuse, up in self.decoder:
            skip, lengths, orig = keep.pop()
            x = up(fuse(x, skip), lengths, orig)
        x = x.reshape(b * 4 * ch, 2, fr, t).permute(0, 2, 3, 1).float().contiguous()
        y = torch.istft(torch.view_as_complex(x), **kw)
        return y.reshape(b, 4, ch, -1)[..., :n]
