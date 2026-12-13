"""Generators and discriminators.

* ``UnetGenerator``   — the reference Pix2Pix U-Net (``unet_256`` of junyanz/pytorch-CycleGAN-and-pix2pix,
                        same module names so official-style state dicts load). Used by variants A, B, C.
* ``UNetPlusGenerator`` — final UrbanMap generator, still a Pix2Pix U-Net encoder/decoder with skips, plus:
     - residual blocks at every scale        (He et al. 2016; Zhang et al. 2018 "Road extraction by deep residual U-Net")
     - attention gates on skip connections    (Oktay et al. 2018 "Attention U-Net")
     - multi-scale context bottleneck (ASPP)  (Chen et al. 2017 DeepLabv3; D-LinkNet, Zhou et al. 2018)
     - instance normalisation (per-image statistics -> robustness to colour / sensor shift on external imagery)
* ``NLayerDiscriminator`` — 70x70 PatchGAN (conditional, input = aerial ++ map), optional spectral norm.
All networks are trained from scratch (no pretrained weights), as required by the course rules.
"""
from __future__ import annotations

import functools

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm


def get_norm(kind: str):
    if kind == "batch":
        return functools.partial(nn.BatchNorm2d, affine=True, track_running_stats=True)
    if kind == "instance":
        return functools.partial(nn.InstanceNorm2d, affine=True, track_running_stats=False)
    raise ValueError(kind)


# ----------------------------------------------------------------------------------------------
# Reference Pix2Pix U-Net (identical topology & parameter names to the official implementation)
# ----------------------------------------------------------------------------------------------
class UnetSkipConnectionBlock(nn.Module):
    def __init__(self, outer_nc, inner_nc, input_nc=None, submodule=None, outermost=False,
                 innermost=False, norm_layer=nn.BatchNorm2d, use_dropout=False):
        super().__init__()
        self.outermost = outermost
        use_bias = (norm_layer.func if isinstance(norm_layer, functools.partial) else norm_layer) == nn.InstanceNorm2d
        if input_nc is None:
            input_nc = outer_nc
        downconv = nn.Conv2d(input_nc, inner_nc, 4, 2, 1, bias=use_bias)
        downrelu = nn.LeakyReLU(0.2, True)
        downnorm = norm_layer(inner_nc)
        uprelu = nn.ReLU(True)
        upnorm = norm_layer(outer_nc)
        if outermost:
            upconv = nn.ConvTranspose2d(inner_nc * 2, outer_nc, 4, 2, 1)
            model = [downconv] + [submodule] + [uprelu, upconv, nn.Tanh()]
        elif innermost:
            upconv = nn.ConvTranspose2d(inner_nc, outer_nc, 4, 2, 1, bias=use_bias)
            model = [downrelu, downconv] + [uprelu, upconv, upnorm]
        else:
            upconv = nn.ConvTranspose2d(inner_nc * 2, outer_nc, 4, 2, 1, bias=use_bias)
            model = [downrelu, downconv, downnorm] + [submodule] + [uprelu, upconv, upnorm]
            if use_dropout:
                model += [nn.Dropout(0.5)]
        self.model = nn.Sequential(*model)

    def forward(self, x):
        if self.outermost:
            return self.model(x)
        return torch.cat([x, self.model(x)], 1)


class UnetGenerator(nn.Module):
    def __init__(self, input_nc=3, output_nc=3, num_downs=8, ngf=64, norm="batch", use_dropout=True):
        super().__init__()
        norm_layer = get_norm(norm)
        b = UnetSkipConnectionBlock(ngf * 8, ngf * 8, innermost=True, norm_layer=norm_layer)
        for _ in range(num_downs - 5):
            b = UnetSkipConnectionBlock(ngf * 8, ngf * 8, submodule=b, norm_layer=norm_layer, use_dropout=use_dropout)
        b = UnetSkipConnectionBlock(ngf * 4, ngf * 8, submodule=b, norm_layer=norm_layer)
        b = UnetSkipConnectionBlock(ngf * 2, ngf * 4, submodule=b, norm_layer=norm_layer)
        b = UnetSkipConnectionBlock(ngf, ngf * 2, submodule=b, norm_layer=norm_layer)
        self.model = UnetSkipConnectionBlock(output_nc, ngf, input_nc=input_nc, submodule=b,
                                             outermost=True, norm_layer=norm_layer)
        self.min_multiple = 2 ** num_downs

    def forward(self, x):
        return self.model(x)


# ----------------------------------------------------------------------------------------------
# UrbanMap final generator
# ----------------------------------------------------------------------------------------------
class ResBlock(nn.Module):
    def __init__(self, ch, norm, act="lrelu", dilation=1):
        super().__init__()
        a = nn.LeakyReLU(0.2, True) if act == "lrelu" else nn.ReLU(True)
        self.body = nn.Sequential(
            nn.Conv2d(ch, ch, 3, 1, dilation, dilation=dilation, bias=False), norm(ch), a,
            nn.Conv2d(ch, ch, 3, 1, dilation, dilation=dilation, bias=False), norm(ch),
        )
        self.act = nn.LeakyReLU(0.2, True) if act == "lrelu" else nn.ReLU(True)

    def forward(self, x):
        return self.act(x + self.body(x))


class AttentionGate(nn.Module):
    """Additive attention gate (Oktay et al., 2018): skip features x are re-weighted by a spatial
    coefficient computed from x and the decoder (gating) signal g. Suppresses road-like clutter
    (roofs, parking lots, fields) passed through skip connections."""

    def __init__(self, x_ch, g_ch, inter_ch):
        super().__init__()
        self.wx = nn.Conv2d(x_ch, inter_ch, 1, bias=False)
        self.wg = nn.Conv2d(g_ch, inter_ch, 1, bias=True)
        self.psi = nn.Conv2d(inter_ch, 1, 1, bias=True)

    def forward(self, x, g):
        if g.shape[-2:] != x.shape[-2:]:
            g = F.interpolate(g, size=x.shape[-2:], mode="bilinear", align_corners=False)
        a = torch.sigmoid(self.psi(F.relu(self.wx(x) + self.wg(g), inplace=True)))
        self.last_alpha = a.detach()
        return x * a


class ASPP(nn.Module):
    """Multi-scale context at the bottleneck: parallel dilated convs + image pooling.
    Long, thin roads need context far larger than their width (D-LinkNet idea)."""

    def __init__(self, ch, norm, rates=(1, 2, 4)):
        super().__init__()
        self.branches = nn.ModuleList([
            nn.Sequential(nn.Conv2d(ch, ch // 2, 3 if r > 1 else 1, 1, r if r > 1 else 0, dilation=r, bias=False),
                          norm(ch // 2), nn.LeakyReLU(0.2, True)) for r in rates])
        self.pool = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(ch, ch // 2, 1), nn.LeakyReLU(0.2, True))
        self.project = nn.Sequential(nn.Conv2d(ch // 2 * (len(rates) + 1), ch, 1, bias=False), norm(ch),
                                     nn.LeakyReLU(0.2, True))

    def forward(self, x):
        feats = [b(x) for b in self.branches]
        feats.append(self.pool(x).expand(-1, -1, x.shape[2], x.shape[3]))
        return self.project(torch.cat(feats, 1))


class Down(nn.Module):
    def __init__(self, cin, cout, norm, use_norm=True, res=True):
        super().__init__()
        layers = [nn.Conv2d(cin, cout, 4, 2, 1, bias=not use_norm)]
        if use_norm:
            layers.append(norm(cout))
        layers.append(nn.LeakyReLU(0.2, True))
        self.down = nn.Sequential(*layers)
        self.res = ResBlock(cout, norm) if res else nn.Identity()

    def forward(self, x):
        return self.res(self.down(x))


class Up(nn.Module):
    def __init__(self, cin, cskip, cout, norm, attention=True, dropout=0.0):
        super().__init__()
        self.up = nn.Sequential(nn.ConvTranspose2d(cin, cout, 4, 2, 1, bias=False), norm(cout), nn.ReLU(True))
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.gate = AttentionGate(cskip, cout, max(cskip // 2, 16)) if attention else None
        self.fuse = nn.Sequential(nn.Conv2d(cout + cskip, cout, 3, 1, 1, bias=False), norm(cout), nn.ReLU(True))
        self.res = ResBlock(cout, norm, act="relu")

    def forward(self, x, skip):
        x = self.drop(self.up(x))
        if self.gate is not None:
            skip = self.gate(skip, x)
        return self.res(self.fuse(torch.cat([x, skip], 1)))


class UNetPlusGenerator(nn.Module):
    """Residual Attention U-Net generator with ASPP bottleneck (5 down-samplings, 256 -> 8 px)."""

    def __init__(self, input_nc=3, output_nc=3, ngf=64, norm="instance", attention=True, aspp=True,
                 residual=True, dropout=0.3):
        super().__init__()
        n = get_norm(norm)
        c = [ngf, ngf * 2, ngf * 4, ngf * 8, ngf * 8]
        self.e1 = Down(input_nc, c[0], n, use_norm=False, res=residual)   # 1/2
        self.e2 = Down(c[0], c[1], n, res=residual)                       # 1/4
        self.e3 = Down(c[1], c[2], n, res=residual)                       # 1/8
        self.e4 = Down(c[2], c[3], n, res=residual)                       # 1/16
        self.e5 = Down(c[3], c[4], n, res=residual)                       # 1/32
        self.mid = ASPP(c[4], n) if aspp else ResBlock(c[4], n)
        self.d5 = Up(c[4], c[3], c[3], n, attention, dropout)
        self.d4 = Up(c[3], c[2], c[2], n, attention, dropout)
        self.d3 = Up(c[2], c[1], c[1], n, attention)
        self.d2 = Up(c[1], c[0], c[0], n, attention)
        self.out = nn.Sequential(nn.ConvTranspose2d(c[0], c[0] // 2, 4, 2, 1), nn.ReLU(True),
                                 nn.Conv2d(c[0] // 2, output_nc, 3, 1, 1), nn.Tanh())
        self.min_multiple = 32

    def forward(self, x):
        e1 = self.e1(x)
        e2 = self.e2(e1)
        e3 = self.e3(e2)
        e4 = self.e4(e3)
        e5 = self.e5(e4)
        m = self.mid(e5)
        d = self.d5(m, e4)
        d = self.d4(d, e3)
        d = self.d3(d, e2)
        d = self.d2(d, e1)
        return self.out(d)


# ----------------------------------------------------------------------------------------------
# PatchGAN discriminator
# ----------------------------------------------------------------------------------------------
class NLayerDiscriminator(nn.Module):
    """70x70 PatchGAN (n_layers=3). Conditional: receives concat(aerial, map) -> 6 channels."""

    def __init__(self, input_nc=6, ndf=64, n_layers=3, norm="batch", spectral=False):
        super().__init__()
        norm_layer = get_norm(norm)
        sn = spectral_norm if spectral else (lambda m: m)
        use_bias = norm == "instance"
        seq = [sn(nn.Conv2d(input_nc, ndf, 4, 2, 1)), nn.LeakyReLU(0.2, True)]
        mult = 1
        for k in range(1, n_layers):
            prev, mult = mult, min(2 ** k, 8)
            seq += [sn(nn.Conv2d(ndf * prev, ndf * mult, 4, 2, 1, bias=use_bias)), norm_layer(ndf * mult),
                    nn.LeakyReLU(0.2, True)]
        prev, mult = mult, min(2 ** n_layers, 8)
        seq += [sn(nn.Conv2d(ndf * prev, ndf * mult, 4, 1, 1, bias=use_bias)), norm_layer(ndf * mult),
                nn.LeakyReLU(0.2, True), sn(nn.Conv2d(ndf * mult, 1, 4, 1, 1))]
        self.model = nn.Sequential(*seq)

    def forward(self, x):
        return self.model(x)


def init_weights(net: nn.Module, gain: float = 0.02):
    """Pix2Pix initialisation N(0, 0.02)."""
    def f(m):
        cn = m.__class__.__name__
        if hasattr(m, "weight") and m.weight is not None and ("Conv" in cn or "Linear" in cn):
            w = getattr(m, "weight_orig", m.weight)
            nn.init.normal_(w, 0.0, gain)
            if getattr(m, "bias", None) is not None:
                nn.init.constant_(m.bias, 0.0)
        elif "Norm" in cn and getattr(m, "weight", None) is not None:
            nn.init.normal_(m.weight, 1.0, gain)
            nn.init.constant_(m.bias, 0.0)
    net.apply(f)
    return net


def build_generator(cfg: dict) -> nn.Module:
    g = cfg.get("generator", "unet_256")
    if g == "unet_256":
        net = UnetGenerator(3, 3, 8, cfg.get("ngf", 64), cfg.get("norm_g", "batch"), cfg.get("dropout", True))
    elif g == "unet_plus":
        net = UNetPlusGenerator(3, 3, cfg.get("ngf", 64), cfg.get("norm_g", "instance"),
                                attention=cfg.get("attention", True), aspp=cfg.get("aspp", True),
                                residual=cfg.get("residual", True), dropout=cfg.get("dropout_p", 0.3))
    else:
        raise ValueError(f"unknown generator {g}")
    return init_weights(net)


def build_discriminator(cfg: dict) -> nn.Module:
    return init_weights(NLayerDiscriminator(6, cfg.get("ndf", 64), cfg.get("n_layers_d", 3),
                                            cfg.get("norm_d", "batch"), cfg.get("spectral_d", False)))


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())
