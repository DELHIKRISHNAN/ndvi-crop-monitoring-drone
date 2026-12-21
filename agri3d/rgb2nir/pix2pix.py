"""Model (b): pix2pix (Isola et al., CVPR 2017): U-Net generator + 70x70 PatchGAN.

Differences from the paper (ours): L1 and GAN losses are computed only over valid pixels /
patches; at test time the generator runs in eval mode (BatchNorm running stats, no dropout),
so predictions are deterministic.
"""

from __future__ import annotations

import torch
from torch import nn


def _down(cin: int, cout: int, norm: bool = True) -> nn.Sequential:
    layers: list[nn.Module] = [nn.Conv2d(cin, cout, 4, 2, 1, bias=not norm)]
    if norm:
        layers.append(nn.BatchNorm2d(cout))
    layers.append(nn.LeakyReLU(0.2, inplace=True))
    return nn.Sequential(*layers)


def _up(cin: int, cout: int, dropout: bool) -> nn.Sequential:
    layers: list[nn.Module] = [
        nn.ConvTranspose2d(cin, cout, 4, 2, 1, bias=False),
        nn.BatchNorm2d(cout),
    ]
    if dropout:
        layers.append(nn.Dropout(0.5))
    layers.append(nn.ReLU(inplace=True))
    return nn.Sequential(*layers)


class UNetGenerator(nn.Module):
    """U-Net with `depth` stride-2 levels; input side must be divisible by 2**depth."""

    def __init__(self, in_ch: int = 3, out_ch: int = 1, ngf: int = 64, depth: int = 8):
        super().__init__()
        mult = [1, 2, 4] + [8] * (depth - 3)
        chans = [ngf * m for m in mult[:depth]]
        self.downs = nn.ModuleList(
            [_down(in_ch, chans[0], norm=False)]
            + [_down(chans[i - 1], chans[i], norm=i < depth - 1) for i in range(1, depth)]
        )
        ups = []
        for i in range(depth - 1, 0, -1):
            cin = chans[i] if i == depth - 1 else chans[i] * 2
            ups.append(_up(cin, chans[i - 1], dropout=i >= depth - 3))
        self.ups = nn.ModuleList(ups)
        self.final = nn.Sequential(nn.ConvTranspose2d(chans[0] * 2, out_ch, 4, 2, 1), nn.Tanh())
        self.depth = depth

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = []
        for d in self.downs:
            x = d(x)
            skips.append(x)
        x = skips.pop()
        for u in self.ups:
            x = torch.cat([u(x), skips.pop()], 1)
        return self.final(x)


class PatchDiscriminator(nn.Module):
    """70x70 PatchGAN on concat(RGB, NIR); outputs a logit map."""

    def __init__(self, in_ch: int = 4, ndf: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, ndf, 4, 2, 1),
            nn.LeakyReLU(0.2, True),
            nn.Conv2d(ndf, ndf * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ndf * 2),
            nn.LeakyReLU(0.2, True),
            nn.Conv2d(ndf * 2, ndf * 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ndf * 4),
            nn.LeakyReLU(0.2, True),
            nn.Conv2d(ndf * 4, ndf * 8, 4, 1, 1, bias=False),
            nn.BatchNorm2d(ndf * 8),
            nn.LeakyReLU(0.2, True),
            nn.Conv2d(ndf * 8, 1, 4, 1, 1),
        )

    def forward(self, rgb: torch.Tensor, nir: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([rgb, nir], 1))


def init_weights(m: nn.Module) -> None:
    """N(0, 0.02) init as in the pix2pix paper."""
    if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
        nn.init.normal_(m.weight, 0.0, 0.02)
        if m.bias is not None:
            nn.init.zeros_(m.bias)
    elif isinstance(m, nn.BatchNorm2d):
        nn.init.normal_(m.weight, 1.0, 0.02)
        nn.init.zeros_(m.bias)


def patch_mask(mask: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
    """Downsample the valid mask to the PatchGAN output grid (patch valid if >50% valid)."""
    m = nn.functional.adaptive_avg_pool2d(mask, logits.shape[-2:])
    return (m > 0.5).float()


def pix2pix_step(gen, disc, opt_g, opt_d, rgb, nir, mask, lambda_l1: float) -> dict[str, float]:
    from agri3d.rgb2nir.torch_data import masked_l1

    bce = nn.BCEWithLogitsLoss(reduction="none")
    fake = gen(rgb)
    # discriminator
    opt_d.zero_grad(set_to_none=True)
    lr_ = disc(rgb, nir)
    lf = disc(rgb, fake.detach())
    pm = patch_mask(mask, lr_)
    denom = pm.sum().clamp_min(1.0)
    loss_d = 0.5 * (
        (bce(lr_, torch.ones_like(lr_)) * pm).sum() / denom
        + (bce(lf, torch.zeros_like(lf)) * pm).sum() / denom
    )
    loss_d.backward()
    opt_d.step()
    # generator
    opt_g.zero_grad(set_to_none=True)
    lf = disc(rgb, fake)
    loss_gan = (bce(lf, torch.ones_like(lf)) * pm).sum() / denom
    loss_l1 = masked_l1(fake, nir, mask)
    loss_g = loss_gan + lambda_l1 * loss_l1
    loss_g.backward()
    opt_g.step()
    return {"loss_d": loss_d.item(), "loss_g_gan": loss_gan.item(), "loss_g_l1": loss_l1.item()}
