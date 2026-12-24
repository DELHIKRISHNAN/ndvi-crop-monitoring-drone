"""Model (c): conditional diffusion RGB->NIR.

DDPM training (Ho et al. 2020) with the cosine noise schedule (Nichol & Dhariwal 2021),
epsilon prediction, and DDIM sampling (Song et al. 2021). The RGB image is the condition,
concatenated to the noisy NIR as extra input channels. Small U-Net, no attention (ours).
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional


def cosine_alpha_bar(n_steps: int, s: float = 0.008) -> torch.Tensor:
    """alpha_bar_t for t = 0..T-1, from the cosine schedule; betas clipped at 0.999."""
    t = torch.arange(n_steps + 1, dtype=torch.float64) / n_steps
    f = torch.cos((t + s) / (1 + s) * math.pi / 2) ** 2
    ab = f / f[0]
    betas = (1 - ab[1:] / ab[:-1]).clamp(max=0.999)
    return torch.cumprod(1 - betas, 0).float()


def timestep_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    a = t.float()[:, None] * freqs[None]
    return torch.cat([torch.sin(a), torch.cos(a)], 1)


def _gn(c: int) -> nn.GroupNorm:
    return nn.GroupNorm(min(8, c), c)


class ResBlock(nn.Module):
    def __init__(self, cin: int, cout: int, tdim: int, dropout: float = 0.0):
        super().__init__()
        self.n1, self.c1 = _gn(cin), nn.Conv2d(cin, cout, 3, padding=1)
        self.t = nn.Linear(tdim, cout)
        self.n2, self.c2 = _gn(cout), nn.Conv2d(cout, cout, 3, padding=1)
        self.drop = nn.Dropout(dropout)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, temb):
        h = self.c1(functional.silu(self.n1(x)))
        h = h + self.t(temb)[:, :, None, None]
        h = self.c2(self.drop(functional.silu(self.n2(h))))
        return h + self.skip(x)


class CondUNet(nn.Module):
    """eps_theta(x_t, t | rgb). Input side must be divisible by 2**(len(mults)-1)."""

    def __init__(
        self,
        base: int = 64,
        mults: tuple[int, ...] = (1, 2, 4),
        cond_ch: int = 3,
        out_ch: int = 1,
        dropout: float = 0.0,
    ):
        super().__init__()
        tdim = base * 4
        self.base = base
        self.temb = nn.Sequential(nn.Linear(base, tdim), nn.SiLU(), nn.Linear(tdim, tdim))
        self.inp = nn.Conv2d(out_ch + cond_ch, base, 3, padding=1)
        chans = [base * m for m in mults]
        self.enc = nn.ModuleList()
        self.down = nn.ModuleList()
        c = base
        for i, ch in enumerate(chans):
            self.enc.append(ResBlock(c, ch, tdim, dropout))
            c = ch
            self.down.append(nn.Conv2d(c, c, 3, 2, 1) if i < len(chans) - 1 else nn.Identity())
        self.mid = nn.ModuleList([ResBlock(c, c, tdim, dropout), ResBlock(c, c, tdim, dropout)])
        self.dec = nn.ModuleList()
        self.up = nn.ModuleList()
        for i, ch in reversed(list(enumerate(chans))):
            self.dec.append(ResBlock(c + ch, ch, tdim, dropout))
            c = ch
            self.up.append(nn.Upsample(scale_factor=2, mode="nearest") if i > 0 else nn.Identity())
        self.out = nn.Sequential(_gn(c), nn.SiLU(), nn.Conv2d(c, out_ch, 3, padding=1))

    def forward(self, x_t, t, cond):
        temb = self.temb(timestep_embedding(t, self.base))
        h = self.inp(torch.cat([x_t, cond], 1))
        skips = []
        for blk, dn in zip(self.enc, self.down, strict=True):
            h = blk(h, temb)
            skips.append(h)
            h = dn(h)
        for blk in self.mid:
            h = blk(h, temb)
        for blk, up in zip(self.dec, self.up, strict=True):
            # the deepest level has no downsample, so its skip matches h directly
            h = blk(torch.cat([h, skips.pop()], 1), temb)
            h = up(h)
        return self.out(h)


class Diffusion:
    def __init__(self, n_steps: int = 1000):
        self.T = n_steps
        self.alpha_bar = cosine_alpha_bar(n_steps)

    def q_sample(self, x0, t, noise):
        ab = self.alpha_bar.to(x0.device)[t][:, None, None, None]
        return ab.sqrt() * x0 + (1 - ab).sqrt() * noise

    def loss(self, model, x0, cond, mask, generator: torch.Generator | None = None):
        from agri3d.rgb2nir.torch_data import masked_mse

        b = x0.shape[0]
        t = torch.randint(0, self.T, (b,), device=x0.device, generator=generator)
        noise = torch.randn(x0.shape, device=x0.device, generator=generator)
        return masked_mse(model(self.q_sample(x0, t, noise), t, cond), noise, mask)

    def ddim_timesteps(self, steps: int, t_start: int | None = None) -> list[int]:
        top = self.T - 1 if t_start is None else t_start
        if not 0 <= top < self.T:
            raise ValueError(f"t_start must be in [0, {self.T - 1}]")
        return sorted({int(round(x)) for x in torch.linspace(0, top, steps).tolist()}, reverse=True)

    @torch.no_grad()
    def ddim_sample(
        self,
        model,
        cond,
        steps: int = 50,
        eta: float = 0.0,
        generator: torch.Generator | None = None,
        t_start: int | None = None,
    ) -> torch.Tensor:
        """Returns x0 in [-1, 1], shape (B, 1, H, W). t_start: first (noisiest) timestep."""
        ab = self.alpha_bar.to(cond.device)
        b, _, h, w = cond.shape
        x = torch.randn((b, 1, h, w), device=cond.device, generator=generator)
        ts = self.ddim_timesteps(steps, t_start)
        for i, t in enumerate(ts):
            a_t = ab[t]
            a_prev = ab[ts[i + 1]] if i + 1 < len(ts) else torch.tensor(1.0, device=cond.device)
            eps = model(x, torch.full((b,), t, device=cond.device, dtype=torch.long), cond)
            x0 = ((x - (1 - a_t).sqrt() * eps) / a_t.sqrt()).clamp(-1, 1)
            eps = (x - a_t.sqrt() * x0) / (1 - a_t).sqrt()  # consistent with the clipped x0
            sigma = eta * ((1 - a_prev) / (1 - a_t) * (1 - a_t / a_prev)).clamp_min(0).sqrt()
            x = a_prev.sqrt() * x0 + (1 - a_prev - sigma**2).clamp_min(0).sqrt() * eps
            if eta > 0 and i + 1 < len(ts):
                x = x + sigma * torch.randn(x.shape, device=x.device, generator=generator)
        return x.clamp(-1, 1)
