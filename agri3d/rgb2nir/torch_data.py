"""PyTorch dataset: seeded random 256x256 crops + flips. Tensors are scaled to [-1, 1]."""

from __future__ import annotations

import zlib
from collections.abc import Callable, Iterator

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from agri3d.rgb2nir.datasets import Tile, load_tile


def to_tensors(rgb: np.ndarray, nir: np.ndarray, valid: np.ndarray):
    x = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1))) * 2 - 1
    y = torch.from_numpy(np.ascontiguousarray(nir[None])) * 2 - 1
    m = torch.from_numpy(np.ascontiguousarray(valid[None].astype(np.float32)))
    return x.float(), y.float(), m


class TileCropDataset(Dataset):
    """Item i in epoch e always yields the same crop for a given seed (reproducible)."""

    def __init__(
        self,
        names: list[str],
        crop: int,
        seed: int,
        loader: Callable[[str], Tile] = load_tile,
        augment: bool = True,
    ):
        self.names, self.crop, self.seed, self.loader, self.augment = (
            names,
            crop,
            seed,
            loader,
            augment,
        )
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.names)

    def __getitem__(self, i: int):
        t = self.loader(self.names[i])
        rng = np.random.default_rng([self.seed, self.epoch, zlib.crc32(self.names[i].encode())])
        h, w = t.nir.shape
        c = min(self.crop, h, w)
        r0, c0 = rng.integers(0, h - c + 1), rng.integers(0, w - c + 1)
        rgb, nir, valid = (a[r0 : r0 + c, c0 : c0 + c] for a in (t.rgb, t.nir, t.valid))
        if self.augment:
            if rng.random() < 0.5:
                rgb, nir, valid = rgb[:, ::-1], nir[:, ::-1], valid[:, ::-1]
            if rng.random() < 0.5:
                rgb, nir, valid = rgb[::-1], nir[::-1], valid[::-1]
        return to_tensors(rgb, nir, valid)


def infinite_batches(
    ds: TileCropDataset, batch_size: int, seed: int, num_workers: int = 0, start_epoch: int = 0
) -> Iterator[tuple[int, tuple[torch.Tensor, ...]]]:
    epoch = start_epoch
    while True:
        ds.set_epoch(epoch)
        g = torch.Generator().manual_seed(seed + epoch)
        dl = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=True,
            generator=g,
            drop_last=True,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
        )
        for batch in dl:
            yield epoch, batch
        epoch += 1


def masked_l1(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return (torch.abs(pred - target) * mask).sum() / mask.sum().clamp_min(1.0)


def masked_mse(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return (((pred - target) ** 2) * mask).sum() / mask.sum().clamp_min(1.0)
