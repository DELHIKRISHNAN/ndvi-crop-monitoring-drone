import numpy as np
import pytest
import torch

from agri3d.analysis.diffusion_start_check import brightness_row, centre_crop, pick_tiles
from agri3d.rgb2nir.datasets import Tile
from agri3d.rgb2nir.diffusion import Diffusion


def _tile(n=16):
    rng = np.random.default_rng(0)
    return Tile("F_0", rng.random((n, n, 3)), rng.random((n, n)) * 0.5, np.ones((n, n), bool))


def test_centre_crop():
    t = _tile()
    c = centre_crop(t, 8)
    assert c.rgb.shape == (8, 8, 3) and np.array_equal(c.nir, t.nir[4:12, 4:12])


def test_brightness_row_separates_offset():
    t = _tile()
    r = brightness_row(t.nir + 0.2, t)
    assert r["nir_bias"] == pytest.approx(0.2) and r["nir_mae"] == pytest.approx(0.2)
    assert r["nir_mae_offset_removed"] == pytest.approx(0)


def test_pick_tiles_one_per_field_and_seeded():
    tiles = [f"F{i}_{j}" for i in range(6) for j in range(4)]
    p = pick_tiles(tiles, 4, 0)
    assert len({x.split("_")[0] for x in p}) == 4 and p == pick_tiles(tiles, 4, 0)


def test_start_timestep():
    d = Diffusion(1000)
    assert d.ddim_timesteps(50)[0] == 999 and d.ddim_timesteps(50, 939)[0] == 939
    with pytest.raises(ValueError):
        d.ddim_timesteps(50, 1000)


def test_default_start_is_unchanged():
    def net(x, t, c):
        return 0.5 * x

    d, cond = Diffusion(1000), torch.zeros(1, 3, 8, 8)
    a, b = (
        d.ddim_sample(net, cond, 5, generator=torch.Generator().manual_seed(0), t_start=s)
        for s in (None, 999)
    )
    assert torch.equal(a, b)
