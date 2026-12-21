"""CPU smoke tests with tiny networks; real training runs in the Colab notebook."""

import numpy as np
import pytest
import torch

from agri3d.rgb2nir.datasets import Tile
from agri3d.rgb2nir.diffusion import CondUNet, Diffusion, cosine_alpha_bar
from agri3d.rgb2nir.pix2pix import PatchDiscriminator, UNetGenerator, patch_mask
from agri3d.rgb2nir.torch_data import TileCropDataset, masked_l1, to_tensors
from agri3d.rgb2nir.torch_models import build, load_predict_fn, make_predict_fn
from agri3d.rgb2nir.train_torch import train


def _loader(name):
    rng = np.random.default_rng(sum(map(ord, name)))
    rgb = rng.random((64, 64, 3)).astype(np.float32)
    valid = np.ones((64, 64), bool)
    valid[:, :8] = False
    return Tile(name, rgb, (0.7 * rgb[..., 1] + 0.1).astype(np.float32), valid)


def test_to_tensors_range_and_shape():
    x, y, m = to_tensors(*[getattr(_loader("a"), k) for k in ("rgb", "nir", "valid")])
    assert x.shape == (3, 64, 64) and y.shape == (1, 64, 64) and m.shape == (1, 64, 64)
    assert x.min() >= -1 and x.max() <= 1


def test_crop_dataset_reproducible_and_epoch_dependent():
    ds = TileCropDataset(["a", "b"], crop=32, seed=1, loader=_loader)
    a1, a2 = ds[0], ds[0]
    assert all(torch.equal(u, v) for u, v in zip(a1, a2, strict=True)) and a1[0].shape == (
        3,
        32,
        32,
    )
    ds.set_epoch(1)
    assert not torch.equal(ds[0][0], a1[0]) or not torch.equal(ds[0][2], a1[2])


def test_masked_l1_ignores_invalid():
    p, t = torch.zeros(1, 1, 2, 2), torch.tensor([[[[0.0, 5.0], [0.0, 0.0]]]])
    m = torch.tensor([[[[1.0, 0.0], [1.0, 1.0]]]])
    assert masked_l1(p, t, m) == 0


def test_unet_generator_shapes():
    g = UNetGenerator(ngf=8, depth=8).eval()
    assert g(torch.zeros(1, 3, 256, 256)).shape == (1, 1, 256, 256)
    assert g(torch.zeros(1, 3, 512, 512)).shape == (1, 1, 512, 512)
    d = PatchDiscriminator(ndf=8)
    logits = d(torch.zeros(1, 3, 256, 256), torch.zeros(1, 1, 256, 256))
    assert logits.shape == (1, 1, 30, 30)  # 70x70 receptive field PatchGAN on 256 input
    assert patch_mask(torch.ones(1, 1, 256, 256), logits).shape == logits.shape


def test_cosine_schedule_monotonic():
    ab = cosine_alpha_bar(1000)
    assert ab.shape == (1000,) and (ab[1:] <= ab[:-1]).all() and 0.99 < ab[0] <= 1 and ab[-1] < 1e-3


def test_cond_unet_shape():
    net = CondUNet(base=8)
    out = net(torch.zeros(2, 1, 32, 32), torch.tensor([0, 999]), torch.zeros(2, 3, 32, 32))
    assert out.shape == (2, 1, 32, 32)


def test_ddim_deterministic_with_eta0_and_seed():
    torch.manual_seed(0)
    net, diff = CondUNet(base=8).eval(), Diffusion(100)
    cond = torch.rand(2, 3, 16, 16) * 2 - 1
    s1 = diff.ddim_sample(net, cond, steps=5, generator=torch.Generator().manual_seed(3))
    s2 = diff.ddim_sample(net, cond, steps=5, generator=torch.Generator().manual_seed(3))
    s3 = diff.ddim_sample(net, cond, steps=5, generator=torch.Generator().manual_seed(4))
    assert torch.equal(s1, s2) and not torch.equal(s1, s3)
    assert s1.shape == (2, 1, 16, 16) and s1.abs().max() <= 1
    assert diff.ddim_timesteps(5)[0] == 99 and diff.ddim_timesteps(5)[-1] == 0


def test_ddim_recovers_x0_with_oracle_eps():
    """With a perfect eps-predictor for a known x0, DDIM must return that x0."""
    diff = Diffusion(100)
    x0 = torch.rand(1, 1, 8, 8) * 1.6 - 0.8

    class Oracle(torch.nn.Module):
        def forward(self, x, t, cond):
            ab = diff.alpha_bar[t][:, None, None, None]
            return (x - ab.sqrt() * x0) / (1 - ab).sqrt()

    out = diff.ddim_sample(
        Oracle(), torch.zeros(1, 3, 8, 8), steps=10, generator=torch.Generator().manual_seed(0)
    )
    assert torch.allclose(out, x0, atol=1e-4)


@pytest.mark.parametrize("model", ["pix2pix", "diffusion"])
def test_train_and_resume_and_predict(tmp_path, model, monkeypatch):
    from agri3d import config as cfgmod

    small = {
        "pix2pix": cfgmod.Pix2PixConfig(batch_size=2, crop=32),
        "diffusion": cfgmod.DiffusionConfig(
            batch_size=2, crop=32, train_timesteps=50, ddim_steps=4, n_samples=3
        ),
    }
    cfg = cfgmod.Config(**{model: small[model]})
    for mod in ("agri3d.rgb2nir.train_torch", "agri3d.rgb2nir.torch_models"):
        monkeypatch.setattr(f"{mod}.CONFIG", cfg)
    ck = tmp_path / f"{model}.pt"
    names = ["a", "b", "c", "d"]
    info = train(
        model,
        names,
        seed=0,
        device="cpu",
        ckpt=ck,
        max_steps=3,
        small=True,
        log_path=tmp_path / "log.csv",
        ckpt_every=2,
        loader=_loader,
    )
    assert info["steps"] == 3 and ck.exists()
    assert all(np.isfinite(v) for v in info["last_losses"].values())
    info2 = train(
        model, names, seed=0, device="cpu", ckpt=ck, max_steps=5, small=True, loader=_loader
    )
    assert info2["steps"] == 5  # resumed from step 3
    fn = load_predict_fn(model, ck, "cpu", seed=0)
    out = fn(_loader("e"))
    assert out["pred"].shape == (64, 64) and out["pred"].min() >= 0 and out["pred"].max() <= 1
    if model == "diffusion":
        assert out["std"].shape == (64, 64) and out["samples"].shape == (3, 64, 64)
        again = fn(_loader("e"))
        assert np.array_equal(out["pred"], again["pred"])  # seeded per tile


def test_pix2pix_learns_toy_mapping():
    torch.manual_seed(0)
    nets = build("pix2pix", small=True)
    gen = nets["G"]
    opt = torch.optim.Adam(gen.parameters(), lr=2e-3)
    x = torch.rand(4, 3, 32, 32) * 2 - 1
    y = 0.7 * x[:, 1:2]
    m = torch.ones_like(y)
    first = None
    for _ in range(60):
        opt.zero_grad()
        loss = masked_l1(gen.train()(x), y, m)
        loss.backward()
        opt.step()
        first = first if first is not None else loss.item()
    assert loss.item() < 0.5 * first
    pred = make_predict_fn("pix2pix", nets, "cpu")(_loader("a"))["pred"]
    assert pred.shape == (64, 64)


def test_resume_loads_checkpoint_on_cpu(tmp_path, monkeypatch):
    """RNG states moved to the GPU would make set_rng_state fail when resuming."""
    seen = []
    real_load = torch.load

    def spy(*args, **kwargs):
        seen.append(kwargs.get("map_location"))
        return real_load(*args, **kwargs)

    ck = tmp_path / "p.pt"
    names = [f"t{i}" for i in range(8)]
    train("pix2pix", names, 0, "cpu", ck, max_steps=1, small=True, loader=_loader)
    monkeypatch.setattr(torch, "load", spy)
    train("pix2pix", names, 0, "cpu", ck, max_steps=2, small=True, loader=_loader)
    assert seen == ["cpu"]


def test_checkpoint_from_another_dataset_is_refused(tmp_path):
    ck = tmp_path / "p.pt"
    names = [f"t{i}" for i in range(8)]
    train("pix2pix", names, 0, "cpu", ck, max_steps=1, small=True, loader=_loader)
    state = torch.load(ck, weights_only=False)
    del state["config"]["data"]["dataset"]  # what the 2017 checkpoints look like
    torch.save(state, ck)
    with pytest.raises(ValueError, match="2017"):
        train("pix2pix", names, 0, "cpu", ck, max_steps=2, small=True, loader=_loader)
    with pytest.raises(ValueError, match="2017"):
        load_predict_fn("pix2pix", ck)
