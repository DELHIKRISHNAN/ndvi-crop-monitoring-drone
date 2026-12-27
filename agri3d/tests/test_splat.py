import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from agri3d import dense, splat  # noqa: E402
from agri3d.config import CONFIG  # noqa: E402
from agri3d.rgb2nir.metrics import ssim  # noqa: E402


def test_split_holds_out_every_8th():
    names = [f"p{i:02d}" for i in range(20)]
    train, held = splat.split_views(names[::-1], 8)
    assert held == ["p00", "p08", "p16"]
    assert len(train) == 17 and not set(train) & set(held)


def test_ssim_torch_matches_the_evaluation_metric():
    rng = np.random.default_rng(0)
    a = np.cumsum(rng.random((80, 90, 3)), 0) / 80
    b = np.clip(a + rng.normal(0, 0.05, a.shape), 0, 1)
    ours = float(splat.ssim_torch(torch.tensor(a), torch.tensor(b)))
    ref = np.mean([ssim(a[..., c], b[..., c]) for c in range(3)])
    assert ours == pytest.approx(ref, abs=0.005)  # window cut at slightly different sizes
    assert float(splat.ssim_torch(torch.tensor(a), torch.tensor(a))) == pytest.approx(1)


def test_init_splats():
    pts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1.0]])
    s = splat.init_splats(pts, np.full((5, 3), 0.5), CONFIG.splat, "cpu")
    assert s["shN"].shape == (5, 15, 3) and torch.allclose(s["sh0"], torch.zeros(5, 1, 3))
    assert float(s["scales"][0, 0].detach().exp()) == pytest.approx(1)
    assert torch.allclose(torch.sigmoid(s["opacities"]), torch.tensor(CONFIG.splat.init_opacity))


def test_score():
    a = np.full((40, 40, 3), 0.5)
    r = splat.score(a + 0.1, a)
    assert r["psnr"] == pytest.approx(20) and 0 < r["ssim"] <= 1


@pytest.mark.skipif(torch.cuda.is_available(), reason="checks the message without a GPU")
def test_scripts_refuse_to_run_without_a_gpu(monkeypatch, tmp_path):
    pc = pytest.importorskip("pycolmap")
    monkeypatch.setattr(sys, "argv", ["x", "--model", "m", "--images", "i", "--out", str(tmp_path)])
    with pytest.raises(SystemExit, match="GPU"):
        splat.main()
    if not pc.has_cuda:
        with pytest.raises(SystemExit, match="GPU"):
            dense.main()
