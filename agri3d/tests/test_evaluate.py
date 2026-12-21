import numpy as np
import pytest

from agri3d.evaluate_rgb2nir import Predictor, aggregate, evaluate, time_predictor
from agri3d.rgb2nir.datasets import Tile
from agri3d.rgb2nir.metrics import match_moments, uncertainty_error_spearman


def _loader(name):
    rng = np.random.default_rng(len(name))
    rgb = rng.random((16, 16, 3)).astype(np.float32)
    return Tile(name, rgb, rgb[..., 1].copy(), np.ones((16, 16), bool))


def test_evaluate_perfect_predictor():
    p = Predictor(lambda t: {"pred": t.rgb[..., 1]})
    summary, per_tile = evaluate(p, ["a", "bb"], loader=_loader)
    assert len(per_tile) == 2
    assert summary["ndvi_mae"]["tile_mean"] == 0
    assert summary["oracle_rescaled_ndvi_mae"]["tile_mean"] == pytest.approx(0, abs=1e-6)
    assert "unc_pooled_spearman" not in summary


def test_oracle_rescaled_fixes_affine_error():
    p = Predictor(lambda t: {"pred": 0.5 * t.rgb[..., 1] + 0.2})
    s, _ = evaluate(p, ["a"], loader=_loader)
    assert s["nir_mae"]["tile_mean"] > 0.05
    assert s["oracle_rescaled_nir_mae"]["tile_mean"] < 1e-5


def test_uncertainty_columns_and_correlation():
    def fn(t):
        noise = np.linspace(0, 0.3, t.nir.size).reshape(t.nir.shape).astype(np.float32)
        return {"pred": t.nir + noise, "std": noise}  # unclipped, so |error| == noise

    s, rows = evaluate(Predictor(fn), ["a", "bb"], loader=_loader)
    assert s["unc_pooled_spearman"]["vs_nir_abs_err"] > 0.9
    assert rows[0]["unc_spearman_vs_nir_abs_err"] > 0.9


def test_spearman_constant_returns_nan():
    rho, _ = uncertainty_error_spearman(
        np.zeros((4, 4)), np.ones((4, 4)), np.ones((4, 4), bool), 100, np.random.default_rng(0)
    )
    assert np.isnan(rho)


def test_match_moments_constant_prediction():
    t = np.linspace(0, 1, 16).reshape(4, 4)
    out = match_moments(np.full((4, 4), 0.3), t, np.ones((4, 4), bool))
    assert np.allclose(out, t.mean())


def test_aggregate_pixel_weighting():
    rows = [
        {"ndvi_rmse": 1.0, "nir_rmse": 0.0, "x": 1.0, "n_valid": 3},
        {"ndvi_rmse": 0.0, "nir_rmse": 0.0, "x": 0.0, "n_valid": 1},
    ]
    s = aggregate(rows)
    assert s["x"]["tile_mean"] == 0.5 and s["x"]["pixel_weighted_mean"] == 0.75
    assert s["ndvi_rmse"]["pooled"] == pytest.approx(np.sqrt(0.75))


def test_time_predictor():
    p = Predictor(lambda t: {"pred": t.nir})
    out = time_predictor(p, _loader("a"), warmup=1, repeats=3)
    assert out["repeats"] == 3 and out["median_s"] >= 0


def test_choose_test_tiles_is_seeded_and_spread():
    from agri3d.evaluate_rgb2nir import choose_test_tiles

    tiles = [f"F{i // 10:02d}_{i}" for i in range(200)]
    sub = choose_test_tiles(tiles, 20, seed=42)
    assert sub == choose_test_tiles(tiles, 20, seed=42) and len(set(sub)) == 20
    assert len({t.split("_")[0] for t in sub}) > 2  # the first 20 tiles would be 2 fields
    assert choose_test_tiles(tiles, None, seed=42) == tiles
    with pytest.raises(ValueError):
        choose_test_tiles(tiles, 0, seed=42)


def test_training_info_flags_reduced_training(tmp_path):
    import torch

    from agri3d.evaluate_rgb2nir import training_info
    from agri3d.rgb2nir.train_torch import total_steps

    full = total_steps("diffusion", 100)
    for step, reduced in ((10, True), (full, False)):
        torch.save({"model": "diffusion", "step": step}, tmp_path / "c.pt")
        info = training_info(tmp_path / "c.pt", 100)
        assert info["steps_trained"] == step and info["reduced_training"] is reduced


def test_evaluate_resumes_from_cache_with_identical_results(tmp_path):
    calls = []

    def fn(t):
        calls.append(t.name)
        return {"pred": t.nir * 0.9, "std": t.rgb[..., 0]}

    names = ["a", "bb", "ccc"]
    kw = {"loader": _loader, "seed": 42, "unc_pixels_per_tile": 50}
    fresh = evaluate(Predictor(fn), names, **kw)
    evaluate(Predictor(fn), names[:2], cache=tmp_path / "c", **kw)
    calls.clear()
    resumed = evaluate(Predictor(fn), names, cache=tmp_path / "c", **kw)
    assert calls == ["ccc"] and resumed == fresh


def test_results_from_another_dataset_are_refused(tmp_path, monkeypatch):
    from agri3d import evaluate_rgb2nir as ev

    path = tmp_path / "m.json"
    path.write_text('{"pix2pix": {"measured": true}}')
    monkeypatch.setattr(ev, "METRICS_PATH", path)
    with pytest.raises(SystemExit):
        ev.load_results()
