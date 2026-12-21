import numpy as np
import yaml

from agri3d.seeding import save_run_config, set_seed


def test_set_seed_reproducible():
    set_seed(3)
    a = np.random.rand(3)
    set_seed(3)
    assert (a == np.random.rand(3)).all()


def test_save_run_config(tmp_path):
    d = save_run_config("x.py", {"seed": 5}, {"note": 1}, runs_dir=tmp_path)
    data = yaml.safe_load((d / "config.yaml").read_text())
    assert data["config"]["seed"] == 5 and data["note"] == 1 and data["script"] == "x.py"


def test_config_serialises():
    from agri3d.config import CONFIG

    d = CONFIG.to_dict()
    yaml.safe_dump(d)
    assert d["seed"] == 42 and d["data"]["split_fractions"] == [0.7, 0.15, 0.15]
