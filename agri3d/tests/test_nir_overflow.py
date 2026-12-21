import tarfile

import numpy as np
from PIL import Image

from agri3d.analysis.nir_overflow import archive_shares, folder_shares, jump_share, summarise
from agri3d.data.fetch_agvision import download_resumable


def test_wrapped_ramp_is_flagged_and_saturated_ramp_is_not():
    ramp = np.tile(np.arange(200, 300), (10, 1))
    valid = np.ones(ramp.shape, bool)
    assert jump_share((ramp % 256).astype(np.uint8), valid, 200) > 0.001
    assert jump_share(np.minimum(ramp, 255).astype(np.uint8), valid, 200) == 0


def test_jumps_outside_valid_area_are_ignored():
    band = np.zeros((4, 6), np.uint8)
    band[:, 3:] = 255
    valid = np.ones(band.shape, bool)
    valid[:, 3:] = False
    assert jump_share(band, valid, 200) == 0
    assert np.isnan(jump_share(band, np.zeros(band.shape, bool), 200))


def test_summarise_counts_fields_and_flags():
    s = summarise({"A_1": 0.5, "A_2": 0.0, "B_1": 0.0, "C_1": float("nan")}, 0.001)
    assert s["n_tiles"] == 3 and s["n_flagged"] == 1


def test_folder_and_archive_readers_agree(tmp_path):
    root = tmp_path / "data"
    for sub in ("field_bounds", "field_images/nir"):
        (root / sub).mkdir(parents=True)
    rng = np.random.default_rng(0)
    for n in ("A_1", "B_2"):
        mask = np.full((24, 24), 255, np.uint8)
        mask[:, :5] = 0
        Image.fromarray(mask).save(root / f"field_bounds/{n}.png")
        Image.fromarray(rng.choice([0, 255], (24, 24)).astype(np.uint8)).save(
            root / f"field_images/nir/{n}.jpg", quality=100
        )
    with tarfile.open(tmp_path / "data.tar.gz", "w:gz") as t:
        t.add(root / "field_bounds", "data/field_bounds")
        t.add(root / "field_images", "data/field_images")
    a, b = folder_shares(root, 200), archive_shares(tmp_path / "data.tar.gz", 200)
    assert a == b and len(a) == 2 and min(a.values()) > 0


def test_download_resumes_from_partial_file(tmp_path):
    data = bytes(range(256)) * 40

    class FakeS3:
        ranges = []

        def get_object(self, Bucket, Key, Range):  # noqa: N803 (boto3 names)
            self.ranges.append(Range)
            start = int(Range.removeprefix("bytes=").rstrip("-"))
            chunk = data[start:]
            return {"Body": type("B", (), {"iter_chunks": lambda self, n: [chunk]})()}

    dest = tmp_path / "x.tar.gz"
    (tmp_path / "x.tar.gz.part").write_bytes(data[:1000])
    s3 = FakeS3()
    download_resumable(s3, "b", "k", len(data), dest)
    assert dest.read_bytes() == data and s3.ranges == ["bytes=1000-"]
