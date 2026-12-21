import pytest

from agri3d.data.split import field_id, group_by_field, make_split, split_fields


def test_field_id():
    assert field_id("16RQA6NB1_2362-523-2874-1035.jpg") == "16RQA6NB1"
    with pytest.raises(ValueError):
        field_id("nounderscore.jpg")


def test_group_by_field():
    g = group_by_field(["A_1.jpg", "B_2.jpg", "A_3.jpg"])
    assert g == {"A": ["A_1", "A_3"], "B": ["B_2"]}


def test_split_disjoint_complete_and_deterministic():
    fields = [f"F{i:03d}" for i in range(100)]
    s1 = split_fields(fields, (0.7, 0.15, 0.15), seed=42)
    s2 = split_fields(list(reversed(fields)), (0.7, 0.15, 0.15), seed=42)
    assert s1 == s2  # independent of input order
    sets = [set(s1[k]) for k in ("train", "val", "test")]
    assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
    assert set().union(*sets) == set(fields)
    assert [len(s) for s in sets] == [70, 15, 15]
    assert split_fields(fields, (0.7, 0.15, 0.15), seed=7) != s1


def test_split_rejects_bad_fractions():
    with pytest.raises(ValueError):
        split_fields(["a"], (0.5, 0.5, 0.5), seed=0)


def test_make_split_no_field_leak(tmp_path):
    for f in range(20):
        for t in range(3):
            (tmp_path / f"F{f}_{t}-0-512-512.jpg").touch()
    s = make_split(tmp_path, (0.7, 0.15, 0.15), seed=1)
    owner = {}
    for part, tiles in s["tiles"].items():
        for t in tiles:
            assert owner.setdefault(field_id(t + ".jpg"), part) == part
    assert sum(c["tiles"] for c in s["counts"].values()) == 60
