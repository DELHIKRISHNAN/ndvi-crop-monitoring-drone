import pytest

from agri3d.report import BLOCKS, README, fill, table


def test_table():
    assert table(["a", "b"], [["1", "2"]]) == "| a | b |\n| --- | --- |\n| 1 | 2 |"


def test_fill_replaces_block_and_is_idempotent():
    t = "x\n<!-- m:begin -->\nold\n<!-- m:end -->\ny"
    new = fill(t, {"m": "new"})
    assert "old" not in new and "new" in new and fill(new, {"m": "new"}) == new


def test_fill_requires_block():
    with pytest.raises(ValueError):
        fill("no markers", {"m": "x"})


def test_readme_matches_results_files():
    text = README.read_text(encoding="utf-8")
    assert fill(text, {k: f() for k, f in BLOCKS.items()}) == text
