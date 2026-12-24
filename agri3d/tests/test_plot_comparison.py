from PIL import Image

from agri3d.analysis.plot_comparison import draw
from agri3d.evaluate_rgb2nir import load_results


def test_draw_writes_an_image(tmp_path):
    out = draw(load_results(), tmp_path / "sub" / "chart.png")
    with Image.open(out) as im:
        assert im.width > im.height > 100
