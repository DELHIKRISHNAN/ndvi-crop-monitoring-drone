import datetime as dt
import json
from dataclasses import replace

import numpy as np
import pytest

from agri3d.config import CONFIG, RESULTS_DIR
from agri3d.flight_plan import (
    TRIGGER,
    WAYPOINT,
    geometry,
    grid_lines,
    load_plot,
    make_plan,
    metres_per_degree,
    photo_positions,
    problems,
    solar_noon_utc,
    to_latlon,
    to_local,
)

CFG = CONFIG.flight


def test_metres_per_degree_known_values():
    # WGS84 reference values at the equator and at 45 degrees
    assert metres_per_degree(0) == pytest.approx((110574.3, 111319.5), abs=1)
    assert metres_per_degree(45) == pytest.approx((111131.7, 78846.8), abs=1)


def test_local_round_trip():
    origin = (52.0, 5.0)
    pts = np.array([[52.001, 5.002], [51.999, 4.998]])
    assert np.allclose(to_latlon(to_local(pts, origin), origin), pts, atol=1e-10)


def test_geometry_footprint_and_tilt():
    g = geometry(replace(CFG, canopy_top_m=0.0, hfov_deg=90.0))
    assert g["footprint_across_m"] == pytest.approx(2 * CFG.altitude_m)
    assert g["line_spacing_m"] == pytest.approx(2 * CFG.altitude_m * (1 - CFG.side_overlap))
    assert geometry(CFG, 35)["line_spacing_m"] < geometry(CFG)["line_spacing_m"]
    with pytest.raises(ValueError):
        geometry(CFG, 80)
    with pytest.raises(ValueError):
        geometry(replace(CFG, canopy_top_m=20.0))


@pytest.mark.parametrize("across", [False, True])
@pytest.mark.parametrize(
    "poly",
    [
        [[0, 0], [24, 0], [24, 14], [0, 14]],
        [[0, 0], [20, 9], [14, 22], [-6, 13]],
        [[0, 0], [30, 0], [10, 12]],
    ],
)
def test_photos_cover_the_plot_with_the_promised_overlap(poly, across):
    poly = np.array(poly, float)
    g = geometry(CFG)
    lines = grid_lines(poly, g["line_spacing_m"], g["photo_spacing_m"], across)
    pos = photo_positions(lines, g["photo_spacing_m"])
    d = lines[0, 1] - lines[0, 0]
    d /= np.linalg.norm(d)
    n = np.array([-d[1], d[0]])
    rng = np.random.default_rng(0)
    w = rng.dirichlet(np.ones(len(poly)), 400)  # random points inside a convex plot
    rel = (w @ poly)[:, None] - pos[None]
    seen = (abs(rel @ d) <= g["footprint_along_m"] / 2) & (
        abs(rel @ n) <= g["footprint_across_m"] / 2
    )
    # overlap 75% x 70% means at least 3 photos along a line and 2 lines, even at the edge
    assert seen.sum(1).min() >= 6
    gaps = np.diff(np.unique(np.round(lines[:, 0] @ n, 6)))
    assert gaps.max() <= g["line_spacing_m"] + 1e-6


def test_lines_alternate_direction():
    lines = grid_lines(np.array([[0, 0], [24, 0], [24, 14], [0, 14.0]]), 3.5, 1)
    d = lines[:, 1] - lines[:, 0]
    assert (np.sum(d[1:] * d[:-1], axis=1) < 0).all()


def test_plan_structure_and_fence():
    plan, summary = make_plan(CFG, 0.0, False)
    items = plan["mission"]["items"]
    assert plan["fileType"] == "Plan" and plan["rallyPoints"]["version"] == 2
    assert [i["doJumpId"] for i in items] == list(range(1, len(items) + 1))
    assert all(len(i["params"]) == 7 for i in items)
    assert items[0]["command"] == 22 and items[-1]["command"] == 20
    way = [i for i in items if i["command"] == WAYPOINT]
    assert len(way) == 2 * summary["n_lines"]
    # trigger switched on and off once per line
    trig = [i["params"][0] > 0 for i in items if i["command"] == TRIGGER]
    assert trig == [True, False] * summary["n_lines"]
    ring = np.array(plan["geoFence"]["polygons"][0]["polygon"])
    points = np.array(
        [i["params"][4:6] for i in way] + [plan["mission"]["plannedHomePosition"][:2]]
    )
    assert (points > ring.min(0)).all() and (points < ring.max(0)).all()
    json.dumps(plan, allow_nan=False)


def test_summary_has_no_coordinates():
    corners = ((51.4321, 5.6789), (51.4321, 5.6792), (51.4323, 5.6792))
    _, summary = make_plan(replace(CFG, corners=corners), 0.0, False)
    text = json.dumps(summary)
    assert "51.43" not in text and "5.67" not in text


def test_problems_are_reported():
    g = geometry(CFG)
    assert problems(CFG, g, 5) == []
    assert len(problems(replace(CFG, speed_mps=8.0), g, 99)) == 3


def test_bad_plots_are_rejected(tmp_path):
    with pytest.raises(ValueError):
        make_plan(replace(CFG, corners=((1, 1), (1, 1), (1, 1))), 0, False)
    f = tmp_path / "plot.json"
    for bad in ({"corners": [[100, 0], [0, 0], [1, 1]]}, {"altitude": 3}, {"altitude_m": 3}):
        f.write_text(json.dumps(bad))
        with pytest.raises(ValueError):
            load_plot(f)


def test_load_plot_overrides(tmp_path):
    f = tmp_path / "plot.json"
    f.write_text(json.dumps({"corners": [[1, 2], [1, 3], [2, 3]], "home": [1, 2], "altitude_m": 7}))
    cfg, home = load_plot(f)
    assert cfg.altitude_m == 7 and cfg.corners[1] == (1, 3) and home == [1, 2]


def test_solar_noon_known_days():
    # equation of time: about -14.2 min in mid February, +16.4 min in early November
    feb = solar_noon_utc(0, dt.date(2026, 2, 11))
    nov = solar_noon_utc(0, dt.date(2026, 11, 3))
    assert abs((feb.hour * 60 + feb.minute) - 734) <= 1
    assert abs((nov.hour * 60 + nov.minute) - 703.6) <= 1.5
    assert solar_noon_utc(15, dt.date(2026, 2, 11)) == feb - dt.timedelta(hours=1)


def test_published_plan_is_the_example():
    assert json.loads((RESULTS_DIR / "flight_plan.json").read_text())["example_plot"] is True
