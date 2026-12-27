"""Make QGroundControl flight plans for one plot: a straight-down grid and an oblique grid.

python -m agri3d.flight_plan --seed 42                          example plot from config.py
python -m agri3d.flight_plan --plot agri3d/local/plot.json      your plot; stays in agri3d/local/
python -m agri3d.flight_plan --solar 12.5 77.5 2027-01-15       time window around solar noon

plot.json: {"corners": [[lat, lon], ...], "home": [lat, lon], "altitude_m": 10}
"home" and any other FlightConfig value are optional. Corners go around the plot in order.

The plans are NOT flight tested. Check every plan in QGroundControl before flying.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
from dataclasses import fields, replace
from pathlib import Path

import numpy as np

from agri3d.config import CONFIG, LOCAL_DIR, RESULTS_DIR, FlightConfig
from agri3d.seeding import save_run_config, set_seed

TAKEOFF, WAYPOINT, RTL, SPEED, TRIGGER = 22, 16, 20, 178, 206  # MAV_CMD
RELATIVE_ALT, MISSION = 3, 2  # MAV_FRAME


def metres_per_degree(lat: float) -> tuple[float, float]:
    """(north, east) metres per degree on the WGS84 ellipsoid."""
    a, e2 = 6378137.0, 6.69437999014e-3
    s = 1 - e2 * math.sin(math.radians(lat)) ** 2
    north = math.pi / 180 * a * (1 - e2) / s**1.5
    return north, math.pi / 180 * a * math.cos(math.radians(lat)) / math.sqrt(s)


def to_local(latlon, origin) -> np.ndarray:
    """(lat, lon) -> (east, north) metres. Fine for plots up to a few kilometres."""
    north, east = metres_per_degree(origin[0])
    p = np.atleast_2d(np.asarray(latlon, float)) - np.asarray(origin, float)
    return np.column_stack([p[:, 1] * east, p[:, 0] * north])


def to_latlon(xy, origin) -> np.ndarray:
    north, east = metres_per_degree(origin[0])
    p = np.atleast_2d(np.asarray(xy, float))
    return np.column_stack([origin[0] + p[:, 1] / north, origin[1] + p[:, 0] / east])


def geometry(cfg: FlightConfig, tilt_deg: float = 0.0) -> dict:
    """Photo footprint at canopy top and the spacing that gives the wanted overlap.

    The wide side of the image is across the flight line. When tilted, the near edge of the
    photo is the narrowest, so it sets the line spacing. Photo spacing stays as for the
    straight-down flight, which is the stricter of the two.
    """
    h = cfg.altitude_m - cfg.canopy_top_m
    if h <= 0:
        raise ValueError("altitude must be above the canopy")
    half_v, tilt = math.radians(cfg.vfov_deg / 2), math.radians(tilt_deg)
    half_h = math.tan(math.radians(cfg.hfov_deg / 2))
    if tilt + half_v >= math.radians(85):
        raise ValueError("camera would see the horizon; reduce the tilt")
    nadir_width, nadir_length = 2 * h * half_h, 2 * h * math.tan(half_v)
    near = math.cos(half_v) / math.cos(tilt - half_v)
    width = min(nadir_width, nadir_width * near) if tilt_deg else nadir_width
    gsd = 2 * cfg.altitude_m * half_h / cfg.image_px[0] / math.cos(tilt)
    return {
        "footprint_across_m": width,
        "footprint_along_m": nadir_length,
        "line_spacing_m": width * (1 - cfg.side_overlap),
        "photo_spacing_m": nadir_length * (1 - cfg.front_overlap),
        "ground_px_mm": 1000 * gsd,
        "look_ahead_m": cfg.altitude_m * math.tan(tilt),
    }


def _strip_range(poly: np.ndarray, y0: float, y1: float) -> tuple[float, float] | None:
    """Smallest and largest x of the polygon inside the strip y0 <= y <= y1."""
    xs = [p[0] for p in poly if y0 <= p[1] <= y1]
    for a, b in zip(poly, np.roll(poly, -1, axis=0), strict=True):
        for y in (y0, y1):
            if (a[1] - y) * (b[1] - y) < 0:
                xs.append(a[0] + (y - a[1]) / (b[1] - a[1]) * (b[0] - a[0]))
    return (min(xs), max(xs)) if xs else None


def grid_lines(poly: np.ndarray, spacing: float, extend: float, across: bool = False):
    """Back-and-forth lines over a polygon in metres, as an (n, 2, 2) array of start and end.

    Lines follow the longest side, or run across it. The first and last line lie on the plot
    edges, and spacing is reduced to fit, so overlap is never below the target.
    """
    side = np.roll(poly, -1, axis=0) - poly
    d = side[np.argmax(np.linalg.norm(side, axis=1))]
    ang = math.atan2(d[1], d[0]) + (math.pi / 2 if across else 0)
    r = np.array([[math.cos(ang), -math.sin(ang)], [math.sin(ang), math.cos(ang)]])
    q = poly @ r  # into the line frame
    y0, y1 = q[:, 1].min(), q[:, 1].max()
    n = max(2, math.ceil((y1 - y0) / spacing - 1e-9) + 1)
    step = (y1 - y0) / (n - 1)
    lines = []
    for i, y in enumerate(np.linspace(y0, y1, n)):
        x0, x1 = _strip_range(q, y - step / 2, y + step / 2)
        ends = [[x0 - extend, y], [x1 + extend, y]]
        lines.append(ends if i % 2 == 0 else ends[::-1])
    return np.array(lines) @ r.T


def photo_positions(lines: np.ndarray, spacing: float) -> np.ndarray:
    """Where photos are taken: at the start of each line, then every `spacing` metres."""
    out = []
    for a, b in lines:
        n = int(np.linalg.norm(b - a) / spacing + 1e-9)
        out += [a + (b - a) / np.linalg.norm(b - a) * spacing * k for k in range(n + 1)]
    return np.array(out)


def fence(points: np.ndarray, buffer_m: float) -> np.ndarray:
    """Rectangle around all points plus a buffer, clockwise seen from above."""
    (x0, y0), (x1, y1) = points.min(0) - buffer_m, points.max(0) + buffer_m
    return np.array([[x0, y0], [x0, y1], [x1, y1], [x1, y0]])


def problems(cfg: FlightConfig, geo: dict, minutes: float) -> list[str]:
    """Reasons not to fly with these settings."""
    out = []
    blur = cfg.speed_mps * cfg.shutter_s * 1000 / geo["ground_px_mm"]
    if blur > cfg.max_blur_px:
        out.append(f"motion blur {blur:.2f} px: fly slower or use a shorter shutter time")
    interval = geo["photo_spacing_m"] / cfg.speed_mps
    if interval < cfg.min_photo_interval_s:
        out.append(f"one photo every {interval:.2f} s is too fast for the camera: fly slower")
    if minutes > cfg.max_flight_min:
        out.append(f"about {minutes:.1f} min is longer than max_flight_min: split the plot")
    return out


def plan_json(cfg: FlightConfig, lines_ll, home, fence_ll, spacing: float) -> dict:
    alt = cfg.altitude_m
    items: list[dict] = []

    def add(command: int, params: list, placed: bool) -> None:
        item = {
            "autoContinue": True,
            "command": command,
            "doJumpId": len(items) + 1,
            "frame": RELATIVE_ALT if placed else MISSION,
            "params": params,
            "type": "SimpleItem",
        }
        if placed:
            item |= {"AMSLAltAboveTerrain": None, "Altitude": alt, "AltitudeMode": 1}
        items.append(item)

    add(TAKEOFF, [0, 0, 0, None, float(home[0]), float(home[1]), alt], True)
    add(SPEED, [1, cfg.speed_mps, -1, 0, 0, 0, 0], False)
    for a, b in lines_ll:
        add(WAYPOINT, [0, 0, 0, None, float(a[0]), float(a[1]), alt], True)
        add(TRIGGER, [round(spacing, 3), 0, 1, 0, 0, 0, 0], False)
        add(WAYPOINT, [0, 0, 0, None, float(b[0]), float(b[1]), alt], True)
        add(TRIGGER, [0, 0, 0, 0, 0, 0, 0], False)
    add(RTL, [0, 0, 0, 0, 0, 0, 0], False)
    return {
        "fileType": "Plan",
        "geoFence": {
            "circles": [],
            "polygons": [{"inclusion": True, "polygon": fence_ll.tolist(), "version": 1}],
            "version": 2,
        },
        "groundStation": "QGroundControl",
        "mission": {
            "cruiseSpeed": 15,
            "firmwareType": cfg.firmware,
            "globalPlanAltitudeMode": 1,
            "hoverSpeed": cfg.speed_mps,
            "items": items,
            "plannedHomePosition": [float(home[0]), float(home[1]), 0],
            "vehicleType": 2,
            "version": 2,
        },
        "rallyPoints": {"points": [], "version": 2},  # released QGroundControl rejects 3
        "version": 1,
    }


def make_plan(cfg: FlightConfig, tilt_deg: float, across: bool, home=None) -> tuple[dict, dict]:
    """(QGroundControl plan, summary without any coordinates)."""
    corners = np.asarray(cfg.corners, float)
    if len(corners) < 3:
        raise ValueError("a plot needs at least 3 corners")
    origin = corners.mean(0)
    poly = to_local(corners, origin)
    x, y = poly.T
    area = abs(np.sum(x * np.roll(y, -1) - y * np.roll(x, -1))) / 2
    if area < 1:
        raise ValueError("plot area is almost zero: check the corner coordinates")
    home_xy = poly[0] + np.array(cfg.home_offset_m) if home is None else to_local(home, origin)[0]
    geo = geometry(cfg, tilt_deg)
    # one extra photo each side, plus the ground distance a tilted camera looks ahead
    extend = geo["photo_spacing_m"] + geo["look_ahead_m"]
    lines = grid_lines(poly, geo["line_spacing_m"], extend, across)
    path = np.vstack([home_xy, lines.reshape(-1, 2), home_xy])
    metres = float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())
    minutes = (metres / cfg.speed_mps + cfg.turn_s * 2 * len(lines)) / 60
    fence_xy = fence(np.vstack([path, poly]), cfg.fence_buffer_m)
    plan = plan_json(
        cfg,
        to_latlon(lines.reshape(-1, 2), origin).reshape(-1, 2, 2),
        to_latlon(home_xy, origin)[0],
        to_latlon(fence_xy, origin),
        geo["photo_spacing_m"],
    )
    summary = {
        "camera_tilt_deg": tilt_deg,
        "plot_area_m2": float(area),
        "altitude_m": cfg.altitude_m,
        "speed_mps": cfg.speed_mps,
        "n_lines": len(lines),
        "n_photos": len(photo_positions(lines, geo["photo_spacing_m"])),
        "path_m": metres,
        "estimated_minutes": minutes,
        "photo_interval_s": geo["photo_spacing_m"] / cfg.speed_mps,
        "motion_blur_px": cfg.speed_mps * cfg.shutter_s * 1000 / geo["ground_px_mm"],
        **geo,
        "problems": problems(cfg, geo, minutes),
    }
    return plan, summary


def solar_noon_utc(lon: float, day: dt.date) -> dt.datetime:
    """Solar noon from NOAA's equation-of-time series (good to about a minute)."""
    g = 2 * math.pi / 365 * (day.timetuple().tm_yday - 1)
    eot = 229.18 * (
        0.000075
        + 0.001868 * math.cos(g)
        - 0.032077 * math.sin(g)
        - 0.014615 * math.cos(2 * g)
        - 0.040849 * math.sin(2 * g)
    )
    start = dt.datetime(day.year, day.month, day.day, tzinfo=dt.timezone.utc)
    return start + dt.timedelta(minutes=720 - 4 * lon - eot)


def load_plot(path: Path) -> tuple[FlightConfig, list | None]:
    d = json.loads(path.read_text())
    home = d.pop("home", None)
    known = {f.name: f for f in fields(FlightConfig)}
    if unknown := set(d) - set(known):
        raise ValueError(f"unknown settings in {path.name}: {sorted(unknown)}")
    if "corners" not in d:
        raise ValueError(f"{path.name} needs corners")
    d = {k: tuple(map(tuple, v)) if k == "corners" else v for k, v in d.items()}
    d = {k: tuple(v) if isinstance(v, list) else v for k, v in d.items()}
    for lat, lon in d["corners"]:
        if not (-90 <= lat <= 90 and -180 <= lon <= 180):
            raise ValueError("corners must be [lat, lon] in degrees")
    return replace(CONFIG.flight, **d), home


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seed", type=int, default=CONFIG.seed)
    ap.add_argument("--plot", type=Path)
    ap.add_argument("--solar", nargs=3, metavar=("LAT", "LON", "DATE"))
    a = ap.parse_args()
    set_seed(a.seed)
    if a.solar:
        noon = solar_noon_utc(float(a.solar[1]), dt.date.fromisoformat(a.solar[2]))
        w = dt.timedelta(hours=CONFIG.flight.solar_window_h)
        print(f"solar noon {noon:%H:%M} UTC; fly {noon - w:%H:%M} to {noon + w:%H:%M} UTC")
        return
    cfg, home = load_plot(a.plot) if a.plot else (CONFIG.flight, None)
    # a real plot must not leak into the public results or run logs
    out = LOCAL_DIR if a.plot else RESULTS_DIR
    save_run_config(
        "flight_plan.py",
        CONFIG.to_dict(),
        {"seed_used": a.seed},
        **({"runs_dir": LOCAL_DIR / "runs"} if a.plot else {}),
    )
    res = {"example_plot": not a.plot, "flight_tested": False, "flights": {}}
    (out / "flight_plans").mkdir(parents=True, exist_ok=True)
    for name, tilt, across in (("nadir", 0.0, False), ("oblique", cfg.oblique_deg, True)):
        plan, summary = make_plan(cfg, tilt, across, home)
        file = out / "flight_plans" / f"{'plot' if a.plot else 'example'}_{name}.plan"
        file.write_text(json.dumps(plan, indent=2))
        res["flights"][name] = summary
        print(
            f"{file}: {summary['n_lines']} lines, {summary['n_photos']} photos, "
            f"about {summary['estimated_minutes']:.1f} min"
        )
        for p in summary["problems"]:
            print("  PROBLEM:", p)
    (out / "flight_plan.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
