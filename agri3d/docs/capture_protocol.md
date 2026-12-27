# Capture protocol

How to photograph one plot so that the images can be aligned, corrected for brightness and turned
into a 3D model. **This protocol has not been flown yet.** Limits are our own choices, set in
`agri3d/config.py`, not published standards.

You are responsible for a safe and legal flight: check local drone rules, permission for the land,
airspace and weather before every flight.

## The example flight

These numbers come from `python -m agri3d.flight_plan` for the example plot, which lies in the open
ocean so that it cannot be mistaken for a real field.

<!-- flight:begin -->
| Example plot | Straight-down flight | Oblique flight |
| --- | --- | --- |
| Camera tilt from straight down | 0 degrees | 35 degrees |
| Height | 10 m | 10 m |
| Speed | 1.2 m/s | 1.2 m/s |
| Flight lines | 5 | 9 |
| Distance between lines | 3.51 m | 3.39 m |
| Distance between photos | 1.68 m | 1.68 m |
| Time between photos | 1.4 s | 1.4 s |
| Photos per camera | 85 | 171 |
| Ground size of one pixel | 5.6 mm | 6.9 mm |
| Motion blur | 0.21 px | 0.17 px |
| Estimated flight time | 3.6 min | 6.6 min |
<!-- flight:end -->

Overlap is guaranteed at the top of the canopy, where it is smallest, and is higher on the ground.

## 1. Before flight day

- [ ] **Check the NIR camera.** The standard Camera Module 3 has a filter that blocks infrared. The
      NIR camera must be a **NoIR** version behind the NIR-pass filter.
- [ ] **Check the field of view.** The plan assumes the standard lens on both cameras. If yours
      differs, set `hfov_deg` and `vfov_deg` to the narrower camera.
- [ ] **Mount the cameras** with the wide side of the image across the flight direction.
- [ ] **Calibrate both cameras** with checkerboard photos (`agri3d/calibrate.py`), at the focus used
      in flight.
- [ ] **Take flat-field photos** with each camera: about 20 photos of a plain, evenly lit white
      surface that fills the image, turning the camera between photos. Keep them well below
      overexposure. Repeat if you change the lens, filter or focus.
- [ ] **Time the cameras.** Measure how long the Pi needs to save one raw pair and set
      `min_photo_interval_s` to it.
- [ ] **Make 3 matte grey panels** (dark, middle, light), each at least 30 cm wide. Their reflectance
      must be known in red **and** near 850 nm. Ordinary paint can look grey but reflect NIR
      differently, so do not guess the values.

## 2. Make your flight plans

This repository is public, so keep the real location out of it. Save your plot as
`agri3d/local/plot.json`, a folder that git ignores:

```json
{
  "corners": [[10.0, -30.0], [10.0, -29.99978], [10.00013, -29.99978], [10.00013, -30.0]],
  "home": [9.99995, -30.00005],
  "altitude_m": 10
}
```

Then run:

```bash
python -m agri3d.flight_plan --plot agri3d/local/plot.json
python -m agri3d.flight_plan --solar LAT LON 2027-01-15
```

The first command writes `plot_nadir.plan` and `plot_oblique.plan` to `agri3d/local/flight_plans/`
and prints a `PROBLEM` line if the settings cause blur, need photos too quickly or take too long.
The second prints the time window around solar noon.

Open each plan in QGroundControl and check:

- [ ] The map shows the right field, and lines, home point and fence look right.
- [ ] Nothing taller than the flight height (trees, poles, wires) is inside or near the fence.
      Lines extend beyond the plot, most of all on the oblique flight.
- [ ] The firmware is right. Plans are written for ArduPilot; set `"firmware": 12` for PX4.
- [ ] The drone faces the next waypoint: `WP_YAW_BEHAVIOR = 1` on ArduPilot, `MPC_YAW_MODE = 0` on
      PX4.
- [ ] The return-to-launch height, the fence action and the low-battery action are set on the drone.
      The plan file does not set them.

**Camera trigger.** The plan sends the Pixhawk's camera-trigger command. The cameras are connected to
the Raspberry Pi, and the Pi code in this repository does not react to that command yet. Until it
does, take photos on a timer at the photo interval in the table above, or faster.

## 3. In the field

Fly within 2 hours of solar noon, under a steady sky (clear or fully overcast), in light wind.

- [ ] **Markers.** Place 5 flat markers, about 30 cm wide: one near each corner and one in the middle,
      visible from above. Never move them between flights.
- [ ] **Measure the markers** as x, y and z in metres, because the 3D model takes its scale from them.
      Lay a tape along one long side as the x axis, measure each marker's distance along it and at a
      right angle from it, and measure height differences with a water level or laser level. Also
      measure the distances between markers, to catch mistakes. Phone GPS is only good to a few
      metres, so do not use it here.
- [ ] **Panels.** Lay them flat in the open, away from shadows and tall plants.
- [ ] **Lock the cameras.** Set these once, then leave them for the whole session:
  - exposure time and gain fixed, with the light panel bright but not overexposed
  - white balance gains fixed
  - focus fixed (Camera Module 3 has autofocus, which changes the image geometry)
  - raw (DNG) saved, not only JPEG or PNG
- [ ] **Photograph the panels** with both cameras, held level above them, without casting a shadow.
- [ ] **Fly the straight-down plan.**
- [ ] **Tilt both cameras** forward by the angle in the table, and **fly the oblique plan**. A fixed
      mount must be tilted by hand after landing.
- [ ] **Photograph the panels again.** If the light changed, the correction can use both readings.
- [ ] **Write down** the date, times, sky, wind, camera settings and anything unusual.

A starting point for one raw photo on the Pi. **Not tested on our cameras**; adjust the values:

```bash
rpicam-still --camera 0 --raw --shutter 1000 --gain 1 --awbgains 1.5,1.5 \
  --autofocus-mode manual --lens-position 0 --mode 2304:1296 --immediate -o rgb_0001.jpg
```

`vision/capture.py` currently uses automatic exposure and saves ordinary 640 x 480 PNG images. It
needs changing before it can follow this protocol.

## 4. Same plot, second flight

Repeat everything with the same plans, marker positions, panels, focus and camera mounting. Exposure
may differ between flights, because the panels correct for it, but must stay fixed within each one.

## 5. After landing

- [ ] Copy everything off the Pi and keep the originals unchanged.
- [ ] Check that photos are sharp, none are missing and the panels are not overexposed.
- [ ] Sort the photos into folders: `flats/`, `panels/`, `nadir/`, `oblique/`, separately for each
      camera.
- [ ] Do not publish photos that contain GPS positions if the location should stay private.

Then correct the brightness, once for each camera:

```bash
python -m agri3d.radiometry --band red --flats flats/rgb --panels panels/rgb_before.json \
  --panels-after panels/rgb_after.json --frames nadir/rgb --out agri3d/local/reflectance
```

The panel files are explained at the top of `agri3d/radiometry.py`. Reading DNG files also needs
`pip install rawpy`.
