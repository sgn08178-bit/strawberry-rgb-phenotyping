"""Image measurements for an individual reviewed fruit observation."""

import cv2
import numpy as np


def measure(bgr, mask, base, tip, cm_per_pixel, exclusion=None):
    """Return measurements, binary red field (NaN outside valid pixels), and geometry.

    Coordinates are (x, y) in the source image, ordered from calyx to apex.
    Masks use nonzero values for fruit and excluded color pixels, respectively.
    """
    raw = np.asarray(mask) > 0
    base, tip = np.asarray(base, float), np.asarray(tip, float)
    if raw.ndim != 2 or raw.shape != bgr.shape[:2] or not raw.any():
        raise ValueError("Expected a nonempty mask matching the source image")
    if bgr.dtype != np.uint8 or bgr.ndim != 3 or bgr.shape[2] != 3:
        raise ValueError("Expected an 8-bit BGR image")
    if base.shape != (2,) or tip.shape != (2,) or not np.isfinite([base, tip]).all():
        raise ValueError("Expected two finite xy coordinates")
    if np.array_equal(base, tip) or not np.isfinite(cm_per_pixel) or cm_per_pixel <= 0:
        raise ValueError("Invalid axis or scale")
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    U = -1 + (np.arange(160) + 0.5) * 2 / 160
    Z = (np.arange(160) + 0.5) / 160
    UG, ZG = np.meshgrid(U, Z)
    ys, xs = np.nonzero(raw)
    x0, x1 = xs.min(), xs.max() + 1
    y0, y1 = ys.min(), ys.max() + 1
    cut = raw[y0:y1, x0:x1]
    _, labels, stats, _ = cv2.connectedComponentsWithStats(
        cut.astype(np.uint8), connectivity=8
    )
    m = labels == (1 + np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    yy, xx = np.nonzero(m)
    xy = np.c_[xx + x0, yy + y0].astype(float)
    h, s, v = hsv[xy[:, 1].astype(int), xy[:, 0].astype(int)].T
    red = ((h <= 12) | (h >= 168)) & (s >= 65) & (v >= 35)
    valid = np.ones(len(xy), bool)
    if exclusion is not None:
        if exclusion.shape != raw.shape:
            raise ValueError("Exclusion and mask dimensions must match")
        valid = exclusion[xy[:, 1].astype(int), xy[:, 0].astype(int)] == 0
    if not valid.any():
        raise ValueError("No valid color pixels")
    direction = (tip - base) / np.linalg.norm(tip - base)
    normal = np.array([direction[1], -direction[0]])
    # Preserve canonical FINAL-axis parsing and algebraic order at exact band boundaries.
    projection = xy @ direction
    if np.ptp(projection) == 0:
        raise ValueError("Zero projected length")
    z = (projection - projection.min()) / np.ptp(projection)
    strip = np.rint(projection).astype(int)
    strip -= strip.min()
    perp = xy @ np.array([-direction[1], direction[0]])
    n = np.bincount(strip)
    lo = np.full(len(n), np.inf)
    hi = np.full(len(n), -np.inf)
    np.minimum.at(lo, strip, perp)
    np.maximum.at(hi, strip, perp)
    width = (hi - lo + 1)[n >= 2]
    vol = float(np.sum(np.pi * (width / 2) ** 2) * cm_per_pixel**3)
    fh, fs, fv = hsv[raw].T
    fullraf = (((fh <= 12) | (fh >= 168)) & (fs >= 65) & (fv >= 35)).mean()
    vals = dict(
        raw_projected_area_cm2=len(xy) * cm_per_pixel**2,
        raw_volume_approx_cm3=vol,
        raw_raf=red[valid].mean(),
        raw_raf_unexcluded=red.mean(),
        raw_raf_fullmask=fullraf,
        geometric_pixels=len(xy),
        visible_pixels=valid.sum(),
        excluded_fraction=1 - valid.mean(),
    )
    for count in [3, 5]:
        bands = np.minimum((z * count).astype(int), count - 1)
        for j in range(count):
            name = (
                ["calyx", "middle", "apex"][j]
                if count == 3
                else "band5_" + str(j)
            )
            sel = bands == j
            good = sel & valid
            vals["C_" + name] = red[good].mean() if good.sum() >= 30 else np.nan
            vals["C_" + name + "_unexcluded"] = (
                red[sel].mean() if sel.sum() >= 30 else np.nan
            )
            vals["n_" + name] = good.sum()
    along = (xy - base) @ direction
    transverse = (xy - base) @ normal
    grid = (
        base
        + (along.min() + ZG[:, :, None] * np.ptp(along)) * direction
        + UG[:, :, None] * np.abs(transverse).max() * normal
    )
    gx = np.rint(grid[:, :, 0]).astype(int) - x0
    gy = np.rint(grid[:, :, 1]).astype(int) - y0
    inside = (gx >= 0) & (gx < m.shape[1]) & (gy >= 0) & (gy < m.shape[0])
    cx = gx.clip(0, m.shape[1] - 1)
    cy = gy.clip(0, m.shape[0] - 1)
    geo = inside & m[cy, cx]
    keep = np.zeros(m.shape, bool)
    keep[m] = valid
    good = geo & keep[cy, cx]
    redmap = np.zeros(m.shape, bool)
    redmap[m] = red
    b = np.where(good, redmap[cy, cx], np.nan)
    return vals, b.astype(np.float32), geo
