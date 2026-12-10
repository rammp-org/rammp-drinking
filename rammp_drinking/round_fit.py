"""A round vessel -- a can, a paper cup, a bottle: anything whose cross-section is a circle round an upright axis --
measured from one still wrist-camera view, from its mask's left and right edges (its silhouette) and the depth of its
front. Pure numpy: the arrays in, the numbers out (round_vessel.py feeds it the camera's frames).

Each mask row: the two edge pixels' rays are tangent to the vessel's circle at that height, so seen from above they
are the two lines from the camera that touch the circle. Their half-angle a and the front's horizontal distance s
along their bisector give the radius r = s sin a / (1 - sin a) and the axis L = s + r out along the bisector. The
radius comes mostly from the angle (dr/ds = sin a / (1 - sin a), ~0.07 for a 7 cm cup 0.6 m away), so the depth's
noise and bias hardly move it -- unlike the front's points alone, whose edges the stereo loses. Every row's axis is the
same point for a round thing: their spread is the check that it is one. The rows' radii against their height above the
table are the vessel's width profile (a paper cup's taper, a bottle's shoulder), from which the grip height is chosen."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Fit:
    xy: np.ndarray                      # the axis, base frame x/y (m)
    table_z: float                      # the table under it, as this view sees it (m)
    height_m: float                     # its top above that table (m)
    rows: np.ndarray                    # N x 2: [height above the table, diameter] (m), the rows kept, bottom first
    spread_m: float                     # the kept rows' axes' median distance from the axis
    range_m: float                      # the camera to its axis at half its height (m)
    n_rows: int = 0
    table_from: str = ""
    notes: list = field(default_factory=list)

    def diameter_at(self, h: float, window_m: float = 0.012, min_rows: int = 2) -> float | None:
        """The diameter (m) at h above the table: the median of the rows within window_m of it (None: fewer than
        min_rows there -- not seen)."""
        sel = np.abs(self.rows[:, 0] - float(h)) <= float(window_m)
        return float(np.median(self.rows[sel, 1])) if int(sel.sum()) >= int(min_rows) else None

    def widest(self, lo: float = 0.0, hi: float | None = None) -> float:
        """The widest the rows between lo and hi above the table see it (its collision radius x 2)."""
        hi = self.height_m if hi is None else hi
        sel = (self.rows[:, 0] >= lo) & (self.rows[:, 0] <= hi)
        return float(np.percentile(self.rows[sel, 1], 95)) if sel.any() else float(np.max(self.rows[:, 1]))

    def summary(self) -> dict:
        return dict(xy=[round(float(v), 4) for v in self.xy], table_z=round(self.table_z, 4),
                    height_m=round(self.height_m, 4), spread_m=round(self.spread_m, 4), range_m=round(self.range_m, 3),
                    n_rows=self.n_rows, table_from=self.table_from,
                    profile_mm=[[round(1000 * h), round(1000 * d, 1)] for h, d in profile(self)])


def profile(f: Fit, step_m: float = 0.01) -> list[tuple[float, float]]:
    """The width profile in step_m bands: [(height, diameter)] where seen."""
    out = []
    for h in np.arange(step_m / 2, f.height_m, step_m):
        d = f.diameter_at(h, step_m / 2, 1)
        if d is not None:
            out.append((float(h), d))
    return out


def grid(W: np.ndarray, uv: np.ndarray, shape) -> np.ndarray:
    """rammp_feeding.perception.world_points' points (N x 3) and their colour pixels (N x 2) -> an H x W x 3 image of
    base-frame points (nan where no depth)."""
    H, Wd = int(shape[0]), int(shape[1])
    g = np.full((H, Wd, 3), np.nan)
    uv = np.asarray(uv, int)
    ok = (uv[:, 0] >= 0) & (uv[:, 0] < Wd) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
    g[uv[ok, 1], uv[ok, 0]] = np.asarray(W, float)[ok]
    return g


def _ray(u: float, v: float, K, Rc: np.ndarray) -> np.ndarray:
    d = Rc @ np.array([(u - K.cx) / K.fx, (v - K.cy) / K.fy, 1.0])
    return d / np.linalg.norm(d)


def clipped(mask: np.ndarray, edge_px: int = 3) -> str | None:
    """Which image border the mask touches where that cuts what is measured: left / right (its silhouette), top (its
    height) -- None where it is whole. The bottom border cuts only its foot: allowed."""
    m = np.asarray(mask, bool)
    H, W = m.shape
    e = int(edge_px)
    cut = [n for n, s in (("left", m[:, :e]), ("right", m[:, W - e:]), ("top", m[:e, :])) if s.any()]
    return ", ".join(cut) or None


def table_under(mask: np.ndarray, G: np.ndarray, prior: float, tol_m: float, inner_px: int = 6,
                outer_px: int = 24, min_points: int = 40) -> tuple[float, str]:
    """The table's height round the vessel as this view sees it: the median height of the points in a ring round its
    mask that lie within tol_m of the site's table (prior) -- the depth's own bias at this view taken out of the heights
    measured from it. Too few: the prior."""
    import cv2
    m = np.asarray(mask, np.uint8)
    ring = cv2.dilate(m, np.ones((2 * outer_px + 1,) * 2, np.uint8)).astype(bool) & \
        ~cv2.dilate(m, np.ones((2 * inner_px + 1,) * 2, np.uint8)).astype(bool)
    z = G[ring][:, 2]
    z = z[np.isfinite(z) & (np.abs(z - prior) <= tol_m)]
    if len(z) < int(min_points):
        return float(prior), "the site's (%d table points round it)" % len(z)
    return float(np.median(z)), "%d table points round it" % len(z)


def rows(mask: np.ndarray, G: np.ndarray, o: np.ndarray, Rc: np.ndarray, K, band: float = 0.15,
         edge_px: int = 3, skip_px=None) -> np.ndarray:
    """The silhouette's rows -> N x 11: [the height (z) the edges touch the vessel, its radius, the axis x, y (both from
    the depth of its front), the row, the half-angle a, the bisector's x, y (seen from above), the left and right edge
    rays' rise per metre out, the front's height (z)]. skip_px [u0, v0, u1, v1]: rows whose edge falls in that box (the
    fingertips in view) left out."""
    m = np.asarray(mask, bool)
    H, W = m.shape
    o = np.asarray(o, float)
    out = []
    for v in np.nonzero(m.any(1))[0]:
        cols = np.nonzero(m[v])[0]
        if cols[0] < edge_px or cols[-1] > W - 1 - edge_px or cols[-1] - cols[0] < 4:
            continue
        if skip_px is not None and skip_px[1] <= v <= skip_px[3] and (
                skip_px[0] <= cols[0] <= skip_px[2] or skip_px[0] <= cols[-1] <= skip_px[2]):
            continue
        ul, ur = cols[0] - 0.5, cols[-1] + 0.5
        mid = (ul + ur) / 2
        fp = G[v, cols[np.abs(cols - mid) <= band * (ur - ul)]]
        fp = fp[np.isfinite(fp).all(1)]
        if len(fp) < 2:
            continue
        dl, dr = _ray(ul, v, K, Rc), _ray(ur, v, K, Rc)
        hl, hr = dl[:2] / np.linalg.norm(dl[:2]), dr[:2] / np.linalg.norm(dr[:2])
        a = 0.5 * float(np.arccos(np.clip(hl @ hr, -1.0, 1.0)))
        b = hl + hr
        b /= np.linalg.norm(b)
        s = float(np.median((fp[:, :2] - o[:2]) @ b))
        if s <= 0 or a <= 0:
            continue
        r = s * np.sin(a) / (1.0 - np.sin(a))
        L = s + r
        kl, kr = dl[2] / np.linalg.norm(dl[:2]), dr[2] / np.linalg.norm(dr[:2])
        th = np.sqrt(max(L * L - r * r, 1e-9))           # (the tangent points: this far from the camera, seen from above)
        out.append((o[2] + 0.5 * (kl + kr) * th, r, *(o[:2] + b * L), v, a, *b, kl, kr, float(np.median(fp[:, 2]))))
    return np.array(out).reshape(-1, 11)


def _at_radius(R: np.ndarray, o: np.ndarray, tz: float, radius_m: float, at_m: float | None, band_m: float):
    """rows() refitted without the depth: its axis L = radius_m / sin a out from the camera along the rows' bisector,
    from the rows within band_m of at_m above the table (every row where at_m is None: a straight can) -- then every
    row's radius L sin a and height from that L. -> (R refitted, the rows used for L) or (None, why)."""
    o = np.asarray(o, float)
    L0 = float(radius_m) / np.sin(R[:, 5])
    h0 = o[2] + 0.5 * (R[:, 8] + R[:, 9]) * np.sqrt(np.maximum(L0 ** 2 - float(radius_m) ** 2, 1e-9)) - tz
    use = np.ones(len(R), bool)
    for _ in range(2):                                   # (the band's rows by height; the heights from the band's L)
        if at_m is not None:
            use = np.abs(h0 - float(at_m)) <= float(band_m)
        if use.sum() < 3:
            return None, "%d rows of its outline within %.0f mm of %.0f mm over the table (at least 3)" % (
                int(use.sum()), 1000 * band_m, 1000 * float(at_m))
        L = float(np.median(L0[use]))
        r = L * np.sin(R[:, 5])
        h0 = o[2] + 0.5 * (R[:, 8] + R[:, 9]) * np.sqrt(np.maximum(L ** 2 - r ** 2, 1e-9)) - tz
    out = R.copy()
    out[:, 0] = h0 + tz
    out[:, 1] = r if at_m is not None else float(radius_m)
    Lrow = L0 if at_m is None else np.full(len(R), L)
    out[:, 2:4] = o[:2] + R[:, 6:8] * Lrow[:, None]
    return out, use


def fit(mask: np.ndarray, G: np.ndarray, o: np.ndarray, Rc: np.ndarray, K, table_prior: float,
        table_tol_m: float = 0.025, body: tuple = (0.12, 0.85), min_rows: int = 8,
        r_range: tuple = (0.012, 0.07), radius_m: float | None = None, radius_at_m: float | None = None,
        band_m: float = 0.015, skip_px=None, lid_m: float = 0.012) -> tuple[Fit | None, str]:
    """The vessel from its mask (H x W bool), the view's base-frame points (grid()), the colour camera's pose (o, Rc:
    base <- optical) and intrinsics K (fx, fy, cx, cy) -> (Fit, how) or (None, why). Its axis: the median of the rows'
    between body[0] and body[1] of its height (the foot's shadow and the lid's top left out); rows whose axis is
    further than 3 x their spread (at least 10 mm) from it dropped from the profile.
    radius_m (its radius at radius_at_m over the table known -- a can's anywhere (None), a cup's at its grip): fitted
    without the depth (_at_radius), its heights from table_prior -- the OAK-D Pro reads a can 0.3 m away ~25% too far, and
    the table round it with it; the outline's angle is exact there. From the depth, rows whose front is within lid_m
    of its top are its lid seen from above, not its wall: left out. skip_px: rows()."""
    m = np.asarray(mask, bool)
    cut = clipped(m)
    if cut:
        return None, "its mask is cut by the image's %s edge" % cut
    known = radius_m is not None
    tz, tfrom = (float(table_prior), "the site's") if known else table_under(m, G, float(table_prior),
                                                                              float(table_tol_m))
    R = rows(m, G, o, Rc, K, skip_px=skip_px)
    if len(R) < int(min_rows):
        return None, "%d rows of its outline with a depth at its front (at least %d)" % (len(R), int(min_rows))
    if known:
        R, used = _at_radius(R, o, tz, float(radius_m), radius_at_m, float(band_m))
        if R is None:
            return None, used
    R = R[(R[:, 1] >= r_range[0]) & (R[:, 1] <= r_range[1])]
    pts = G[m]
    pts = pts[np.isfinite(pts).all(1)]
    pts = pts[pts[:, 2] > tz + 0.005]
    if len(pts) < 30 or len(R) < int(min_rows):
        return None, "%d depth points above the table, %d rows %.0f-%.0f mm wide" % (
            len(pts), len(R), 2000 * r_range[0], 2000 * r_range[1])
    h = R[:, 0] - tz
    top = float(np.max(h)) if known else float(np.percentile(pts[:, 2], 97)) - tz
    if not known:                                        # (a row whose front is its top -- the lid, seen from above --
        R, h = R[R[:, 10] < tz + top - float(lid_m)], h[R[:, 10] < tz + top - float(lid_m)]   # is not its wall)
        if len(R) < int(min_rows):
            return None, "%d rows of its outline with their front on its wall (at least %d)" % (len(R), int(min_rows))
    core = (h >= body[0] * top) & (h <= body[1] * top)
    if core.sum() < max(3, int(min_rows) // 2):
        core = np.ones(len(R), bool)
    ax = np.median(R[core, 2:4], 0)
    dev = np.linalg.norm(R[:, 2:4] - ax, axis=1)
    spread = float(np.median(dev[core]))
    keep = dev <= max(3.0 * spread, 0.010)
    if keep.sum() < int(min_rows):
        return None, "its rows' axes disagree (%d of %d within %.0f mm): not one round thing" % (
            int(keep.sum()), len(R), 1000 * max(3.0 * spread, 0.010))
    o = np.asarray(o, float)
    f = Fit(xy=np.asarray(ax, float), table_z=tz, height_m=top, rows=np.c_[h[keep], 2 * R[keep, 1]][np.argsort(h[keep])],
            spread_m=spread, range_m=float(np.linalg.norm(np.r_[ax, tz + top / 2] - o)), n_rows=int(keep.sum()),
            table_from=tfrom)
    return f, "%d rows, their axes %.1f mm apart (median), %s, the table %s" % (
        f.n_rows, 1000 * spread, "no depth: %.0f mm across at %s" % (
            2000 * float(radius_m), "%.0f mm up" % (1000 * radius_at_m) if radius_at_m is not None else "every height")
        if known else "from the depth", tfrom)


def choose_grip(f: Fit, max_d: float, low_m: float, below_top_m: float, frac: float, step_m: float = 0.005,
                window_m: float = 0.012) -> tuple[tuple[float, float] | None, str]:
    """The grip's height above the table and the diameter there: of the heights from low_m to below_top_m under the
    top that are seen and at most max_d wide, the nearest frac of its height -> ((h, d), how) or (None, why)."""
    hi = f.height_m - float(below_top_m)
    want = float(np.clip(float(frac) * f.height_m, low_m, max(low_m, hi)))
    if hi < low_m:
        return None, "%.0f mm tall: no grip between %.0f mm over the table and %.0f mm under its top" % (
            1000 * f.height_m, 1000 * low_m, 1000 * below_top_m)
    seen, fits = [], []
    for h in np.arange(low_m, hi + 1e-9, step_m):
        d = f.diameter_at(h, window_m)
        if d is None:
            continue
        seen.append((h, d))
        if d <= max_d:
            fits.append((abs(h - want), h, d))
    if not seen:
        return None, "its width not seen between %.0f and %.0f mm over the table" % (1000 * low_m, 1000 * hi)
    if not fits:
        return None, "%.0f-%.0f mm wide between %.0f and %.0f mm over the table: wider than the open fingers take " \
            "(%.0f mm)" % (1000 * min(d for _, d in seen), 1000 * max(d for _, d in seen), 1000 * low_m, 1000 * hi,
                           1000 * max_d)
    _, h, d = min(fits)
    return (float(h), float(d)), "gripped %.0f mm over the table (%.0f mm wide there; %.0f mm wanted, %.0f%% of its " \
        "%.0f mm)" % (1000 * h, 1000 * d, 1000 * want, 100 * frac, 1000 * f.height_m)


def straw_tip(mask: np.ndarray, f: Fit, o: np.ndarray, Rc: np.ndarray, K, vessel_mask: np.ndarray | None = None,
              near_px: int = 25) -> tuple[np.ndarray | None, str]:
    """A straw's tip (base frame): its mask's topmost pixel's ray met with the upright plane through the vessel's axis
    that faces the camera (a straw leans about there; its thin depth is not used). None where the mask does not reach
    down to within near_px of the vessel's own mask (another straw)."""
    import cv2
    m = np.asarray(mask, bool)
    if not m.any():
        return None, "no straw"
    if vessel_mask is not None:
        near = cv2.dilate(np.asarray(vessel_mask, np.uint8), np.ones((2 * near_px + 1,) * 2, np.uint8)).astype(bool)
        if not (m & near).any():
            return None, "the straw is not on it"
    vs, us = np.nonzero(m)
    v0 = int(vs.min())
    u0 = float(np.mean(us[vs <= v0 + 1]))
    d = _ray(u0, v0, K, Rc)
    o = np.asarray(o, float)
    a3 = np.r_[f.xy, f.table_z]
    n = np.r_[a3[:2] - o[:2], 0.0]
    n /= np.linalg.norm(n)
    if abs(d @ n) < 1e-6:
        return None, "the straw's ray runs along its plane"
    t = float((a3 - o) @ n) / float(d @ n)
    if t <= 0:
        return None, "the straw's tip behind the camera"
    return o + t * d, "the straw's top pixel (%.0f, %d) on the plane through the axis" % (u0, v0)
