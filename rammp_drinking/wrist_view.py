"""The wrist camera on the touchscreen while the cup's handle is found and grasped (drinking.wrist_view).

Mirrors rammp_feeding/wrist_view.py and place_container/table_view.py: 800 x 500 rgb8 frames published through
RunUI.publish_overlay_image -> /engine_overlay/image_raw, opened and closed with RunUI.show_overlay / hide_overlay.
No words burned into the image (the panel carries the step text): the SAM3 handle mask tinted green (RGB 40, 220, 90
at 0.45) while the camera sits at the gaze pose, and the 3D handle opening rectangle projected in yellow (RGB 255, 230,
60, 3 px) as the arm moves into the grasp. Fails soft so an overlay problem never interrupts drinking.
"""

from __future__ import annotations

import logging
import threading
import time

import numpy as np
from PIL import Image, ImageDraw

from rammp_drinking.config import D
from rammp_feeding import scene

log = logging.getLogger("rammp")

GREEN = np.array([40.0, 220.0, 90.0])       # house style: blended 0.55 image + 0.45 colour
RING = (255, 230, 60)                       # house style: target outline colour
RING_W = 3
SIZE = (800, 500)                           # engine overlay standard size (w, h)
DEFAULT_WIN_M = (0.06, 0.04)                # fallback [height, width] when window_m and size_m are unset


def on() -> bool:
    V = D().get("wrist_view", None) or {}
    return bool(V.get("use", False))


def image_msg(rgb: np.ndarray):
    """HxWx3 uint8 RGB -> sensor_msgs/Image, rgb8."""
    from sensor_msgs.msg import Image as ImageMsg
    h, w = rgb.shape[:2]
    return ImageMsg(height=int(h), width=int(w), encoding="rgb8", is_bigendian=0, step=int(w) * 3,
                    data=np.ascontiguousarray(rgb, np.uint8).tobytes())


class WristView:
    def __init__(self, ui, robot, arm, rate_hz: float | None = None, start: bool = True):
        V = D().get("wrist_view", None) or {}
        self.ui, self.robot, self.arm = ui, robot, arm
        self.period = 1.0 / max(0.2, float(rate_hz if rate_hz is not None else V.get("rate_hz", 4.0)))
        self.crop = bool(V.get("crop", True))
        self.margin = float(V.get("crop_margin", 0.45))
        self._lock = threading.Lock()
        self._state = dict(handle=None, q0=None, mask=None, win_m=DEFAULT_WIN_M, mask_box=None,
                           align_mode=False, align_gap_m=0.015)
        self._want_shown, self._is_shown = False, False
        self._quit = threading.Event()
        self._wake = threading.Event()
        self._failed = False
        self.frames = 0
        self._thread = threading.Thread(target=self._run, name="drink_wrist_view", daemon=True)
        if start:
            self._thread.start()

    # ---- engine side: never blocks, never raises
    def look(self) -> None:
        """Finding the cup / handle: live wrist view shown."""
        with self._lock:
            self._state.update(handle=None, q0=None, mask=None, mask_box=None)
            self._want_shown = True
        self._wake.set()

    def aim(self, handle) -> None:
        """Handle found: highlight it on the live feed."""
        if handle is None:
            return
        try:
            v = getattr(handle, "_view", None)
            mask = getattr(v, "mask", None)
            q0 = getattr(v, "q", None)
            win = getattr(v, "window_m", None)
            if win is not None and len(win) == 2:
                win_m = (float(win[0]), float(win[1]))
            elif getattr(handle, "size_m", None) and len(handle.size_m) == 2:
                win_m = (max(0.03, float(handle.size_m[0]) * 0.75), max(0.025, float(handle.size_m[1]) * 0.75))
            else:
                win_m = DEFAULT_WIN_M
            mask_box = None
            if mask is not None and np.asarray(mask).any():
                vv, uu = np.nonzero(mask)
                cx, cy = float(uu.mean()), float(vv.mean())
                half = max(float(np.ptp(uu)), float(np.ptp(vv)), 80.0) / 2.0 * (1.0 + self.margin)
                mask_box = (cx, cy, half)
            with self._lock:
                self._state.update(handle=handle, q0=q0, mask=mask, win_m=win_m, mask_box=mask_box)
                self._want_shown = True
        except Exception as e:  # noqa: BLE001
            self._fail("aim", e)
        self._wake.set()

    def align_mode(self, active: bool, gap_m: float = 0.015) -> None:
        """Close-up pre-insert alignment check: zoomed wrist feed with vertical gripper-tips center line."""
        with self._lock:
            self._state["align_mode"] = bool(active)
            self._state["align_gap_m"] = float(gap_m)
            if active:
                self._want_shown = True
        self._wake.set()

    def hide(self) -> None:
        """Arm leaving the cup (carry / sip): close overlay feed."""
        with self._lock:
            self._want_shown = False
        self._wake.set()

    def close(self) -> None:
        self._quit.set()
        self.hide()
        if self._thread.is_alive() and threading.current_thread() is not self._thread:
            self._thread.join(timeout=1.0)
        if self._is_shown:
            try:
                self.ui.hide_overlay()
            except Exception:  # noqa: BLE001
                pass
            self._is_shown = False

    # ---- worker thread
    def _fail(self, what: str, e: Exception) -> None:
        if not self._failed:
            log.warning("  wrist view: %s failed (%s: %s) -- the view stops, drinking goes on",
                        what, type(e).__name__, e)
        self._failed = True

    def _run(self) -> None:
        while not self._quit.is_set() or self._is_shown:
            t0 = time.time()
            with self._lock:
                want = self._want_shown and not self._failed
            try:
                if want:
                    rgb = self._frame()
                    if rgb is not None and self.ui.publish_overlay_image(image_msg(rgb)):
                        self.frames += 1
                        if not self._is_shown:
                            self.ui.show_overlay()
                            self._is_shown = True
                            log.info("  wrist view: shown on the screen (drinking.wrist_view)")
                elif self._is_shown:
                    self.ui.hide_overlay()
                    self._is_shown = False
                    log.info("  wrist view: hidden (%d frames sent)", self.frames)
            except Exception as e:  # noqa: BLE001
                self._fail("a frame", e)
                if self._is_shown:
                    try:
                        self.ui.hide_overlay()
                    except Exception:  # noqa: BLE001
                        pass
                    self._is_shown = False
            if self._quit.is_set() and not self._is_shown:
                break
            with self._lock:
                fast_align = bool(self._state.get("align_mode", False))
            period = min(self.period, 1.0 / 6.0) if fast_align else self.period
            self._wake.wait(max(0.0, period - (time.time() - t0)))
            self._wake.clear()

    def _frame(self) -> np.ndarray | None:
        cam = self.robot.cameras["camera"]
        c = getattr(cam, "colour", None)
        if isinstance(c, tuple):
            from rammp_feeding.ros import image_array
            rgb = image_array(c[1])
        elif c is None and hasattr(cam, "cv"):
            return None
        else:
            rgb = cam.frame(after=0.0, wait_s=0.2)[1]
        q = self.robot.joints()
        with self._lock:
            s = dict(self._state)
        return self.draw(rgb, q, s)

    def _gripper_center_px(self, gap_m: float) -> tuple[float, float | None, float | None] | None:
        """Project the closed gripper-tips center axis (+z in tool frame at z = fingertip_m + gap_m) and optional
        +-8 mm finger-width edges into wrist camera pixel coordinates."""
        try:
            t_tc = scene.cam_in_tool()
            R_tc = scene.cam_rot()
            ft = float(D().grasp.get("fingertip_m", 0.048) or 0.048)
            z_pln = ft + max(0.0, float(gap_m))
            p_ctr = R_tc.T @ (np.array([0.0, 0.0, z_pln]) - t_tc)
            if p_ctr[2] <= 0.02:
                return None
            u_c, _ = self.arm.cam.pixel(p_ctr[:, None])
            u_center = float(u_c[0])
            # +-8 mm closed-finger outer boundary along camera horizontal (+u) axis at the handle plane
            half_w = 0.008
            p_l = R_tc.T @ (np.array([0.0, 0.0, z_pln]) - half_w * R_tc[:, 0] - t_tc)
            p_r = R_tc.T @ (np.array([0.0, 0.0, z_pln]) + half_w * R_tc[:, 0] - t_tc)
            u_l = float(self.arm.cam.pixel(p_l[:, None])[0][0]) if p_l[2] > 0.02 else None
            u_r = float(self.arm.cam.pixel(p_r[:, None])[0][0]) if p_r[2] > 0.02 else None
            return u_center, u_l, u_r
        except Exception:  # noqa: BLE001
            return None

    def draw(self, rgb: np.ndarray, q, s: dict) -> np.ndarray:
        """Render an 800x500 RGB overlay frame: either zoomed alignment view with vertical gripper-tips center line
        (align_mode), or green handle mask (at gaze) + yellow 3D window outline."""
        im = np.array(rgb, np.uint8, copy=True)
        H, W = im.shape[:2]
        if s.get("align_mode"):
            gap_m = float(s.get("align_gap_m", 0.015))
            gp = self._gripper_center_px(gap_m)
            u_ctr = gp[0] if gp is not None else W / 2.0
            # Crisp 2x zoom on the lower-center frame where handle posts + top bar + closed fingertips sit
            bw = min(float(W), 400.0)
            bh = min(float(H), bw / (SIZE[0] / SIZE[1]))
            cx = min(max(float(u_ctr), bw / 2.0), float(W) - bw / 2.0)
            x0, x1 = cx - bw / 2.0, cx + bw / 2.0
            y1 = float(H)
            y0 = max(0.0, y1 - bh)
            out = Image.fromarray(im).resize(SIZE, Image.BILINEAR, box=(x0, y0, x1, y1))
            sx = SIZE[0] / (x1 - x0)
            draw = ImageDraw.Draw(out)
            # Subtle +-8 mm closed-finger outer guide lines (dashed cyan)
            if gp is not None:
                for u_edge in (gp[1], gp[2]):
                    if u_edge is not None:
                        xe = float((u_edge - x0) * sx)
                        for y_dash in range(0, SIZE[1], 18):
                            draw.line([(xe, y_dash), (xe, min(SIZE[1], y_dash + 9))], fill=(0, 210, 255), width=2)
            # Crisp vertical gripper-tips center line (high-contrast bright green with dark outline)
            xc = float((u_ctr - x0) * sx)
            draw.line([(xc - 2, 0), (xc - 2, SIZE[1])], fill=(0, 0, 0), width=1)
            draw.line([(xc + 2, 0), (xc + 2, SIZE[1])], fill=(0, 0, 0), width=1)
            draw.line([(xc, 0), (xc, SIZE[1])], fill=(0, 255, 120), width=3)
            # Small crosshair tick near bottom where closed fingertips sit
            draw.line([(xc - 18, SIZE[1] - 28), (xc + 18, SIZE[1] - 28)], fill=(0, 255, 120), width=2)
            return np.asarray(out)

        h = s.get("handle")
        o, Rc = scene.camera_pose(self.arm, q)
        still = h is not None and s.get("q0") is not None and np.max(np.abs(np.subtract(q, s["q0"]))) < 0.5
        if still:
            m = s.get("mask")
            if m is not None and np.asarray(m).shape == im.shape[:2]:
                im[m] = (0.55 * im[m] + 0.45 * GREEN).astype(np.uint8)

        # Project the 3D handle opening rectangle (corners in handle's plane: x up, y across)
        corners_px = None
        center_px = None
        if h is not None:
            hh, ww = s.get("win_m") or DEFAULT_WIN_M
            local = np.array([
                [-hh / 2, -ww / 2, 0.0],
                [-hh / 2, +ww / 2, 0.0],
                [+hh / 2, +ww / 2, 0.0],
                [+hh / 2, -ww / 2, 0.0],
                [-hh / 2, -ww / 2, 0.0],
            ], float)
            P = h.p[:, None] + h.R @ local.T
            pc = Rc.T @ (P - o[:, None])
            if (pc[2] > 0.02).all():
                u, v = self.arm.cam.pixel(pc)
                corners_px = (u, v)
            pc0 = Rc.T @ (h.p - o)
            if pc0[2] > 0.02:
                u0, v0 = self.arm.cam.pixel(pc0[:, None])
                center_px = (float(u0[0]), float(v0[0]))

        box = self._frame_box(W, H, still, s.get("mask_box"), corners_px) if self.crop else (0.0, 0.0, float(W), float(H))
        x0, y0, x1, y1 = box
        out = Image.fromarray(im).resize(SIZE, Image.BILINEAR, box=box)
        sx, sy = SIZE[0] / (x1 - x0), SIZE[1] / (y1 - y0)
        draw = ImageDraw.Draw(out)
        if corners_px is not None:
            pts = [(float((uu - x0) * sx), float((vv - y0) * sy)) for uu, vv in zip(*corners_px)]
            draw.line(pts, fill=RING, width=RING_W, joint="curve")
        if center_px is not None:
            cx, cy = (center_px[0] - x0) * sx, (center_px[1] - y0) * sy
            r = 8.0
            draw.ellipse([cx - r, cy - r, cx + r, cy + r], outline=RING, width=RING_W)
        return np.asarray(out)

    def _frame_box(self, W: int, H: int, still: bool, mask_box, corners_px) -> tuple[float, float, float, float]:
        full = (0.0, 0.0, float(W), float(H))
        ar = SIZE[0] / SIZE[1]
        if still and mask_box is not None:
            cx, cy, half = mask_box
            bw, bh = 2.0 * half, 2.0 * half
        elif corners_px is not None:
            u, v = corners_px
            cx, cy = float(np.mean(u[:-1])), float(np.mean(v[:-1]))
            bw = max(float(np.ptp(u)) * (1.0 + 2.0 * self.margin), 160.0)
            bh = max(float(np.ptp(v)) * (1.0 + 2.0 * self.margin), 120.0)
        else:
            return full
        bw, bh = max(bw, bh * ar), max(bh, bw / ar)
        if bw >= W or bh >= H:
            return full
        cx = min(max(float(cx), bw / 2.0), W - bw / 2.0)
        cy = min(max(float(cy), bh / 2.0), H - bh / 2.0)
        return (cx - bw / 2.0, cy - bh / 2.0, cx + bw / 2.0, cy + bh / 2.0)
