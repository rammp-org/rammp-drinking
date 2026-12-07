"""The sip's mouth judged before it is approached: rammp_feeding's deliver.observe_mouth (its looks, its open-mouth wait,
its depth on the lips), with a reading far from the user ignored and looked for again until the wait runs out.

rammp_feeding accepts any mouth with depth on the lips; it has no check of where the mouth is. On Snorlax 2026-12-07
a mouth read 1.2 m from the camera at (-0.519 -0.863 0.912), 0.6 m from the seated user's last one (-0.253 -0.311
0.686), was approached, and the approach failed "IK fails at 89% ... the user out of reach from here". Here a mouth
further than drinking.sip.max_from_last_m from the last one accepted (last_mouth.json, the file rammp_feeding keeps,
at most drinking.sip.last_max_age_s old), or outside drinking.sip.mouth_box_m where set, is ignored: last_mouth.json
and the planner's user put back as they were, the arm back where the look started (the second look moves it), and
the mouth looked for again in what is left of the open-mouth wait; none in time is the same as no open mouth (7).
"""

from __future__ import annotations

import json
import logging
import time

import numpy as np

from rammp_drinking.config import cfg

log = logging.getLogger("rammp")


def settings() -> dict:
    """drinking.sip's check (defaults in code too: an overlay over an older image's drinking.yaml)."""
    S = cfg.drinking.get("sip", None) or {}
    far = S.get("max_from_last_m", 0.25)
    return dict(max_from_last_m=None if far is None else float(far),
                last_max_age_s=float(S.get("last_max_age_s", 14400.0)), box=S.get("mouth_box_m", None))


def last_mouth(max_age_s: float, now: float | None = None) -> tuple[str | None, np.ndarray | None]:
    """last_mouth.json's text (to put back) and its mouth where it is at most max_age_s old (else None)."""
    from rammp_feeding.deliver import _last_mouth_file
    p = _last_mouth_file()
    try:
        text = p.read_text()
        d = json.loads(text)
    except (OSError, ValueError):
        return None, None
    now = time.time() if now is None else now
    try:
        fresh = now - float(d.get("t", 0.0)) <= max_age_s
        return text, (np.array(d["mouth"], float) if fresh else None)
    except (KeyError, TypeError, ValueError):
        return text, None


def implausible(mouth, last, S: dict) -> str | None:
    """Why `mouth` is not taken (the sentence for the log), or None."""
    m = np.asarray(mouth, float)
    box = S.get("box")
    if box is not None:
        lo, hi = np.asarray(box[0], float), np.asarray(box[1], float)
        if np.any(m < lo) or np.any(m > hi):
            return "outside drinking.sip.mouth_box_m"
    far = S.get("max_from_last_m")
    if far is not None and last is not None:
        d = float(np.linalg.norm(m - np.asarray(last, float)))
        if d > far:
            return "%.0f mm from the last mouth accepted (%.3f %.3f %.3f; at most %.0f mm)" % (
                1000 * d, *np.asarray(last, float), 1000 * far)
    return None


def observe(robot, arm, face, out, wait_open: bool = True, open_timeout_s: float | None = None):
    """deliver.observe_mouth's (rc, mouth), a mouth judged implausible ignored and looked for again (above)."""
    from rammp_feeding import deliver, record, scene
    S = settings()
    text, last = last_mouth(S["last_max_age_s"])
    if S["box"] is None and (S["max_from_last_m"] is None or last is None):
        return deliver.observe_mouth(robot, arm, face, out, wait_open, open_timeout_s)
    DL = cfg.delivery
    end = time.monotonic() + float(DL.open_mouth_timeout_s if open_timeout_s is None else open_timeout_s)
    T0, R0 = arm.tool()
    while True:
        rc, mouth = deliver.observe_mouth(robot, arm, face, out, wait_open, max(0.5, end - time.monotonic()))
        if rc != 0 or mouth is None:
            return rc, mouth
        why = implausible(mouth, last, S)
        if why is None:
            return rc, mouth
        log.warning("    the mouth at (%.3f %.3f %.3f) ignored: %s -- looking again", *mouth, why)
        record.event("mouth_ignored", mouth=[float(v) for v in mouth], why=why,
                     last=None if last is None else [float(v) for v in last])
        scene.measured_mouth(None)                           # (the user in the planner's world: not from this one)
        if text is not None:
            try:
                deliver._last_mouth_file().write_text(text)  # (the last one accepted kept as the last one)
            except OSError:
                pass
        if time.monotonic() >= end:
            log.info("    no plausible mouth within the open-mouth wait")
            return 7, None
        T, _ = arm.tool()
        if float(np.linalg.norm(np.asarray(T) - np.asarray(T0))) > 0.01:   # (the second look moved it)
            arm.straight(T0, R0, float(DL.look_mps), "back to the first look", carrying=True)
