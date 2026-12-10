"""Learned cup-handle + opening segmentation model (YOLO26n-seg ONNX via OpenCV DNN).

Runs purely on CPU with OpenCV's built-in DNN backend (~65 ms on Jetson Orin ARM64, zero extra packages, zero GPU
memory, zero TensorRT engine build). Predicts two classes on 640x400 wrist-camera frames:
  0: handle   - the blue C-shaped cup handle (excluding any occluding straw/object)
  1: opening  - the full un-occluded rectangular opening inside the handle (bridges straws crossing the window)

Used by rammp_drinking/handle.py as the fast primary finder (`drinking.handle.finder: model_sam3`) with automatic
fallback to SAM3 whenever the model is absent or returns no valid detection.
"""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

log = logging.getLogger("rammp")

IMGSZ = (416, 640)  # (h, w) matching Ultralytics export & 640x400 wrist camera frames
WEIGHTS = Path(__file__).resolve().parent / "models" / "handle_seg.onnx"
NAMES = ("handle", "opening")
CONF = 0.35
IOU = 0.45
MIN_HANDLE_PX = 200
MIN_OPENING_PX = 100

_NETS: dict[Path, cv2.dnn.Net] = {}
LOCK = threading.RLock()


def available(weights: Path | str = WEIGHTS) -> bool:
    return Path(weights).is_file()


def load(weights: Path | str = WEIGHTS, log_fn=None) -> cv2.dnn.Net:
    p = Path(weights)
    if not p.is_file():
        raise FileNotFoundError(f"handle segmentation ONNX not found: {p}")
    with LOCK:
        if p not in _NETS:
            net = cv2.dnn.readNetFromONNX(str(p))
            _NETS[p] = net
            if log_fn is not None:
                log_fn(f"handle model: loaded {p.name} (cv2.dnn CPU)")
        return _NETS[p]


def _letterbox(rgb: np.ndarray, target_hw: tuple[int, int] = IMGSZ) -> tuple[np.ndarray, float, int, int]:
    """Ultralytics-compatible letterbox: scale to fit target_hw, centered pad with 114."""
    h, w = rgb.shape[:2]
    th, tw = target_hw
    r = min(th / float(h), tw / float(w))
    nw, nh = int(round(w * r)), int(round(h * r))
    dw, dh = (tw - nw) / 2.0, (th - nh) / 2.0
    if (w, h) != (nw, nh):
        resized = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
    else:
        resized = rgb
    top = int(round(dh - 0.1))
    bottom = int(round(dh + 0.1))
    left = int(round(dw - 0.1))
    right = int(round(dw + 0.1))
    out = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    if out.shape[:2] != (th, tw):
        out = cv2.resize(out, (tw, th), interpolation=cv2.INTER_LINEAR)
    return out, r, left, top


def _decode_outputs(outs: list[np.ndarray], orig_hw: tuple[int, int], r: float, pad_x: int, pad_y: int,
                    conf: float = CONF, iou: float = IOU) -> list[dict]:
    """Decode YOLO-seg ONNX outputs: pred (1, 4+nc+32, N) and proto (1, 32, mh, mw)."""
    pred = next((o for o in outs if o.ndim == 3), None)
    proto = next((o for o in outs if o.ndim == 4), None)
    if pred is None or proto is None:
        return []
    # pred: (1, C, N) -> (N, C)
    p = pred[0].T if pred.shape[1] < pred.shape[2] else pred[0]
    proto = proto[0]  # (nm, mh, mw)
    nm, mh, mw = proto.shape
    nc = p.shape[1] - 4 - nm
    if nc <= 0:
        return []

    cls_scores = p[:, 4:4 + nc]
    cls_ids = np.argmax(cls_scores, axis=1)
    scores = cls_scores[np.arange(len(cls_ids)), cls_ids]
    keep = scores >= float(conf)
    if not np.any(keep):
        return []

    p = p[keep]
    cls_ids = cls_ids[keep]
    scores = scores[keep]

    cx, cy, bw, bh = p[:, 0], p[:, 1], p[:, 2], p[:, 3]
    x1 = cx - 0.5 * bw
    y1 = cy - 0.5 * bh
    x2 = cx + 0.5 * bw
    y2 = cy + 0.5 * bh
    mask_coeffs = p[:, 4 + nc:]

    th, tw = IMGSZ
    oh, ow = orig_hw
    proto_flat = proto.reshape(nm, -1)  # (nm, mh*mw)

    results = []
    # Class-wise NMS so 'opening' inside 'handle' is never suppressed by 'handle'!
    for cid in range(nc):
        idxs = np.nonzero(cls_ids == cid)[0]
        if len(idxs) == 0:
            continue
        boxes_xywh = np.stack([x1[idxs], y1[idxs], bw[idxs], bh[idxs]], axis=1).tolist()
        sc_list = scores[idxs].astype(float).tolist()
        nms = cv2.dnn.NMSBoxes(boxes_xywh, sc_list, float(conf), float(iou))
        if len(nms) == 0:
            continue
        for k in np.asarray(nms).reshape(-1):
            j = int(idxs[int(k)])
            # Reconstruct mask in prototype resolution -> letterbox -> original (oh, ow)
            logits = (mask_coeffs[j] @ proto_flat).reshape(mh, mw)
            prob = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
            up = cv2.resize(prob.astype(np.float32), (tw, th), interpolation=cv2.INTER_LINEAR)
            # Crop box in letterbox space
            bx1 = max(0, int(np.floor(x1[j])))
            by1 = max(0, int(np.floor(y1[j])))
            bx2 = min(tw, int(np.ceil(x2[j])))
            by2 = min(th, int(np.ceil(y2[j])))
            cropped = np.zeros((th, tw), np.float32)
            if bx2 > bx1 and by2 > by1:
                cropped[by1:by2, bx1:bx2] = up[by1:by2, bx1:bx2]
            # Un-letterbox back to original image coordinates
            valid_w = max(1, int(round(ow * r)))
            valid_h = max(1, int(round(oh * r)))
            unpad = cropped[pad_y:pad_y + valid_h, pad_x:pad_x + valid_w]
            if unpad.size == 0:
                continue
            full = cv2.resize(unpad, (ow, oh), interpolation=cv2.INTER_LINEAR) > 0.5
            ys, xs = np.nonzero(full)
            if len(xs) == 0:
                continue
            box = [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]
            results.append(dict(cls=int(cid), score=float(scores[j]), box=box, mask=full))
    return results


def _match_opening(handle_det: dict, openings: list[dict]) -> tuple[int | None, np.ndarray | None, float]:
    """Match the best predicted 'opening' mask belonging to `handle_det` -> (opening_index, mask, score)."""
    if not openings:
        return None, None, 0.0
    hx1, hy1, hx2, hy2 = handle_det["box"]
    pad_x = 0.25 * max(1.0, hx2 - hx1)
    pad_y = 0.25 * max(1.0, hy2 - hy1)
    best_i, best_m, best_s = None, None, 0.0
    for idx, op in enumerate(openings):
        m = op["mask"]
        if int(m.sum()) < MIN_OPENING_PX:
            continue
        ox1, oy1, ox2, oy2 = op["box"]
        # Match if opening centroid lies in padded handle box OR handle box overlaps opening box
        ix1, iy1 = max(hx1 - pad_x, ox1), max(hy1 - pad_y, oy1)
        ix2, iy2 = min(hx2 + pad_x, ox2), min(hy2 + pad_y, oy2)
        if ix2 <= ix1 or iy2 <= iy1:
            continue
        if op["score"] > best_s:
            best_i, best_m, best_s = idx, m, float(op["score"])
    return best_i, best_m, best_s


def detect(rgb: np.ndarray, conf: float = CONF, weights: Path | str = WEIGHTS,
           log_fn=None) -> tuple[list, str]:
    """Run handle_seg.onnx on RGB image -> (list of SimpleNamespace(label, score, box, mask, opening_mask,
    opening_score), summary_str). Handle fragments split by a straw across the same opening are merged."""
    t0 = time.monotonic()
    net = load(weights, log_fn=log_fn)
    lb, r, pad_x, pad_y = _letterbox(rgb, IMGSZ)
    blob = np.ascontiguousarray(lb.transpose(2, 0, 1)[None].astype(np.float32) / 255.0)
    with LOCK:
        net.setInput(blob)
        outs = list(net.forward(net.getUnconnectedOutLayersNames()))
    raw = _decode_outputs(outs, rgb.shape[:2], r, pad_x, pad_y, conf=conf)
    handles = [d for d in raw if d["cls"] == 0 and int(d["mask"].sum()) >= MIN_HANDLE_PX]
    openings = [d for d in raw if d["cls"] == 1 and int(d["mask"].sum()) >= MIN_OPENING_PX]

    # Merge any handle fragments that belong to the same opening (e.g., straw cutting across the handle)
    grouped: dict[int, list[dict]] = {}
    unmatched: list[dict] = []
    for hd in sorted(handles, key=lambda d: -d["score"]):
        oi, _, _ = _match_opening(hd, openings)
        if oi is not None:
            grouped.setdefault(oi, []).append(hd)
        else:
            unmatched.append(hd)

    dets = []
    for oi, grp in grouped.items():
        mask = np.zeros(rgb.shape[:2], bool)
        for g in grp:
            mask |= g["mask"]
        ys, xs = np.nonzero(mask)
        box = [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]
        op = openings[oi]
        dets.append(SimpleNamespace(
            label="handle_model",
            score=float(max(g["score"] for g in grp)),
            box=box,
            mask=mask,
            opening_mask=op["mask"],
            opening_score=float(op["score"]),
        ))
    for hd in unmatched:
        dets.append(SimpleNamespace(
            label="handle_model",
            score=float(hd["score"]),
            box=hd["box"],
            mask=hd["mask"],
            opening_mask=None,
            opening_score=0.0,
        ))
    dets.sort(key=lambda d: (d.opening_mask is None, -d.score))
    ms = 1000.0 * (time.monotonic() - t0)
    if dets:
        d0 = dets[0]
        op_str = f", opening {d0.opening_score:.2f} ({int(d0.opening_mask.sum())} px)" if d0.opening_mask is not None else ", no opening cls"
        said = f"{len(dets)} handle(s) (best {d0.score:.2f}, {int(d0.mask.sum())} px{op_str}), {ms:.0f} ms"
    else:
        said = f"no handle, {ms:.0f} ms"
    return dets, said


def warm(weights: Path | str = WEIGHTS, log_fn=None) -> None:
    if not available(weights):
        return
    detect(np.zeros((400, 640, 3), np.uint8), weights=weights, log_fn=log_fn)
