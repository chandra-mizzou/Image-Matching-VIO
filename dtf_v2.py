#!/usr/bin/env python3
import argparse
import csv
import time
import warnings
from collections import defaultdict, deque
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort

# Optional: silence known deprecation warning from deep_sort dependency chain
warnings.filterwarnings("ignore", message="pkg_resources is deprecated as an API", category=UserWarning)


# ===================== Args =====================

def parse_args():
    p = argparse.ArgumentParser(description="YOLOv8 + DeepSORT robust target tracking/selection")
    p.add_argument("--input", type=str, required=True, help="Input video path")
    p.add_argument("--output", type=str, default="tracked_output.mp4", help="Output video path")
    p.add_argument("--csv", type=str, default="selected_offsets.csv", help="CSV output path")
    p.add_argument("--model", type=str, default="yolov8n.pt", help="YOLO model")
    p.add_argument("--conf", type=float, default=0.35, help="Detection confidence threshold")
    p.add_argument("--iou", type=float, default=0.45, help="NMS IoU threshold")

    p.add_argument(
        "--target-classes",
        nargs="+",
        default=None,
        help="Classes to detect/track, e.g. --target-classes person car"
    )

    p.add_argument("--display", action="store_true", help="Show live display window for click selection")
    p.add_argument("--no-flow", action="store_true", help="Disable optical-flow tile (arrows can still be drawn)")
    p.add_argument("--no-flow-arrows", action="store_true", help="Disable drawing optical-flow arrows on tracked view")
    p.add_argument("--flow-arrow-step", type=int, default=24, help="Arrow grid step in pixels")
    p.add_argument("--flow-arrow-scale", type=float, default=2.0, help="Arrow length scale applied to flow vectors")
    p.add_argument("--flow-arrow-min-mag", type=float, default=0.6, help="Minimum flow magnitude to draw an arrow")
    p.add_argument("--display-layout", choices=["row", "grid"], default="grid",
                   help="Display-only layout; output video remains in a single row")
    p.add_argument("--display-max-width", type=int, default=1280, help="Max display width (px)")
    p.add_argument("--display-max-height", type=int, default=720, help="Max display height (px)")
    p.add_argument("--panel-width", type=int, default=420, help="Info panel width (px) when tiling window/video")
    p.add_argument("--click-nearest-threshold", type=float, default=120.0,
                   help="If click outside bboxes, nearest center within this px threshold can be selected")

    # Recovery controls
    p.add_argument("--recover-max-missing", type=int, default=30,
                   help="Maximum missing frames for selected target recovery")
    p.add_argument("--recover-ref-frames", type=int, default=30,
                   help="Reference frame count for shift tolerance interpolation")
    p.add_argument("--recover-shift-at-1", type=float, default=50.0,
                   help="Allowed center shift (px) after 1 missing frame")
    p.add_argument("--recover-shift-at-ref", type=float, default=50.0,
                   help="Allowed center shift (px) at recover-ref-frames")
    p.add_argument("--recover-shift-growth-after-ref", type=float, default=0.5,
                   help="Extra shift tolerance px/frame after ref frames")
    p.add_argument("--recover-max-shift-px", type=float, default=220.0,
                   help="Hard cap for allowed shift tolerance in px")
    p.add_argument("--recover-min-iou", type=float, default=0.01,
                   help="Minimum IoU gate for close-frame recovery")
    p.add_argument("--recover-min-area-ratio", type=float, default=0.45,
                   help="Minimum area similarity ratio min(a/b,b/a)")
    p.add_argument("--recover-same-class", action="store_true",
                   help="Require same class while recovering selected target")
    p.add_argument("--recover-score-gap", type=float, default=0.10,
                   help="Min score gap between best and second candidate to avoid ambiguous recovery")

    # Visualization + smoothing
    p.add_argument("--tail-length", type=int, default=30, help="Trajectory tail length")
    p.add_argument("--kalman-process-noise", type=float, default=1e-2, help="Kalman process noise")
    p.add_argument("--kalman-measurement-noise", type=float, default=5e-1, help="Kalman measurement noise")

    p.add_argument("--embedder-gpu", action="store_true", help="Use GPU for DeepSORT embedder")
    p.add_argument("--max-frames", type=int, default=0,
                   help="Process at most this many frames (0 = process entire video)")
    p.add_argument("--proc-scale", type=float, default=1.0,
                   help="Downscale factor for YOLO processing only (e.g. 0.5). Output remains full-res.")
    return p.parse_args()


# ===================== Utilities =====================

def clamp(v, lo, hi):
    return max(lo, min(v, hi))


def bbox_iou(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def area_ratio(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    aa = max(1.0, float((ax2 - ax1) * (ay2 - ay1)))
    bb = max(1.0, float((bx2 - bx1) * (by2 - by1)))
    return min(aa / bb, bb / aa)


def point_in_box(px, py, x1, y1, x2, y2):
    return x1 <= px <= x2 and y1 <= py <= y2


def draw_info_panel(panel: np.ndarray, title: str, lines: List[str], dx: Optional[float], dy: Optional[float]):
    """
    Render offset/status text to a dedicated panel (no drawing on the video frame).
    """
    h, w = panel.shape[:2]
    panel[:] = 0

    # translucent-ish background blocks
    cv2.rectangle(panel, (0, 0), (w - 1, h - 1), (20, 20, 20), -1)

    y = 30
    cv2.putText(panel, title, (14, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    y += 18
    cv2.line(panel, (14, y), (w - 14, y), (60, 60, 60), 2)
    y += 28

    for line in lines:
        cv2.putText(panel, line, (14, y), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (240, 240, 240), 2)
        y += 26

    # Mini offset indicator
    box_top = max(y + 16, int(h * 0.62))
    box_h = h - box_top - 18
    box_w = w - 28
    x0, y0 = 14, box_top
    x1, y1 = x0 + box_w, y0 + box_h
    cv2.rectangle(panel, (x0, y0), (x1, y1), (60, 60, 60), 2)
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    cv2.line(panel, (cx, y0), (cx, y1), (45, 45, 45), 1)
    cv2.line(panel, (x0, cy), (x1, cy), (45, 45, 45), 1)

    if dx is not None and dy is not None:
        # map pixels to this mini box with soft clamp
        # (purely visual; doesn't affect CSV)
        scale = 0.25  # px -> panel units
        px = int(cx + clamp(dx * scale, -box_w * 0.45, box_w * 0.45))
        py = int(cy + clamp(dy * scale, -box_h * 0.45, box_h * 0.45))
        cv2.arrowedLine(panel, (cx, cy), (px, py), (0, 165, 255), 2, tipLength=0.18)
        cv2.circle(panel, (px, py), 5, (0, 165, 255), -1)
        cv2.putText(panel, "dx,dy indicator", (x0, y0 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (170, 170, 170), 2)


def flow_to_bgr(flow: np.ndarray) -> np.ndarray:
    """
    Convert dense optical flow (H,W,2) to a BGR visualization.
    Hue encodes direction, value encodes magnitude.
    """
    h, w = flow.shape[:2]
    fx = flow[..., 0]
    fy = flow[..., 1]
    mag, ang = cv2.cartToPolar(fx, fy, angleInDegrees=False)

    hsv = np.zeros((h, w, 3), dtype=np.uint8)
    hsv[..., 0] = ((ang * 180.0 / np.pi) / 2.0).astype(np.uint8)  # [0..180)
    hsv[..., 1] = 255
    hsv[..., 2] = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def draw_flow_arrows(
    img: np.ndarray,
    flow: np.ndarray,
    step: int = 24,
    scale: float = 2.0,
    min_mag: float = 0.6,
    color: Tuple[int, int, int] = (255, 255, 0),
):
    """
    Draw a sparse arrow field on img using dense optical flow vectors.
    Arrows are drawn on a grid (every `step` px). Only vectors above `min_mag` are drawn.
    """
    if flow is None:
        return
    h, w = img.shape[:2]
    step = max(6, int(step))
    for y in range(step // 2, h, step):
        for x in range(step // 2, w, step):
            fx, fy = flow[y, x]
            mag = float((fx * fx + fy * fy) ** 0.5)
            if mag < float(min_mag):
                continue
            x2 = int(round(x + fx * float(scale)))
            y2 = int(round(y + fy * float(scale)))
            x2 = int(clamp(x2, 0, w - 1))
            y2 = int(clamp(y2, 0, h - 1))
            cv2.arrowedLine(img, (x, y), (x2, y2), color, 1, tipLength=0.25)


def pick_track_from_click(track_infos, click_xy, nearest_thresh):
    if click_xy is None or not track_infos:
        return None

    cx, cy = click_xy

    # Priority 1: click inside bbox
    inside = []
    for t in track_infos:
        if point_in_box(cx, cy, t["x1"], t["y1"], t["x2"], t["y2"]):
            area = (t["x2"] - t["x1"]) * (t["y2"] - t["y1"])
            inside.append((area, t))
    if inside:
        inside.sort(key=lambda z: z[0])  # smallest containing bbox
        return inside[0][1]

    # Priority 2: nearest center (if close enough)
    best = None
    best_d = 1e18
    for t in track_infos:
        d = ((t["cx"] - cx) ** 2 + (t["cy"] - cy) ** 2) ** 0.5
        if d < best_d:
            best_d = d
            best = t
    if best is not None and best_d <= nearest_thresh:
        return best
    return None


def select_nearest_to_center(track_infos, fx, fy):
    if not track_infos:
        return None
    best = None
    best_d = 1e18
    for t in track_infos:
        d = ((t["cx"] - fx) ** 2 + (t["cy"] - fy) ** 2) ** 0.5
        if d < best_d:
            best_d = d
            best = t
    return best


# ===================== Unique alias manager =====================

class AliasManager:
    """
    Unique labels are generated once and never reused for a different identity.
    Example: Person 001, Person 002, Car 001 ...
    """
    def __init__(self):
        self.class_count = defaultdict(int)
        self.track_to_alias = {}

    def _new_alias(self, cls_name: str) -> str:
        key = cls_name.lower()
        self.class_count[key] += 1
        return f"{cls_name.capitalize()} {self.class_count[key]:03d}"

    def ensure_alias(self, track_id: int, cls_name: str) -> str:
        if track_id in self.track_to_alias:
            return self.track_to_alias[track_id]
        alias = self._new_alias(cls_name)
        self.track_to_alias[track_id] = alias
        return alias

    def force_alias(self, track_id: int, alias: str):
        # Ensure same alias doesn't map to another active track
        for tid, a in list(self.track_to_alias.items()):
            if a == alias and tid != track_id:
                del self.track_to_alias[tid]
        self.track_to_alias[track_id] = alias

    def remove_track(self, track_id: int):
        if track_id in self.track_to_alias:
            del self.track_to_alias[track_id]


# ===================== Kalman smoother =====================

class OffsetKalman:
    """
    2D constant-velocity Kalman on state [dx, dy, vx, vy]
    OpenCV5-safe implementation using NumPy arrays (no UMat constructors).
    """
    def __init__(self, q=1e-2, r=5e-1):
        self.kf = cv2.KalmanFilter(4, 2)

        self.kf.transitionMatrix = np.array([
            [1, 0, 1, 0],
            [0, 1, 0, 1],
            [0, 0, 1, 0],
            [0, 0, 0, 1]
        ], dtype=np.float32)

        self.kf.measurementMatrix = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0]
        ], dtype=np.float32)

        self.kf.processNoiseCov = np.eye(4, dtype=np.float32) * float(q)
        self.kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * float(r)
        self.kf.errorCovPost = np.eye(4, dtype=np.float32)
        self.kf.statePost = np.zeros((4, 1), dtype=np.float32)

        self.initialized = False

    def reset(self, dx: float, dy: float, vx: float = 0.0, vy: float = 0.0):
        self.kf.statePost = np.array([[dx], [dy], [vx], [vy]], dtype=np.float32)
        self.initialized = True

    def update(self, dx: float, dy: float) -> Tuple[float, float]:
        if not self.initialized:
            self.reset(dx, dy)

        self.kf.predict()
        meas = np.array([[dx], [dy]], dtype=np.float32)
        est = self.kf.correct(meas)
        return float(est[0, 0]), float(est[1, 0])


# ===================== Dynamic recovery =====================

def tolerance_from_missing(missing_frames: int, args) -> float:
    # piecewise linear + growth
    if missing_frames <= 1:
        tol = args.recover_shift_at_1
    elif missing_frames <= args.recover_ref_frames:
        alpha = (missing_frames - 1) / max(1.0, (args.recover_ref_frames - 1))
        tol = args.recover_shift_at_1 + alpha * (args.recover_shift_at_ref - args.recover_shift_at_1)
    else:
        tol = args.recover_shift_at_ref + (missing_frames - args.recover_ref_frames) * args.recover_shift_growth_after_ref

    return min(args.recover_max_shift_px, tol)


def recover_track_candidate_dynamic(
    track_infos: List[Dict],
    last_bbox: Tuple[int, int, int, int],
    pred_center: Tuple[float, float],
    last_class: Optional[str],
    missing_frames: int,
    args
) -> Tuple[Optional[Dict], float, float]:
    """
    Returns (candidate_track, best_score, used_tolerance_px)
    """
    if not track_infos or last_bbox is None or pred_center is None:
        return None, -1e9, 0.0

    tol = tolerance_from_missing(missing_frames, args)
    px, py = pred_center
    scored = []

    for t in track_infos:
        if args.recover_same_class and last_class is not None and t["cls_name"] != last_class:
            continue

        cur_bbox = (t["x1"], t["y1"], t["x2"], t["y2"])
        iou = bbox_iou(last_bbox, cur_bbox)
        ar = area_ratio(last_bbox, cur_bbox)
        dist = ((t["cx"] - px) ** 2 + (t["cy"] - py) ** 2) ** 0.5

        # hard gates
        if dist > tol:
            continue
        if ar < args.recover_min_area_ratio:
            continue
        # tight IoU requirement only for very short loss
        if missing_frames <= 3 and iou < args.recover_min_iou:
            continue

        dist_score = max(0.0, 1.0 - dist / max(1e-6, tol))  # [0,1]
        class_score = 1.0 if (last_class is not None and t["cls_name"] == last_class) else 0.5

        # weighted score
        score = 0.50 * dist_score + 0.25 * iou + 0.20 * ar + 0.05 * class_score
        scored.append((score, t))

    if not scored:
        return None, -1e9, tol

    scored.sort(key=lambda z: z[0], reverse=True)
    best_score, best = scored[0]

    # Ambiguity rejection (prevents jump when two candidates are similar)
    if len(scored) > 1:
        second_score = scored[1][0]
        if (best_score - second_score) < args.recover_score_gap:
            return None, best_score, tol

    return best, best_score, tol


# ===================== Main =====================

def main():
    args = parse_args()

    proc_scale = float(args.proc_scale)
    if not (0.05 <= proc_scale <= 1.0):
        raise ValueError("--proc-scale must be in [0.05, 1.0]")

    allowed_classes = None
    if args.target_classes:
        allowed_classes = {c.strip().lower() for c in args.target_classes}
        print(f"[INFO] Tracking classes: {sorted(list(allowed_classes))}")
    else:
        print("[INFO] Tracking all classes")

    model = YOLO(args.model)
    class_names = model.names

    tracker = DeepSort(
        max_age=30,
        n_init=3,
        nms_max_overlap=1.0,
        embedder="mobilenet",
        half=True,
        bgr=True,
        embedder_gpu=args.embedder_gpu,
    )

    alias_mgr = AliasManager()
    kalman = OffsetKalman(args.kalman_process_noise, args.kalman_measurement_noise)

    cap = cv2.VideoCapture(args.input)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open input video: {args.input}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fx, fy = w / 2.0, h / 2.0

    proc_w = max(1, int(round(w * proc_scale)))
    proc_h = max(1, int(round(h * proc_scale)))
    inv_scale = 1.0 / proc_scale

    panel_w = max(240, int(args.panel_width))
    tile_flow = not bool(args.no_flow)
    tiled_size = (w * (2 if tile_flow else 1) + panel_w, h)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(out_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps if fps > 0 else 30.0,
        tiled_size
    )

    csv_path = Path(args.csv)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    csv_file = open(csv_path, "w", newline="")
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow([
        "frame_idx", "track_id", "alias", "class_name",
        "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2",
        "center_x", "center_y",
        "dx_raw", "dy_raw", "dx_smooth", "dy_smooth",
        "missing_frames", "recover_tol_px", "recovery_state"
    ])

    # Selection + recovery state
    selected_track_id = None
    selected_alias = None
    selected_class = None
    last_selected_bbox = None
    last_selected_center = None
    last_velocity = (0.0, 0.0)  # px/frame
    missing_count = 0
    recovery_state = "NONE"
    recover_tol_used = 0.0

    auto_center_select = False
    pending_click = None
    selection_changed = False

    # Track trajectory history
    history = defaultdict(lambda: deque(maxlen=args.tail_length))

    win = "Priority Tracker"

    def mouse_cb(event, x, y, flags, param):
        nonlocal pending_click
        if event == cv2.EVENT_LBUTTONDOWN:
            # Click selection is based on the displayed image; map back to original tracked-frame coords.
            # Tracked view is always top-left in both display layouts.
            s = mouse_cb.disp_scale
            if s <= 0:
                return
            tw = int(round(w * s))
            th = int(round(h * s))
            if 0 <= x < tw and 0 <= y < th:
                pending_click = (int(x / s), int(y / s))
    mouse_cb.disp_scale = 1.0

    if args.display:
        cv2.namedWindow(win)
        cv2.setMouseCallback(win, mouse_cb)

    frame_idx = 0
    prev_gray = None
    t_prev = time.perf_counter()
    fps_ema = None

    try:
        while True:
            t0 = time.perf_counter()
            ret, frame = cap.read()
            if not ret:
                break
            frame_idx += 1
            if args.max_frames and frame_idx > int(args.max_frames):
                break
            selection_changed = False
            recover_tol_used = 0.0

            # ---------- Optical Flow (dense) ----------
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            flow = None
            if prev_gray is not None:
                flow = cv2.calcOpticalFlowFarneback(
                    prev_gray, gray, None,
                    pyr_scale=0.5, levels=3, winsize=15,
                    iterations=3, poly_n=5, poly_sigma=1.2, flags=0
                )
            if tile_flow:
                flow_vis = np.zeros_like(frame) if flow is None else flow_to_bgr(flow)
            else:
                flow_vis = None
            prev_gray = gray

            # ---------- Processing frame (downscaled for YOLO only) ----------
            if proc_scale < 1.0:
                proc_frame = cv2.resize(frame, (proc_w, proc_h), interpolation=cv2.INTER_AREA)
            else:
                proc_frame = frame

            # ---------- YOLO ----------
            result = model(proc_frame, conf=args.conf, iou=args.iou, verbose=False)[0]
            detections = []
            if result.boxes is not None:
                for b in result.boxes:
                    x1, y1, x2, y2 = b.xyxy[0].tolist()
                    conf = float(b.conf[0].item())
                    cls_id = int(b.cls[0].item())
                    cls_name = str(class_names[cls_id])

                    if allowed_classes is not None and cls_name.lower() not in allowed_classes:
                        continue

                    # Scale detections back to full-res coordinates for tracking/overlay/output
                    if proc_scale < 1.0:
                        x1 *= inv_scale
                        y1 *= inv_scale
                        x2 *= inv_scale
                        y2 *= inv_scale

                    detections.append(([x1, y1, x2 - x1, y2 - y1], conf, cls_name))

            # ---------- DeepSORT ----------
            tracks = tracker.update_tracks(detections, frame=frame)
            track_infos = []

            for tr in tracks:
                if not tr.is_confirmed() or tr.time_since_update > 0:
                    continue

                tid = int(tr.track_id)
                x1, y1, x2, y2 = [int(v) for v in tr.to_ltrb()]
                x1 = clamp(x1, 0, w - 1)
                y1 = clamp(y1, 0, h - 1)
                x2 = clamp(x2, 0, w - 1)
                y2 = clamp(y2, 0, h - 1)

                cls_name = "unknown"
                if hasattr(tr, "get_det_class"):
                    c = tr.get_det_class()
                    if c is not None:
                        cls_name = str(c)

                alias = alias_mgr.ensure_alias(tid, cls_name)

                cx = (x1 + x2) / 2.0
                cy = (y1 + y2) / 2.0
                history[tid].append((int(cx), int(cy)))

                track_infos.append({
                    "id": tid,
                    "cls_name": cls_name,
                    "alias": alias,
                    "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                    "cx": cx, "cy": cy
                })

            # ---------- Selection (click) ----------
            if pending_click is not None:
                picked = pick_track_from_click(track_infos, pending_click, args.click_nearest_threshold)
                if picked is not None:
                    selected_track_id = picked["id"]
                    selected_alias = picked["alias"]
                    selected_class = picked["cls_name"]
                    missing_count = 0
                    recovery_state = "MANUAL_SELECT"
                    selection_changed = True
                    print(f"[SELECT] {selected_alias}")
                else:
                    print("[SELECT] Click did not match a target")
                pending_click = None

            # ---------- Auto select nearest center ----------
            if auto_center_select:
                nearest = select_nearest_to_center(track_infos, fx, fy)
                if nearest is not None:
                    if selected_track_id != nearest["id"]:
                        selection_changed = True
                    selected_track_id = nearest["id"]
                    selected_alias = nearest["alias"]
                    selected_class = nearest["cls_name"]
                    missing_count = 0
                    recovery_state = "AUTO_CENTER"

            # find selected
            selected = None
            for t in track_infos:
                if t["id"] == selected_track_id:
                    selected = t
                    break

            # ---------- Robust dynamic recovery ----------
            if selected is None and selected_track_id is not None:
                missing_count += 1

                if missing_count <= args.recover_max_missing:
                    if last_selected_center is not None:
                        vx, vy = last_velocity
                        pred_center = (
                            last_selected_center[0] + vx * missing_count,
                            last_selected_center[1] + vy * missing_count
                        )
                    else:
                        pred_center = last_selected_center

                    cand, score, recover_tol_used = recover_track_candidate_dynamic(
                        track_infos=track_infos,
                        last_bbox=last_selected_bbox,
                        pred_center=pred_center,
                        last_class=selected_class,
                        missing_frames=missing_count,
                        args=args
                    )

                    if cand is not None:
                        old_id = selected_track_id
                        new_id = cand["id"]

                        # Keep exact same alias after recovery
                        alias_mgr.force_alias(new_id, selected_alias)
                        alias_mgr.remove_track(old_id)

                        cand["alias"] = selected_alias
                        selected_track_id = new_id
                        selected_class = cand["cls_name"]
                        selected = cand
                        missing_count = 0
                        recovery_state = f"RECOVERED {old_id}->{new_id}"
                        selection_changed = True
                        print(f"[RECOVERY] {recovery_state} | alias={selected_alias} | score={score:.3f}")
                    else:
                        recovery_state = f"MISSING ({missing_count}/{args.recover_max_missing})"
                else:
                    selected_track_id = None
                    selected_alias = None
                    selected_class = None
                    last_selected_bbox = None
                    last_selected_center = None
                    last_velocity = (0.0, 0.0)
                    missing_count = 0
                    recovery_state = "LOST_CLEARED"

            # ---------- Draw on tracked + flow frames (no offset overlay here) ----------
            tracked = frame.copy()
            cv2.circle(tracked, (int(fx), int(fy)), 4, (255, 255, 0), -1)
            if tile_flow and flow_vis is not None:
                cv2.circle(flow_vis, (int(fx), int(fy)), 4, (255, 255, 0), -1)

            # Draw optical-flow arrows ONLY on the tracked view
            if not bool(args.no_flow_arrows) and flow is not None:
                draw_flow_arrows(
                    tracked,
                    flow,
                    step=args.flow_arrow_step,
                    scale=args.flow_arrow_scale,
                    min_mag=args.flow_arrow_min_mag,
                    color=(255, 255, 0),
                )

            for t in track_infos:
                is_sel = (selected is not None and t["id"] == selected["id"])
                color = (0, 255, 0) if is_sel else (0, 0, 255)

                # trajectory tail
                pts = history[t["id"]]
                if len(pts) >= 2:
                    for i in range(1, len(pts)):
                        cv2.line(tracked, pts[i - 1], pts[i], color, 2)
                        if tile_flow and flow_vis is not None:
                            cv2.line(flow_vis, pts[i - 1], pts[i], color, 2)

                cv2.rectangle(tracked, (t["x1"], t["y1"]), (t["x2"], t["y2"]), color, 2)
                cv2.putText(tracked, t["alias"], (t["x1"], max(20, t["y1"] - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)
                if tile_flow and flow_vis is not None:
                    cv2.rectangle(flow_vis, (t["x1"], t["y1"]), (t["x2"], t["y2"]), color, 2)
                    cv2.putText(flow_vis, t["alias"], (t["x1"], max(20, t["y1"] - 10)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)

            # ---------- Compute offsets + CSV + info panel ----------
            info_panel = np.zeros((h, panel_w, 3), dtype=np.uint8)
            # processing FPS (EMA for stability)
            t1 = time.perf_counter()
            dt = max(1e-6, t1 - t_prev)
            inst_fps = 1.0 / dt
            fps_ema = inst_fps if fps_ema is None else (0.90 * fps_ema + 0.10 * inst_fps)
            t_prev = t1

            if selected is not None:
                dx_raw = selected["cx"] - fx
                dy_raw = selected["cy"] - fy

                if selection_changed:
                    kalman.reset(dx_raw, dy_raw, 0.0, 0.0)

                dx_s, dy_s = kalman.update(dx_raw, dy_raw)

                cv2.line(tracked, (int(fx), int(fy)), (int(selected["cx"]), int(selected["cy"])), (0, 165, 255), 2)
                cv2.circle(tracked, (int(selected["cx"]), int(selected["cy"])), 5, (0, 165, 255), -1)
                if tile_flow and flow_vis is not None:
                    cv2.line(flow_vis, (int(fx), int(fy)), (int(selected["cx"]), int(selected["cy"])), (0, 165, 255), 2)
                    cv2.circle(flow_vis, (int(selected["cx"]), int(selected["cy"])), 5, (0, 165, 255), -1)

                # Update velocity model for recovery
                current_center = (selected["cx"], selected["cy"])
                if last_selected_center is not None:
                    last_velocity = (
                        current_center[0] - last_selected_center[0],
                        current_center[1] - last_selected_center[1]
                    )

                last_selected_center = current_center
                last_selected_bbox = (selected["x1"], selected["y1"], selected["x2"], selected["y2"])
                selected_class = selected["cls_name"]
                selected_alias = selected["alias"]
                missing_count = 0

                if "RECOVERED" not in recovery_state and recovery_state not in ("MANUAL_SELECT", "AUTO_CENTER"):
                    recovery_state = "LOCKED"

                print(
                    f"Frame {frame_idx:05d} | {selected_alias} | "
                    f"raw=({dx_raw:+.1f},{dy_raw:+.1f}) px | "
                    f"smooth=({dx_s:+.1f},{dy_s:+.1f}) px"
                )

                csv_writer.writerow([
                    frame_idx, selected["id"], selected_alias, selected["cls_name"],
                    selected["x1"], selected["y1"], selected["x2"], selected["y2"],
                    f"{selected['cx']:.2f}", f"{selected['cy']:.2f}",
                    f"{dx_raw:.2f}", f"{dy_raw:.2f}",
                    f"{dx_s:.2f}", f"{dy_s:.2f}",
                    missing_count, f"{recover_tol_used:.2f}", recovery_state
                ])

                draw_info_panel(
                    info_panel,
                    title="Tracking",
                    lines=[
                        f"Frame: {frame_idx}",
                        f"Proc FPS: {fps_ema:.1f}",
                        f"Image: {w}x{h}",
                        f"YOLO: {proc_w}x{proc_h} ({proc_scale:.2f}x)",
                        f"Output: {tiled_size[0]}x{tiled_size[1]}",
                        f"Selected: {selected_alias}",
                        f"dx raw : {dx_raw:+.1f} px",
                        f"dy raw : {dy_raw:+.1f} px",
                        f"dx sm  : {dx_s:+.1f} px",
                        f"dy sm  : {dy_s:+.1f} px",
                        f"State  : {recovery_state}",
                        f"Tol    : {recover_tol_used:.1f}px",
                        "L-click | C clear | N/P cycle | A auto",
                    ],
                    dx=dx_s,
                    dy=dy_s,
                )
            else:
                draw_info_panel(
                    info_panel,
                    title="Tracking",
                    lines=[
                        f"Frame: {frame_idx}",
                        f"Proc FPS: {fps_ema:.1f}",
                        f"Image: {w}x{h}",
                        f"YOLO: {proc_w}x{proc_h} ({proc_scale:.2f}x)",
                        f"Output: {tiled_size[0]}x{tiled_size[1]}",
                        "Selected: none",
                        "dx raw : N/A",
                        "dy raw : N/A",
                        "dx sm  : N/A",
                        "dy sm  : N/A",
                        f"State  : {recovery_state}",
                        f"Tol    : {recover_tol_used:.1f}px",
                        "L-click | C clear | N/P cycle | A auto",
                    ],
                    dx=None,
                    dy=None,
                )

            if tile_flow and flow_vis is not None:
                tiled = np.hstack([tracked, flow_vis, info_panel])
            else:
                tiled = np.hstack([tracked, info_panel])
            writer.write(tiled)

            # ---------- Controls ----------
            if args.display:
                # Display-only layout and scaling to fit screen
                if args.display_layout == "grid":
                    if tile_flow and flow_vis is not None:
                        top = np.hstack([tracked, flow_vis])
                        bottom = cv2.resize(info_panel, (top.shape[1], h), interpolation=cv2.INTER_AREA)
                        disp = np.vstack([top, bottom])
                    else:
                        top = np.hstack([tracked, info_panel])
                        bottom = np.zeros_like(top)
                        disp = np.vstack([top, bottom])
                else:
                    disp = tiled

                max_w = max(320, int(args.display_max_width))
                max_h = max(240, int(args.display_max_height))
                scale = min(max_w / disp.shape[1], max_h / disp.shape[0], 1.0)
                mouse_cb.disp_scale = scale
                if scale < 1.0:
                    disp_show = cv2.resize(disp, (int(disp.shape[1] * scale), int(disp.shape[0] * scale)),
                                           interpolation=cv2.INTER_AREA)
                else:
                    disp_show = disp

                cv2.imshow(win, disp_show)
                key = cv2.waitKey(1) & 0xFF

                if key == 27:  # ESC
                    break
                elif key in (ord('c'), ord('C')):
                    selected_track_id = None
                    selected_alias = None
                    selected_class = None
                    last_selected_bbox = None
                    last_selected_center = None
                    last_velocity = (0.0, 0.0)
                    missing_count = 0
                    recovery_state = "CLEARED"
                elif key in (ord('a'), ord('A')):
                    auto_center_select = not auto_center_select
                elif key in (ord('n'), ord('N')):
                    ids = sorted([t["id"] for t in track_infos])
                    if ids:
                        if selected_track_id not in ids:
                            selected_track_id = ids[0]
                        else:
                            i = ids.index(selected_track_id)
                            selected_track_id = ids[(i + 1) % len(ids)]
                        for t in track_infos:
                            if t["id"] == selected_track_id:
                                selected_alias = t["alias"]
                                selected_class = t["cls_name"]
                                break
                        missing_count = 0
                        recovery_state = "MANUAL_NEXT"
                        selection_changed = True
                elif key in (ord('p'), ord('P')):
                    ids = sorted([t["id"] for t in track_infos])
                    if ids:
                        if selected_track_id not in ids:
                            selected_track_id = ids[-1]
                        else:
                            i = ids.index(selected_track_id)
                            selected_track_id = ids[(i - 1) % len(ids)]
                        for t in track_infos:
                            if t["id"] == selected_track_id:
                                selected_alias = t["alias"]
                                selected_class = t["cls_name"]
                                break
                        missing_count = 0
                        recovery_state = "MANUAL_PREV"
                        selection_changed = True

    finally:
        cap.release()
        writer.release()
        csv_file.close()
        cv2.destroyAllWindows()

    print(f"\nSaved video: {out_path}")
    print(f"Saved CSV:   {csv_path}")


if __name__ == "__main__":
    main()

# python dtf_v2.py \
#   --input actions1.mpg \
#   --output output_tracked1.mp4 \
#   --csv selected_offsets.csv \
#   --model yolov8n.pt \
#   --target-classes person car \
#   --display \
#   --recover-same-class \
#   --recover-max-missing 30 \
#   --recover-shift-at-1 50 \
#   --recover-shift-at-ref 50 \
#   --recover-ref-frames 30 \
#   --recover-score-gap 0.10
