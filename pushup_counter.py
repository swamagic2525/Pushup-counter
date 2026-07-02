"""
Push-up Counter & Form Checker
================================
Uses MediaPipe Pose to detect push-up reps and flag form issues in real time.

Input sources (choose one via --source flag):
  webcam        : default laptop/USB webcam
  ip <url>      : phone IP camera stream (DroidCam / EpocCam)
  video <path>  : pre-recorded video file

Usage:
  python pushup_counter.py --source webcam
  python pushup_counter.py --source ip http://192.168.1.x:4747/video
  python pushup_counter.py --source video /path/to/video.mp4 --output ~/Desktop/out.mp4

Controls:
  r  - reset rep counter
  q  - quit
"""

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
import numpy as np
import argparse
import sys
import os
import time
import urllib.request
import ssl
import subprocess
from datetime import datetime

# ── Model setup ───────────────────────────────────────────────────────────────
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pose_landmarker_full.task")
MODEL_URL  = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task"

if not os.path.exists(MODEL_PATH):
    print(f"Downloading pose model to {MODEL_PATH} ...")
    # download to a temp file first — an interrupted download must not leave a
    # half-written model that passes the exists() check on the next run
    tmp_path = MODEL_PATH + ".download"
    try:
        ctx = ssl.create_default_context()
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
        with urllib.request.urlopen(MODEL_URL, context=ctx) as r, open(tmp_path, "wb") as f:
            f.write(r.read())
    except Exception:
        subprocess.run(["curl", "-L", "-o", tmp_path, MODEL_URL], check=True)
    os.replace(tmp_path, MODEL_PATH)
    print("Download complete.")

# ── MediaPipe landmark indices ────────────────────────────────────────────────
LM             = vision.PoseLandmark
LEFT_SHOULDER  = int(LM.LEFT_SHOULDER)
LEFT_ELBOW     = int(LM.LEFT_ELBOW)
LEFT_WRIST     = int(LM.LEFT_WRIST)
RIGHT_SHOULDER = int(LM.RIGHT_SHOULDER)
RIGHT_ELBOW    = int(LM.RIGHT_ELBOW)
RIGHT_WRIST    = int(LM.RIGHT_WRIST)
LEFT_HIP       = int(LM.LEFT_HIP)
RIGHT_HIP      = int(LM.RIGHT_HIP)
LEFT_ANKLE     = int(LM.LEFT_ANKLE)
RIGHT_ANKLE    = int(LM.RIGHT_ANKLE)

POSE_CONNECTIONS = vision.PoseLandmarksConnections.POSE_LANDMARKS

# ── Thresholds ────────────────────────────────────────────────────────────────
ELBOW_DOWN_THRESHOLD  = 110   # degrees – triggers "down" state
ELBOW_UP_THRESHOLD    = 140   # degrees – triggers rep completion (forgiving for tracking warmup)
ELBOW_DEEP_THRESHOLD  = 90    # must reach this to count as "full depth"
HIP_SAG_THRESHOLD     = 0.05  # normalised deviation downward  → sagging
HIP_PIKE_THRESHOLD    = 0.05  # normalised deviation upward    → piking
ELBOW_FLARE_THRESHOLD = 70    # shoulder→hip→elbow angle; above this = flaring
MIN_VISIBILITY        = 0.5


# ── Geometry helpers ──────────────────────────────────────────────────────────

def get_landmark(landmarks, idx):
    lm = landmarks[idx]
    vis = lm.visibility
    if vis is None or vis < MIN_VISIBILITY:
        return None
    return (lm.x, lm.y)


def angle_between(a, b, c):
    """Angle at point B formed by A-B-C. Returns degrees [0, 180]."""
    a, b, c = np.array(a), np.array(b), np.array(c)
    ba = a - b
    bc = c - b
    cosine = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
    return float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))


def _best_angle(landmarks, triples):
    """Return angle from the most-visible triple of (A, B, C) landmark indices."""
    best_angle = None
    best_vis   = -1
    for a, b, c in triples:
        pa = get_landmark(landmarks, a)
        pb = get_landmark(landmarks, b)
        pc = get_landmark(landmarks, c)
        if pa and pb and pc:
            vis = ((landmarks[a].visibility or 0) +
                   (landmarks[b].visibility or 0) +
                   (landmarks[c].visibility or 0)) / 3
            if vis > best_vis:
                best_vis   = vis
                best_angle = angle_between(pa, pb, pc)
    return best_angle


def best_elbow_angle(landmarks):
    return _best_angle(landmarks, [
        (LEFT_SHOULDER,  LEFT_ELBOW,  LEFT_WRIST),
        (RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST),
    ])


def hip_deviation(landmarks):
    """
    Signed perpendicular displacement of the hip from the shoulder-ankle line,
    normalised by the shoulder-ankle distance.
      positive → hip is BELOW the line (sagging)
      negative → hip is ABOVE the line (piking)
      ~0       → straight plank
    Using image coords where y increases downward.
    """
    pairs = [
        (LEFT_SHOULDER,  LEFT_HIP, LEFT_ANKLE),
        (RIGHT_SHOULDER, RIGHT_HIP, RIGHT_ANKLE),
    ]
    best_dev = None
    best_vis = -1
    for sh, hp, an in pairs:
        p_sh = get_landmark(landmarks, sh)
        p_hp = get_landmark(landmarks, hp)
        p_an = get_landmark(landmarks, an)
        if p_sh and p_hp and p_an:
            vis = ((landmarks[sh].visibility or 0) +
                   (landmarks[hp].visibility or 0) +
                   (landmarks[an].visibility or 0)) / 3
            if vis > best_vis:
                best_vis = vis
                sx, sy = p_sh
                hx, hy = p_hp
                ax, ay = p_an
                # 2-D cross product: (ankle-shoulder) × (hip-shoulder)
                cross = (ax - sx) * (hy - sy) - (ay - sy) * (hx - sx)
                dist  = ((ax - sx) ** 2 + (ay - sy) ** 2) ** 0.5
                best_dev = cross / dist if dist > 1e-6 else 0.0
    return best_dev


def elbow_flare_angle(landmarks):
    """Angle at shoulder between hip-shoulder-elbow (high = arms flaring out)."""
    return _best_angle(landmarks, [
        (LEFT_HIP,  LEFT_SHOULDER,  LEFT_ELBOW),
        (RIGHT_HIP, RIGHT_SHOULDER, RIGHT_ELBOW),
    ])


# ── Rep state machine with mistake tracking ───────────────────────────────────

class RepCounter:
    def __init__(self):
        self.count        = 0
        self.stage        = "up"
        # session totals
        self.sagging_hips = 0
        self.elbow_flare  = 0
        self.no_depth     = 0
        # per-rep flags (reset each rep)
        self._sagging_this_rep   = False
        self._flare_this_rep     = False
        self._min_elbow_this_rep = 999.0

    def update(self, elbow_deg, sagging: bool, flare: bool):
        if elbow_deg is None:
            return

        if self.stage == "down":
            self._min_elbow_this_rep = min(self._min_elbow_this_rep, elbow_deg)
            if sagging:
                self._sagging_this_rep = True
            if flare:
                self._flare_this_rep = True

        if self.stage == "up" and elbow_deg < ELBOW_DOWN_THRESHOLD:
            self.stage = "down"
            self._min_elbow_this_rep = elbow_deg

        elif self.stage == "down" and elbow_deg > ELBOW_UP_THRESHOLD:
            self.stage = "up"
            self.count += 1
            if self._sagging_this_rep:
                self.sagging_hips += 1
            if self._flare_this_rep:
                self.elbow_flare += 1
            if self._min_elbow_this_rep > ELBOW_DEEP_THRESHOLD:
                self.no_depth += 1
            # reset per-rep state
            self._sagging_this_rep   = False
            self._flare_this_rep     = False
            self._min_elbow_this_rep = 999.0

    def reset(self):
        self.__init__()


# ── Design tokens ────────────────────────────────────────────────────────────

FONT        = cv2.FONT_HERSHEY_SIMPLEX
COLOR_GOOD  = (80,  210,  60)    # green
COLOR_WARN  = (0,   150, 255)    # amber
COLOR_BAD   = (50,   50, 230)    # red
COLOR_WHITE = (255, 255, 255)
COLOR_GRAY  = (160, 160, 160)
COLOR_PANEL = (18,   18,  18)    # near-black panel fill
COLOR_REP   = (230, 210,  20)    # electric cyan — the signature accent
PANEL_ALPHA = 0.82               # panel translucency


# ── Drawing primitives ────────────────────────────────────────────────────────

def filled_rect(frame, pt1, pt2, color, alpha: float):
    """Semi-transparent filled rectangle."""
    x1, y1 = max(0, pt1[0]), max(0, pt1[1])
    x2, y2 = min(frame.shape[1], pt2[0]), min(frame.shape[0], pt2[1])
    if x2 <= x1 or y2 <= y1:
        return
    roi = frame[y1:y2, x1:x2]
    overlay = roi.copy()
    overlay[:] = color
    cv2.addWeighted(overlay, alpha, roi, 1.0 - alpha, 0, roi)
    frame[y1:y2, x1:x2] = roi


def text(frame, s: str, pos, scale: float, color, thickness: int = 1):
    """Text with a dark stroke pass for readability on any background."""
    stroke = max(thickness + 2, 3)
    cv2.putText(frame, s, pos, FONT, scale, (0, 0, 0), stroke, cv2.LINE_AA)
    cv2.putText(frame, s, pos, FONT, scale, color, thickness, cv2.LINE_AA)


def text_autofit(frame, s: str, x: int, y: int, max_w: int, ideal_scale: float, color, thickness: int):
    """Reduce font scale until text fits within max_w pixels."""
    scale = ideal_scale
    while scale > 0.22:
        (tw, _), _ = cv2.getTextSize(s, FONT, scale, thickness)
        if tw <= max_w:
            break
        scale -= 0.04
    text(frame, s, (x, y), scale, color, thickness)


def badge(frame, cx: int, cy: int, radius: int, fill, label: str):
    """Filled circle badge with a centered number label."""
    cv2.circle(frame, (cx, cy), radius, (0, 0, 0), -1)
    cv2.circle(frame, (cx, cy), radius, fill, -1)
    (tw, th), _ = cv2.getTextSize(label, FONT, 0.55, 2)
    cv2.putText(frame, label, (cx - tw // 2, cy + th // 2), FONT, 0.55,
                COLOR_WHITE, 2, cv2.LINE_AA)


# ── Skeleton ──────────────────────────────────────────────────────────────────

def draw_skeleton(frame, landmarks):
    h, w = frame.shape[:2]
    for conn in POSE_CONNECTIONS:
        s = landmarks[conn.start]
        e = landmarks[conn.end]
        if (s.visibility or 0) < MIN_VISIBILITY or (e.visibility or 0) < MIN_VISIBILITY:
            continue
        cv2.line(frame,
                 (int(s.x * w), int(s.y * h)),
                 (int(e.x * w), int(e.y * h)),
                 (200, 200, 200), 2, cv2.LINE_AA)
    for lm in landmarks:
        if (lm.visibility or 0) < MIN_VISIBILITY:
            continue
        cv2.circle(frame, (int(lm.x * w), int(lm.y * h)), 5, COLOR_REP, -1, cv2.LINE_AA)


# ── Portrait canvas for Reels/Shorts ─────────────────────────────────────────

IG_W, IG_H       = 1080, 1920
IG_TOP_MARGIN    = 220   # keeps the video below Instagram's top UI
IG_BOTTOM_MARGIN = 320   # Reels caption/actions cover roughly this much
# panel height as drawn by draw_overlay at this canvas size (cue strip + stats)
_SF_IG  = min(IG_W / 1280.0, IG_H / 720.0)
PANEL_H = int(52 * _SF_IG) + int(190 * _SF_IG)

def compose_portrait(frame):
    """Fit the frame (landscape OR portrait) onto a 9:16 canvas, always
    reserving room below it for the HUD panel inside the Reels safe zone.
    Returns (canvas, y where the video ends)."""
    fh, fw  = frame.shape[:2]
    max_vh  = IG_H - IG_TOP_MARGIN - PANEL_H - IG_BOTTOM_MARGIN
    scale   = min(IG_W / fw, max_vh / fh)
    vw, vh  = int(fw * scale), int(fh * scale)
    resized = cv2.resize(frame, (vw, vh))
    canvas  = np.zeros((IG_H, IG_W, 3), dtype=np.uint8)
    x = (IG_W - vw) // 2
    canvas[IG_TOP_MARGIN:IG_TOP_MARGIN + vh, x:x + vw] = resized
    return canvas, IG_TOP_MARGIN + vh


# ── HUD ───────────────────────────────────────────────────────────────────────

def draw_overlay(frame, counter: RepCounter, form_issues, recording: bool, panel_top=None):
    """panel_top anchors the HUD at a given y instead of the frame bottom
    (used by portrait mode to keep it out of Instagram's UI zone)."""
    h, w = frame.shape[:2]
    sf = min(w / 1280.0, h / 720.0)

    STATS_H = int(190 * sf)   # bottom stats bar
    CUE_H   = int(52 * sf)    # cue strip sits above stats
    LEFT_W  = int(240 * sf)   # REPS column width

    cue_y   = panel_top if panel_top is not None else h - STATS_H - CUE_H
    stats_y = cue_y + CUE_H        # top of stats bar
    bottom  = stats_y + STATS_H    # bottom edge of the panel
    accent_y = cue_y                # cyan line at very top of cue strip

    # ── Cue strip (ABOVE stats panel) ────────────────────────────────────────
    filled_rect(frame, (0, cue_y), (w, stats_y), (12, 12, 12), 0.90)
    # Signature: thick cyan accent line separates video from overlay
    cv2.line(frame, (0, accent_y), (w, accent_y), COLOR_REP, max(3, int(4 * sf)), cv2.LINE_AA)

    if form_issues:
        msg, color = form_issues[0]
        text(frame, msg, (int(20 * sf), cue_y + int(36 * sf)), 0.85 * sf, color, max(2, int(2 * sf)))

    # ── Stats panel (bottom) ──────────────────────────────────────────────────
    filled_rect(frame, (0, stats_y), (w, bottom), COLOR_PANEL, 0.93)

    # thin separator line between cue and stats
    cv2.line(frame, (0, stats_y), (w, stats_y), (50, 50, 50), 1)

    # ── Left column: REPS ────────────────────────────────────────────────────
    stage_color = COLOR_WARN if counter.stage == "down" else COLOR_REP
    stage_label = "DOWN" if counter.stage == "down" else "UP"
    lx = int(20 * sf)

    # White label, full brightness
    text(frame, "REPS", (lx, stats_y + int(28 * sf)), 0.78 * sf, COLOR_WHITE, 2)
    text(frame, str(counter.count), (lx, stats_y + int(145 * sf)), 3.2 * sf, stage_color, max(5, int(7 * sf)))
    text(frame, stage_label, (lx, stats_y + int(178 * sf)), 0.82 * sf, stage_color, max(2, int(2 * sf)))

    # Vertical divider
    cv2.line(frame, (LEFT_W, stats_y + int(12 * sf)), (LEFT_W, bottom - int(12 * sf)), (60, 60, 60), 1)

    # ── Right: 3 mistake columns ──────────────────────────────────────────────
    col_w = (w - LEFT_W) // 3
    mistakes = [
        ("HIP ERR",  counter.sagging_hips),
        ("ELB FLARE", counter.elbow_flare),
        ("NO DEPTH",  counter.no_depth),
    ]

    for i, (label, count) in enumerate(mistakes):
        col_x = LEFT_W + i * col_w
        cx    = col_x + int(14 * sf)
        pad_x = int(10 * sf)  # inner padding keeps text away from dividers

        if i > 0:
            cv2.line(frame,
                     (col_x, stats_y + int(12 * sf)),
                     (col_x, bottom - int(12 * sf)),
                     (60, 60, 60), 1)

        count_color = COLOR_BAD if count > 0 else COLOR_GOOD
        # auto-fit label to column — never overflows
        text_autofit(frame, label, cx, stats_y + int(28 * sf),
                     col_w - pad_x * 2, 0.72 * sf, COLOR_WHITE, 2)
        text(frame, str(count), (cx, stats_y + int(155 * sf)), 2.8 * sf,
             count_color, max(4, int(6 * sf)))

    # controls hint — bottom-right of stats panel
    hint = "r=reset  q=quit"
    (hw, _), _ = cv2.getTextSize(hint, FONT, 0.40 * sf, 1)
    text(frame, hint, (w - hw - int(14 * sf), bottom - int(8 * sf)), 0.40 * sf, (60, 60, 60), 1)

    # ── REC indicator (top-right, above cue strip) ────────────────────────────
    if recording:
        ry = int(16 * sf)
        rx = w - int(72 * sf)
        cv2.circle(frame, (rx, ry), int(9 * sf), (40, 40, 210), -1, cv2.LINE_AA)
        text(frame, "REC", (rx + int(14 * sf), ry + int(7 * sf)), 0.56 * sf, (40, 40, 210), 1)


# ── Form analysis ─────────────────────────────────────────────────────────────

def analyse_form(elbow_deg, hip_dev, flare_deg):
    """Returns (issues_list, hip_error: bool, flare: bool)."""
    hip_error = False
    flare     = False
    issues    = []

    if elbow_deg is None:
        issues.append(("Can't see arms - adjust camera", COLOR_WARN))
        return issues, hip_error, flare

    if flare_deg is not None and flare_deg > ELBOW_FLARE_THRESHOLD:
        flare = True
        issues.append(("Elbows flaring - tuck them in!", COLOR_BAD))

    if hip_dev is not None:
        if hip_dev > HIP_SAG_THRESHOLD:
            hip_error = True
            issues.append(("Hips sagging - engage your core!", COLOR_BAD))
        elif hip_dev < -HIP_PIKE_THRESHOLD:
            hip_error = True
            issues.append(("Hips piking - lower them slightly", COLOR_WARN))
        else:
            issues.append(("Body alignment looks good", COLOR_GOOD))

    return issues, hip_error, flare


# ── Video source factory ──────────────────────────────────────────────────────

def open_source(args) -> cv2.VideoCapture:
    if args.source == "webcam":
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            sys.exit("ERROR: Could not open webcam (index 0).")
        return cap

    if args.source == "ip":
        if not args.url:
            sys.exit("ERROR: --source ip requires --url <stream_url>")
        cap = cv2.VideoCapture(args.url)
        if not cap.isOpened():
            sys.exit(f"ERROR: Could not open IP stream at {args.url}")
        print(f"Connected to IP camera: {args.url}")
        return cap

    if args.source == "video":
        if not args.file:
            sys.exit("ERROR: --source video requires --file <path>")
        cap = cv2.VideoCapture(args.file)
        if not cap.isOpened():
            sys.exit(f"ERROR: Could not open video file: {args.file}")
        print(f"Opened video file: {args.file}")
        return cap

    sys.exit(f"Unknown source: {args.source}")


def make_writer(frame, fps: float, out_path: str) -> cv2.VideoWriter:
    """Sized from an actual frame — cameras can misreport their resolution,
    and a size mismatch makes OpenCV silently write a broken file."""
    h, w = frame.shape[:2]
    return cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))


# ── Main loop ─────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Push-up counter & form checker")
    parser.add_argument("--source", choices=["webcam", "ip", "video"], default="webcam")
    parser.add_argument("--url",    type=str, default=None, help="IP camera stream URL")
    parser.add_argument("--file",   type=str, default=None, help="Path to input video file")
    parser.add_argument("--output", type=str, default=None,
                        help="Output .mp4 path (default: pushup_TIMESTAMP.mp4 in current dir)")
    parser.add_argument("--portrait", action="store_true",
                        help="1080x1920 output for Reels/Shorts - keeps metrics in the safe zone")
    args = parser.parse_args()

    cap     = open_source(args)
    counter = RepCounter()
    fps_cap = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if not 0 < fps_cap <= 120:   # webcams/IP cams sometimes report 0 or garbage
        fps_cap = 30.0
    frame_idx = 0

    out_path = args.output or f"pushup_{datetime.now().strftime('%Y%m%d_%H%M%S')}.mp4"
    out_path = os.path.expanduser(out_path)
    writer   = None   # created from the first frame's real dimensions
    print(f"Recording to: {out_path}")

    options = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.6,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
        output_segmentation_masks=False,
    )

    with vision.PoseLandmarker.create_from_options(options) as landmarker:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Stream ended or frame not available.")
                break

            if args.source == "video":
                timestamp_ms = int(frame_idx / fps_cap * 1000)
            else:
                timestamp_ms = int(time.time() * 1000)
            frame_idx += 1

            rgb      = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result   = landmarker.detect_for_video(mp_image, timestamp_ms)

            elbow_deg   = None
            hip_dev     = None
            flare_deg   = None
            form_issues = []

            if result.pose_landmarks:
                landmarks = result.pose_landmarks[0]
                draw_skeleton(frame, landmarks)

                elbow_deg = best_elbow_angle(landmarks)
                hip_dev   = hip_deviation(landmarks)
                flare_deg = elbow_flare_angle(landmarks)

                form_issues, hip_error, flare = analyse_form(elbow_deg, hip_dev, flare_deg)
                counter.update(elbow_deg, hip_error, flare)
            else:
                form_issues = [("No pose detected - check framing", COLOR_WARN)]

            if args.portrait:
                out_frame, video_bottom = compose_portrait(frame)
                draw_overlay(out_frame, counter, form_issues, recording=True,
                             panel_top=video_bottom)
            else:
                out_frame = frame
                draw_overlay(out_frame, counter, form_issues, recording=True)

            if writer is None:
                writer = make_writer(out_frame, fps_cap, out_path)
                if not writer.isOpened():
                    sys.exit(f"ERROR: Could not open video writer for {out_path}")
            writer.write(out_frame)

            # portrait canvas is taller than most screens - preview at half size
            disp = cv2.resize(out_frame, (IG_W // 2, IG_H // 2)) if args.portrait else out_frame
            cv2.imshow("Push-up Counter", disp)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("r"):
                counter.reset()
                print("Counter reset.")

    cap.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()

    print(f"\nSession ended.")
    print(f"  Reps:         {counter.count}")
    print(f"  Hip errors (sag/pike): {counter.sagging_hips}")
    print(f"  Elbow flare:  {counter.elbow_flare}")
    print(f"  No depth:     {counter.no_depth}")
    print(f"  Saved to:     {out_path}")


if __name__ == "__main__":
    main()
