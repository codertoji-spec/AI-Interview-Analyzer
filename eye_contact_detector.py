"""
eye_contact_detector.py
───────────────────────
Eye contact detection for interview video analysis using
MediaPipe FaceMesh (468 facial landmarks) + OpenCV.

Detects:
  - Gaze direction (Looking at Camera / Left / Right / Down / Up)
  - Eye contact percentage over entire video
  - Blink detection and blink rate
  - Head pose estimation (pitch, yaw, roll)
  - Per-second attention timeline
  - Engagement score (0–10)
"""

import os
import cv2
import time
import warnings
import numpy as np
from typing import Dict, List, Optional, Tuple

warnings.filterwarnings("ignore")

# ── MediaPipe landmark indices ─────────────────────────────────────────────────
# Left eye contour
LEFT_EYE  = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
# Right eye contour
RIGHT_EYE = [33,  7,   163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
# Iris landmarks (MediaPipe adds 5 iris points per eye — indices 468–477)
LEFT_IRIS  = [474, 475, 476, 477]
RIGHT_IRIS = [469, 470, 471, 472]
# Key face points for head pose
NOSE_TIP       = 1
CHIN           = 152
LEFT_EYE_LEFT  = 263
RIGHT_EYE_RIGHT= 33
LEFT_MOUTH     = 287
RIGHT_MOUTH    = 57
# Upper/lower lid centres
LEFT_EYE_TOP    = 386
LEFT_EYE_BOTTOM = 374
RIGHT_EYE_TOP   = 159
RIGHT_EYE_BOTTOM= 145


def _eye_aspect_ratio(landmarks, eye_indices: List[int], img_w: int, img_h: int) -> float:
    """
    Compute Eye Aspect Ratio (EAR) — used for blink detection.
    EAR < 0.20 → eye is closed / blinking.
    """
    pts = [(int(landmarks[i].x * img_w), int(landmarks[i].y * img_h)) for i in eye_indices]
    # Vertical distances
    v1 = np.linalg.norm(np.array(pts[1]) - np.array(pts[5]))
    v2 = np.linalg.norm(np.array(pts[2]) - np.array(pts[4]))
    # Horizontal distance
    h  = np.linalg.norm(np.array(pts[0]) - np.array(pts[3]))
    return (v1 + v2) / (2.0 * h + 1e-6)


def _iris_gaze(landmarks, eye_indices: List[int], iris_indices: List[int],
               img_w: int, img_h: int) -> Tuple[float, float]:
    """
    Compute normalised iris position within the eye bounding box.
    Returns (x_ratio, y_ratio) where 0.5,0.5 = centred = looking at camera.
    """
    eye_pts = np.array(
        [(landmarks[i].x * img_w, landmarks[i].y * img_h) for i in eye_indices]
    )
    iris_pts = np.array(
        [(landmarks[i].x * img_w, landmarks[i].y * img_h) for i in iris_indices]
    )
    iris_center = iris_pts.mean(axis=0)

    x_min, y_min = eye_pts.min(axis=0)
    x_max, y_max = eye_pts.max(axis=0)
    w = x_max - x_min + 1e-6
    h = y_max - y_min + 1e-6

    x_ratio = (iris_center[0] - x_min) / w
    y_ratio = (iris_center[1] - y_min) / h
    return float(x_ratio), float(y_ratio)


def _head_pose(landmarks, img_w: int, img_h: int) -> Tuple[float, float, float]:
    """
    Estimate head yaw (left-right), pitch (up-down), roll (tilt) in degrees.
    Uses solvePnP with 6 canonical 3-D face model points.
    Returns (yaw, pitch, roll).
    """
    # 3-D model points in mm (generic face model)
    model_3d = np.array([
        [0.0,    0.0,    0.0  ],   # Nose tip
        [0.0,   -330.0, -65.0],   # Chin
        [-225.0, 170.0, -135.0],  # Left eye left corner
        [225.0,  170.0, -135.0],  # Right eye right corner
        [-150.0,-150.0, -125.0],  # Left mouth corner
        [150.0, -150.0, -125.0],  # Right mouth corner
    ], dtype=np.float64)

    key_pts = [NOSE_TIP, CHIN, LEFT_EYE_LEFT, RIGHT_EYE_RIGHT, LEFT_MOUTH, RIGHT_MOUTH]
    image_2d = np.array(
        [(landmarks[i].x * img_w, landmarks[i].y * img_h) for i in key_pts],
        dtype=np.float64
    )

    focal = img_w
    cam_matrix = np.array([
        [focal, 0,     img_w / 2],
        [0,     focal, img_h / 2],
        [0,     0,     1        ]
    ], dtype=np.float64)

    dist_coeffs = np.zeros((4, 1))
    success, rot_vec, _ = cv2.solvePnP(
        model_3d, image_2d, cam_matrix, dist_coeffs,
        flags=cv2.SOLVEPNP_SQPNP
    )

    if not success:
        return 0.0, 0.0, 0.0

    rot_mat, _ = cv2.Rodrigues(rot_vec)
    # Decompose rotation matrix
    sy = np.sqrt(rot_mat[0, 0] ** 2 + rot_mat[1, 0] ** 2)
    singular = sy < 1e-6
    if not singular:
        pitch = np.degrees(np.arctan2(-rot_mat[2, 0], sy))
        yaw   = np.degrees(np.arctan2(rot_mat[2, 1], rot_mat[2, 2]))
        roll  = np.degrees(np.arctan2(rot_mat[1, 0], rot_mat[0, 0]))
    else:
        pitch = np.degrees(np.arctan2(-rot_mat[2, 0], sy))
        yaw   = 0.0
        roll  = np.degrees(np.arctan2(-rot_mat[1, 2], rot_mat[1, 1]))

    return round(yaw, 1), round(pitch, 1), round(roll, 1)


def classify_gaze(
    left_x: float, left_y: float,
    right_x: float, right_y: float,
    yaw: float, pitch: float
) -> str:
    """
    Classify gaze direction from iris ratios + head pose.

    Returns one of:
        "Camera"  → eye contact with interviewer / camera
        "Left"    → looking to the left
        "Right"   → looking to the right
        "Down"    → looking down (reading / avoiding)
        "Up"      → looking up (thinking / ceiling)
        "Away"    → face turned significantly
    """
    # Hard-cut on head pose first
    if abs(yaw) > 30:
        return "Away"
    if pitch < -20:
        return "Down"
    if pitch > 20:
        return "Up"

    avg_x = (left_x + right_x) / 2.0
    avg_y = (left_y + right_y) / 2.0

    # Iris position thresholds (calibrated for frontal-facing camera)
    if avg_x < 0.38:
        return "Left"
    elif avg_x > 0.62:
        return "Right"
    elif avg_y > 0.68:
        return "Down"
    elif avg_y < 0.30:
        return "Up"
    else:
        return "Camera"


def analyze_eye_contact(
    video_path: str,
    sample_fps: int = 4,
    progress_callback=None
) -> Dict:
    """
    Analyse eye contact throughout an interview video.

    Args:
        video_path: Path to the video file
        sample_fps: Frames to sample per second (default 4 — balance speed/accuracy)
        progress_callback: Optional callable(pct: float) for progress updates

    Returns:
        Comprehensive eye contact analysis dictionary
    """
    print("👁️  Starting eye contact analysis...")
    start_time = time.time()

    result_template = {
        "eye_contact_pct": 0.0,
        "eye_contact_score": 5,
        "eye_contact_label": "Unknown",
        "gaze_distribution": {},
        "blink_rate_per_min": 0.0,
        "attention_timeline": [],
        "total_frames_analyzed": 0,
        "video_duration": 0.0,
        "head_pose_avg": {"yaw": 0.0, "pitch": 0.0, "roll": 0.0},
        "engagement_score": 5,
        "engagement_label": "Unknown",
        "face_detected_pct": 0.0,
        "error": None
    }

    # ── Import MediaPipe ───────────────────────────────────────────────────
    try:
        import mediapipe as mp
    except ImportError:
        result_template["error"] = (
            "mediapipe not installed. Run: pip install mediapipe"
        )
        return result_template

    # ── Open video ─────────────────────────────────────────────────────────
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        result_template["error"] = f"Cannot open video: {video_path}"
        return result_template

    native_fps  = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    video_duration = total_frames / native_fps
    frame_step = max(1, int(native_fps / sample_fps))

    print(f"   Video: {video_duration:.1f}s | Native FPS: {native_fps:.0f} | Step: {frame_step}")

    # ── MediaPipe FaceMesh ─────────────────────────────────────────────────
    mp_face_mesh = mp.solutions.face_mesh
    face_mesh = mp_face_mesh.FaceMesh(
        static_image_mode=False,
        max_num_faces=1,
        refine_landmarks=True,    # Adds iris landmarks (468–477)
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )

    # ── Per-frame data ─────────────────────────────────────────────────────
    gaze_sequence: List[str]  = []
    ear_sequence: List[float] = []
    yaw_list: List[float]     = []
    pitch_list: List[float]   = []
    roll_list: List[float]    = []
    face_detected_count = 0
    frame_count = 0
    processed_count = 0
    blink_count = 0
    prev_ear = 1.0
    in_blink = False

    # Attention timeline: bucket into 5-second windows
    bucket_size = 5   # seconds
    timeline_buckets: Dict[int, List[str]] = {}

    while cap.isOpened():
        ret = cap.read()  # reads (ret, frame) but we only care about grabbing
        if not ret:
            break

        frame_count += 1

        # Skip frames we don't need to process
        if frame_count % frame_step != 0:
            cap.grab()
            continue

        ret2, frame = True, None
        # Actually retrieve frame
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_count - 1)
        ret2, frame = cap.read()
        if not ret2 or frame is None:
            continue

        processed_count += 1
        timestamp = frame_count / native_fps

        # Resize for speed
        h, w = frame.shape[:2]
        scale = min(1.0, 640 / max(w, h))
        if scale < 1.0:
            frame = cv2.resize(frame, (int(w * scale), int(h * scale)))
        img_h, img_w = frame.shape[:2]

        # Convert to RGB for MediaPipe
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb)

        current_bucket = int(timestamp // bucket_size)
        if current_bucket not in timeline_buckets:
            timeline_buckets[current_bucket] = []

        if results.multi_face_landmarks:
            face_detected_count += 1
            lm = results.multi_face_landmarks[0].landmark

            # ── EAR / Blink ────────────────────────────────────────────
            try:
                # Use 6-point subset for EAR
                l_ear = _eye_aspect_ratio(lm, [362, 385, 387, 263, 373, 380], img_w, img_h)
                r_ear = _eye_aspect_ratio(lm, [33,  160, 158, 133, 153, 144], img_w, img_h)
                avg_ear = (l_ear + r_ear) / 2.0
                ear_sequence.append(avg_ear)

                EAR_THRESH = 0.20
                if avg_ear < EAR_THRESH and not in_blink:
                    blink_count += 1
                    in_blink = True
                elif avg_ear >= EAR_THRESH:
                    in_blink = False
                prev_ear = avg_ear
            except Exception:
                pass

            # ── Iris gaze ──────────────────────────────────────────────
            try:
                lx, ly = _iris_gaze(lm, LEFT_EYE,  LEFT_IRIS,  img_w, img_h)
                rx, ry = _iris_gaze(lm, RIGHT_EYE, RIGHT_IRIS, img_w, img_h)

                # ── Head pose ──────────────────────────────────────────
                yaw, pitch, roll = _head_pose(lm, img_w, img_h)
                yaw_list.append(yaw)
                pitch_list.append(pitch)
                roll_list.append(roll)

                gaze = classify_gaze(lx, ly, rx, ry, yaw, pitch)
            except Exception:
                gaze = "Camera"  # default if landmark math fails

            gaze_sequence.append(gaze)
            timeline_buckets[current_bucket].append(gaze)
        else:
            # No face detected → "Away"
            gaze_sequence.append("Away")
            timeline_buckets[current_bucket].append("Away")

        # Progress callback
        if progress_callback and processed_count % 20 == 0:
            pct = min(0.99, frame_count / max(total_frames, 1))
            progress_callback(pct)

    cap.release()
    face_mesh.close()

    elapsed = time.time() - start_time
    print(f"   Processed {processed_count} frames in {elapsed:.1f}s")

    if not gaze_sequence:
        result_template["error"] = "No frames processed — check video file"
        return result_template

    # ── Aggregate statistics ───────────────────────────────────────────────
    from collections import Counter
    gaze_counts = Counter(gaze_sequence)
    total_gaze  = len(gaze_sequence)

    gaze_distribution = {
        gaze: round(count / total_gaze * 100, 1)
        for gaze, count in gaze_counts.most_common()
    }

    eye_contact_pct = round(gaze_distribution.get("Camera", 0.0), 1)

    # Eye contact score (0–10)
    if eye_contact_pct >= 70:
        eye_contact_score = 10
        eye_contact_label = "Excellent"
    elif eye_contact_pct >= 55:
        eye_contact_score = 8
        eye_contact_label = "Good"
    elif eye_contact_pct >= 40:
        eye_contact_score = 6
        eye_contact_label = "Average"
    elif eye_contact_pct >= 25:
        eye_contact_score = 4
        eye_contact_label = "Poor"
    else:
        eye_contact_score = 2
        eye_contact_label = "Very Poor"

    # Blink rate (normal: 15–20 blinks/min)
    blink_rate = round(blink_count / (video_duration / 60.0), 1) if video_duration > 0 else 0

    # Head pose averages
    head_pose_avg = {
        "yaw":   round(float(np.mean(yaw_list)),   1) if yaw_list   else 0.0,
        "pitch": round(float(np.mean(pitch_list)), 1) if pitch_list else 0.0,
        "roll":  round(float(np.mean(roll_list)),  1) if roll_list  else 0.0,
    }

    # Attention timeline (per 5-second bucket)
    attention_timeline = []
    for bucket_idx in sorted(timeline_buckets.keys()):
        bucket_gazes = timeline_buckets[bucket_idx]
        cam_pct = bucket_gazes.count("Camera") / max(len(bucket_gazes), 1) * 100
        attention_timeline.append({
            "time_sec": bucket_idx * bucket_size,
            "eye_contact_pct": round(cam_pct, 1),
            "dominant_gaze": Counter(bucket_gazes).most_common(1)[0][0]
        })

    # Face detection rate
    face_detected_pct = round(face_detected_count / max(processed_count, 1) * 100, 1)

    # Engagement score = weighted average of eye contact + face presence + blink normality
    blink_score = 10 if 10 <= blink_rate <= 25 else 7 if 5 <= blink_rate <= 35 else 4
    engagement_raw = (eye_contact_score * 0.6 + blink_score * 0.2 +
                      min(face_detected_pct / 10.0, 10) * 0.2)
    engagement_score = round(np.clip(engagement_raw, 1, 10), 1)

    engagement_labels = {10: "Outstanding", 9: "Excellent", 8: "Very Good",
                         7: "Good", 6: "Above Average", 5: "Average",
                         4: "Below Average", 3: "Poor", 2: "Very Poor", 1: "Critical"}
    engagement_label = engagement_labels.get(int(engagement_score), "Average")

    print(f"✅ Eye Contact: {eye_contact_pct}% ({eye_contact_label}) | "
          f"Blink rate: {blink_rate}/min | Engagement: {engagement_score}/10")

    return {
        "eye_contact_pct": eye_contact_pct,
        "eye_contact_score": eye_contact_score,
        "eye_contact_label": eye_contact_label,
        "gaze_distribution": gaze_distribution,
        "blink_rate_per_min": blink_rate,
        "blink_count": blink_count,
        "attention_timeline": attention_timeline,
        "total_frames_analyzed": processed_count,
        "video_duration": round(video_duration, 1),
        "head_pose_avg": head_pose_avg,
        "engagement_score": int(engagement_score),
        "engagement_label": engagement_label,
        "face_detected_pct": face_detected_pct,
        "processing_time": round(elapsed, 1),
        "error": None
    }


def get_eye_contact_feedback(data: Dict) -> List[str]:
    """
    Generate actionable feedback based on eye contact analysis.
    """
    feedback = []
    pct   = data.get("eye_contact_pct", 0)
    blink = data.get("blink_rate_per_min", 0)
    pose  = data.get("head_pose_avg", {})
    dist  = data.get("gaze_distribution", {})

    if pct >= 65:
        feedback.append("✅ Excellent eye contact — projects confidence and engagement")
    elif pct >= 45:
        feedback.append("👍 Adequate eye contact — slightly more direct gaze would help")
    else:
        feedback.append("⚠️ Low eye contact — practice maintaining gaze with the interviewer")

    if dist.get("Down", 0) > 20:
        feedback.append("📉 Frequent downward gaze — avoid reading from notes; practice answers")
    if dist.get("Away", 0) > 15:
        feedback.append("↔️  Frequent head turns — stay face-forward during answers")
    if dist.get("Up", 0) > 15:
        feedback.append("⬆️  Frequent upward gaze — may signal lack of recall or preparation")

    if blink < 8:
        feedback.append("😐 Very low blink rate — may appear overly intense or nervous")
    elif blink > 30:
        feedback.append("👁️  High blink rate — may indicate stress or anxiety")
    else:
        feedback.append("✅ Normal blink rate — natural and relaxed")

    yaw = abs(pose.get("yaw", 0))
    if yaw > 15:
        feedback.append("↩️  Head frequently turned — try to face the camera directly")

    return feedback


# ── CLI convenience ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python eye_contact_detector.py <video_file>")
        sys.exit(1)

    result = analyze_eye_contact(sys.argv[1])
    if result["error"]:
        print(f"❌ {result['error']}")
    else:
        print(f"\n👁️  Eye Contact: {result['eye_contact_pct']}% ({result['eye_contact_label']})")
        print(f"📊 Gaze Distribution: {result['gaze_distribution']}")
        print(f"💓 Blink Rate: {result['blink_rate_per_min']} blinks/min")
        print(f"🎯 Engagement Score: {result['engagement_score']}/10")
        print(f"🗺️  Head Pose (avg): Yaw={result['head_pose_avg']['yaw']}° "
              f"Pitch={result['head_pose_avg']['pitch']}°")
        print("\nFeedback:")
        for f in get_eye_contact_feedback(result):
            print(f"  {f}")
