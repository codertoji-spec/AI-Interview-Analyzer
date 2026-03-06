"""
emotion_detector.py
───────────────────
Dual-channel emotion detection for interview analysis:

  CHANNEL 1 — Video Frames (Computer Vision)
      Uses DeepFace (RetinaFace + FER backbone) to detect facial
      emotions from video frames: angry, disgust, fear, happy,
      sad, surprise, neutral.

  CHANNEL 2 — Transcript Text (NLP)
      Uses HuggingFace j-hartmann/emotion-english-distilroberta-base
      to detect text emotions: anger, disgust, fear, joy, neutral,
      sadness, surprise.

Outputs:
  - Per-frame dominant emotion + probabilities
  - Per-second emotion timeline
  - Overall emotion distribution
  - Emotion arc (how emotions evolve through the interview)
  - Interview-specific interpretation and score
"""

import os
import cv2
import time
import warnings
import numpy as np
from typing import Dict, List, Optional, Tuple
from collections import Counter

warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"   # Suppress TF logs


# ── Emotion colour palette ─────────────────────────────────────────────────────
EMOTION_COLORS = {
    "happy":    "#27ae60",
    "joy":      "#27ae60",
    "neutral":  "#7f8c8d",
    "surprise": "#f39c12",
    "sad":      "#2980b9",
    "sadness":  "#2980b9",
    "angry":    "#e74c3c",
    "anger":    "#e74c3c",
    "fear":     "#8e44ad",
    "disgust":  "#16a085",
}

EMOTION_EMOJIS = {
    "happy":    "😊",
    "joy":      "😊",
    "neutral":  "😐",
    "surprise": "😮",
    "sad":      "😢",
    "sadness":  "😢",
    "angry":    "😠",
    "anger":    "😠",
    "fear":     "😨",
    "disgust":  "🤢",
}

# Interview-positive emotions
POSITIVE_EMOTIONS = {"happy", "joy", "surprise"}
NEUTRAL_EMOTIONS  = {"neutral"}
NEGATIVE_EMOTIONS = {"sad", "sadness", "angry", "anger", "fear", "disgust"}

# ── Model cache ────────────────────────────────────────────────────────────────
_text_emotion_pipe = None


def load_text_emotion_model():
    """Load and cache the HuggingFace text emotion pipeline."""
    global _text_emotion_pipe
    if _text_emotion_pipe is not None:
        return _text_emotion_pipe
    try:
        from transformers import pipeline
        print("⏳ Loading text emotion model...")
        _text_emotion_pipe = pipeline(
            "text-classification",
            model="j-hartmann/emotion-english-distilroberta-base",
            top_k=None,          # Return ALL emotion scores
            truncation=True,
            max_length=512,
            device=-1
        )
        print("✅ Text emotion model loaded")
        return _text_emotion_pipe
    except Exception as e:
        print(f"⚠️  Text emotion model failed: {e}")
        return None


# ─────────────────────────────────────────────────────────────────────────────
#  CHANNEL 1: VIDEO / FACIAL EMOTION DETECTION
# ─────────────────────────────────────────────────────────────────────────────

def analyze_facial_emotions(
    video_path: str,
    sample_fps: int = 2,
    progress_callback=None
) -> Dict:
    """
    Detect facial emotions from video using DeepFace.

    Args:
        video_path: Path to video file
        sample_fps: Frames to sample per second (default 2)
        progress_callback: Optional callable(pct: float)

    Returns:
        Facial emotion analysis dictionary
    """
    print("😮 Starting facial emotion detection...")
    start = time.time()

    fallback = {
        "frame_emotions": [],
        "emotion_distribution": {},
        "dominant_emotion": "neutral",
        "emotion_timeline": [],
        "emotion_arc": "Stable",
        "positive_pct": 0,
        "negative_pct": 0,
        "neutral_pct": 0,
        "interview_score": 5,
        "interview_label": "Unknown",
        "total_frames": 0,
        "processing_time": 0,
        "backend": "none",
        "error": None
    }

    # ── Try DeepFace ──────────────────────────────────────────────────────
    deepface_available = False
    try:
        from deepface import DeepFace
        deepface_available = True
    except ImportError:
        pass

    # ── Try FER as fallback ───────────────────────────────────────────────
    fer_available = False
    fer_detector = None
    if not deepface_available:
        try:
            from fer import FER
            fer_detector = FER(mtcnn=True)
            fer_available = True
        except ImportError:
            pass

    if not deepface_available and not fer_available:
        fallback["error"] = (
            "No facial emotion backend available.\n"
            "Install one of:\n"
            "  pip install deepface\n"
            "  pip install fer"
        )
        return fallback

    backend = "deepface" if deepface_available else "fer"
    print(f"   Using backend: {backend}")

    # ── Open video ─────────────────────────────────────────────────────────
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        fallback["error"] = f"Cannot open video: {video_path}"
        return fallback

    native_fps   = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    video_duration = total_frames / native_fps
    frame_step = max(1, int(native_fps / sample_fps))

    # ── Frame-by-frame analysis ────────────────────────────────────────────
    frame_emotions: List[Dict] = []
    frame_count = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        frame_count += 1
        if frame_count % frame_step != 0:
            continue

        timestamp = frame_count / native_fps

        # Resize for speed
        h, w = frame.shape[:2]
        scale = min(1.0, 480 / max(w, h))
        if scale < 1.0:
            frame = cv2.resize(frame, (int(w * scale), int(h * scale)))

        emotions = {}
        dominant = "neutral"

        try:
            if deepface_available:
                from deepface import DeepFace
                analysis = DeepFace.analyze(
                    img_path=frame,
                    actions=["emotion"],
                    enforce_detection=False,
                    silent=True
                )
                if isinstance(analysis, list):
                    analysis = analysis[0]
                emotions = {k.lower(): round(v / 100.0, 3)
                            for k, v in analysis.get("emotion", {}).items()}
                dominant = analysis.get("dominant_emotion", "neutral").lower()

            elif fer_available:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                fer_result = fer_detector.detect_emotions(rgb)
                if fer_result:
                    emotions = {k.lower(): round(v, 3)
                                for k, v in fer_result[0]["emotions"].items()}
                    dominant = max(emotions, key=emotions.get)

        except Exception:
            emotions = {"neutral": 1.0}
            dominant = "neutral"

        frame_emotions.append({
            "timestamp": round(timestamp, 2),
            "dominant": dominant,
            "scores": emotions
        })

        if progress_callback and len(frame_emotions) % 10 == 0:
            pct = min(0.99, frame_count / max(total_frames, 1))
            progress_callback(pct)

    cap.release()
    elapsed = time.time() - start
    print(f"   Analysed {len(frame_emotions)} frames in {elapsed:.1f}s")

    if not frame_emotions:
        fallback["error"] = "No frames analysed"
        return fallback

    return _aggregate_facial_emotions(frame_emotions, video_duration, elapsed, backend)


def _aggregate_facial_emotions(
    frame_emotions: List[Dict],
    video_duration: float,
    elapsed: float,
    backend: str
) -> Dict:
    """Aggregate per-frame emotion data into statistics."""
    dominants = [f["dominant"] for f in frame_emotions]
    total = len(dominants)

    # Raw distribution
    counts = Counter(dominants)
    distribution = {k: round(v / total * 100, 1) for k, v in counts.most_common()}

    overall_dominant = counts.most_common(1)[0][0]

    # Positive / Neutral / Negative split
    pos_pct  = sum(distribution.get(e, 0) for e in POSITIVE_EMOTIONS)
    neg_pct  = sum(distribution.get(e, 0) for e in NEGATIVE_EMOTIONS)
    neu_pct  = sum(distribution.get(e, 0) for e in NEUTRAL_EMOTIONS)

    # Timeline (10-second buckets)
    bucket_size = 10
    timeline_buckets: Dict[int, List[str]] = {}
    for fe in frame_emotions:
        bucket = int(fe["timestamp"] // bucket_size)
        timeline_buckets.setdefault(bucket, []).append(fe["dominant"])

    emotion_timeline = []
    for b_idx in sorted(timeline_buckets.keys()):
        bucket_doms = timeline_buckets[b_idx]
        bucket_counts = Counter(bucket_doms)
        dom = bucket_counts.most_common(1)[0][0]
        pos = sum(1 for e in bucket_doms if e in POSITIVE_EMOTIONS) / len(bucket_doms) * 100
        emotion_timeline.append({
            "time_sec": b_idx * bucket_size,
            "dominant_emotion": dom,
            "positive_pct": round(pos, 1),
            "distribution": {k: round(v / len(bucket_doms) * 100, 1)
                             for k, v in bucket_counts.most_common(3)}
        })

    # Emotion arc (first third vs last third)
    arc = "Stable"
    if len(emotion_timeline) >= 3:
        n = len(emotion_timeline)
        first = [t["dominant_emotion"] for t in emotion_timeline[:n//3]]
        last  = [t["dominant_emotion"] for t in emotion_timeline[2*n//3:]]
        first_pos = sum(1 for e in first if e in POSITIVE_EMOTIONS) / max(len(first), 1)
        last_pos  = sum(1 for e in last  if e in POSITIVE_EMOTIONS) / max(len(last),  1)

        if last_pos - first_pos > 0.25:
            arc = "Improving (ends positively)"
        elif first_pos - last_pos > 0.25:
            arc = "Declining (starts better)"
        elif first_pos > 0.5 and last_pos > 0.5:
            arc = "Consistently Positive"
        elif first_pos < 0.2 and last_pos < 0.2:
            arc = "Consistently Tense"
        else:
            arc = "Mixed / Variable"

    # Interview score based on positive emotion ratio & consistency
    if pos_pct >= 50 and neg_pct < 20:
        score = 9
        label = "Excellent Presentation"
    elif pos_pct >= 35:
        score = 7
        label = "Good Emotional Presence"
    elif neu_pct >= 60:
        score = 6
        label = "Calm & Professional"
    elif neg_pct >= 40:
        score = 4
        label = "Visibly Stressed / Tense"
    else:
        score = 5
        label = "Mixed Emotional Signals"

    # Average scores across all frames (for radar chart)
    all_scores: Dict[str, List[float]] = {}
    for fe in frame_emotions:
        for emo, val in fe.get("scores", {}).items():
            all_scores.setdefault(emo, []).append(val)
    avg_scores = {k: round(float(np.mean(v)) * 100, 1) for k, v in all_scores.items()}

    print(f"✅ Dominant emotion: {overall_dominant} | Positive: {pos_pct:.0f}% | Score: {score}/10")

    return {
        "frame_emotions": frame_emotions[:200],   # Cap for serialisation
        "emotion_distribution": distribution,
        "dominant_emotion": overall_dominant,
        "avg_emotion_scores": avg_scores,
        "emotion_timeline": emotion_timeline,
        "emotion_arc": arc,
        "positive_pct": round(pos_pct, 1),
        "negative_pct": round(neg_pct, 1),
        "neutral_pct": round(neu_pct, 1),
        "interview_score": score,
        "interview_label": label,
        "total_frames": len(frame_emotions),
        "video_duration": round(video_duration, 1),
        "processing_time": round(elapsed, 1),
        "backend": backend,
        "error": None
    }


# ─────────────────────────────────────────────────────────────────────────────
#  CHANNEL 2: TEXT / TRANSCRIPT EMOTION DETECTION
# ─────────────────────────────────────────────────────────────────────────────

def analyze_text_emotions(transcript: str) -> Dict:
    """
    Detect emotions in the interview transcript using HuggingFace BERT.

    Args:
        transcript: Full interview transcript text

    Returns:
        Text emotion analysis dictionary
    """
    print("📝 Analysing transcript emotions...")

    fallback = {
        "overall_emotion": "neutral",
        "emotion_scores": {},
        "segment_emotions": [],
        "dominant_emotions": [],
        "emotion_summary": "Analysis unavailable",
        "error": None
    }

    if not transcript or not transcript.strip():
        fallback["error"] = "Empty transcript"
        return fallback

    pipe = load_text_emotion_model()
    if pipe is None:
        fallback["error"] = "Text emotion model unavailable"
        return fallback

    try:
        # ── Full-transcript emotion ────────────────────────────────────────
        truncated = " ".join(transcript.split()[:400])
        overall_result = pipe(truncated)[0]  # list of {label, score}
        overall_scores = {r["label"].lower(): round(r["score"], 3) for r in overall_result}
        overall_dominant = max(overall_scores, key=overall_scores.get)

        # ── Segment-level emotions ─────────────────────────────────────────
        import re
        sentences = re.split(r'(?<=[.!?])\s+', transcript.strip())
        # Group into chunks of ~3 sentences
        chunks = [" ".join(sentences[i:i+3]) for i in range(0, len(sentences), 3)]
        chunks = [c for c in chunks if len(c.split()) > 5]

        segment_emotions = []
        if chunks:
            seg_results = pipe(chunks[:30], batch_size=8, truncation=True)
            for i, (chunk, result) in enumerate(zip(chunks[:30], seg_results)):
                scores = {r["label"].lower(): round(r["score"], 3) for r in result}
                dominant = max(scores, key=scores.get)
                segment_emotions.append({
                    "segment_id": i + 1,
                    "text_preview": chunk[:80] + "..." if len(chunk) > 80 else chunk,
                    "dominant_emotion": dominant,
                    "scores": scores
                })

        # ── Top 3 emotions ─────────────────────────────────────────────────
        top_emotions = sorted(overall_scores.items(), key=lambda x: x[1], reverse=True)[:3]
        dominant_emotions = [{"emotion": k, "confidence": v} for k, v in top_emotions]

        # ── Summary ────────────────────────────────────────────────────────
        emotion_summary = _build_emotion_summary(overall_dominant, overall_scores, segment_emotions)

        print(f"✅ Text emotion: {overall_dominant} ({overall_scores.get(overall_dominant, 0):.2%})")

        return {
            "overall_emotion": overall_dominant,
            "emotion_scores": overall_scores,
            "segment_emotions": segment_emotions,
            "dominant_emotions": dominant_emotions,
            "emotion_summary": emotion_summary,
            "error": None
        }

    except Exception as e:
        fallback["error"] = str(e)
        return fallback


def _build_emotion_summary(dominant: str, scores: Dict, segments: List[Dict]) -> str:
    """Build a human-readable emotion summary for the report."""
    parts = []

    emo_map = {
        "joy":      "positive and enthusiastic",
        "happy":    "positive and enthusiastic",
        "neutral":  "calm and composed",
        "surprise": "engaged and reactive",
        "sadness":  "somewhat subdued or reflective",
        "sad":      "somewhat subdued or reflective",
        "anger":    "tense or frustrated",
        "angry":    "tense or frustrated",
        "fear":     "nervous or anxious",
        "disgust":  "uncomfortable or disapproving",
    }

    parts.append(f"Candidate's responses feel {emo_map.get(dominant, dominant)}")

    # Count emotion variety
    if segments:
        seg_doms = Counter(s["dominant_emotion"] for s in segments)
        if len(seg_doms) >= 4:
            parts.append("showing emotionally varied responses across topics")
        elif seg_doms.get("joy", 0) + seg_doms.get("neutral", 0) >= len(segments) * 0.7:
            parts.append("maintaining consistently professional tone throughout")

    return "; ".join(parts) + "."


# ─────────────────────────────────────────────────────────────────────────────
#  COMBINED ANALYSIS
# ─────────────────────────────────────────────────────────────────────────────

def analyze_emotions(
    video_path: Optional[str] = None,
    transcript: Optional[str] = None,
    sample_fps: int = 2,
    progress_callback=None
) -> Dict:
    """
    Run both facial and text emotion detection and merge results.

    Args:
        video_path: Path to video file (None to skip visual analysis)
        transcript: Interview transcript text (None to skip text analysis)
        sample_fps: Video sampling rate
        progress_callback: Optional progress callback

    Returns:
        Merged emotion analysis dictionary
    """
    facial = {}
    text   = {}

    if video_path and os.path.exists(video_path):
        facial = analyze_facial_emotions(video_path, sample_fps, progress_callback)

    if transcript:
        text = analyze_text_emotions(transcript)

    # ── Merge signals ──────────────────────────────────────────────────────
    has_facial = not facial.get("error") and facial.get("total_frames", 0) > 0
    has_text   = not text.get("error")   and text.get("overall_emotion")

    # Normalise emotion names between models
    def normalise(emo: str) -> str:
        return {"joy": "happy", "sadness": "sad", "anger": "angry"}.get(emo, emo)

    if has_facial and has_text:
        face_dom = normalise(facial.get("dominant_emotion", "neutral"))
        text_dom = normalise(text.get("overall_emotion", "neutral"))
        if face_dom == text_dom:
            combined_dominant = face_dom
            agreement = "High"
        elif face_dom in POSITIVE_EMOTIONS and text_dom in POSITIVE_EMOTIONS:
            combined_dominant = face_dom
            agreement = "High"
        elif face_dom in NEGATIVE_EMOTIONS and text_dom in NEGATIVE_EMOTIONS:
            combined_dominant = face_dom
            agreement = "Moderate"
        else:
            combined_dominant = text_dom   # trust text more for interviews
            agreement = "Low"
        combined_score = round((facial.get("interview_score", 5) * 0.5 +
                                 5 * 0.5), 1)  # text contributes a fixed neutral
    elif has_facial:
        combined_dominant = normalise(facial.get("dominant_emotion", "neutral"))
        agreement = "N/A (video only)"
        combined_score = facial.get("interview_score", 5)
    elif has_text:
        combined_dominant = normalise(text.get("overall_emotion", "neutral"))
        agreement = "N/A (text only)"
        combined_score = 5
    else:
        combined_dominant = "neutral"
        agreement = "N/A"
        combined_score = 5

    return {
        "facial": facial,
        "text": text,
        "combined_dominant_emotion": combined_dominant,
        "channel_agreement": agreement,
        "combined_interview_score": combined_score,
        "has_facial_data": has_facial,
        "has_text_data": has_text,
    }


def get_emotion_feedback(emotion_data: Dict) -> List[str]:
    """
    Generate coaching feedback from emotion analysis results.
    """
    feedback = []
    facial = emotion_data.get("facial", {})
    text   = emotion_data.get("text",   {})

    # Facial feedback
    if facial and not facial.get("error"):
        pos = facial.get("positive_pct", 0)
        neg = facial.get("negative_pct", 0)

        if pos >= 40:
            feedback.append("✅ Positive facial expressions — creates a warm, engaging impression")
        elif neg >= 35:
            feedback.append("⚠️ Frequent tense/negative expressions detected — work on relaxed confidence")
        elif facial.get("neutral_pct", 0) >= 60:
            feedback.append("😐 Very neutral expressions — a few genuine smiles would improve likability")

        arc = facial.get("emotion_arc", "")
        if "Improving" in arc:
            feedback.append("📈 Emotional arc improves as interview progresses — good recovery")
        elif "Declining" in arc:
            feedback.append("📉 Energy and positivity decline toward the end — prepare stronger closing")

    # Text feedback
    if text and not text.get("error"):
        dom = text.get("overall_emotion", "neutral")
        scores = text.get("emotion_scores", {})
        fear_score = scores.get("fear", 0)
        joy_score  = scores.get("joy",  0)

        if dom == "joy":
            feedback.append("✅ Enthusiastic and positive language in responses")
        elif dom in ("fear", "sadness"):
            feedback.append(f"⚠️ {dom.title()} detected in word choice — use more confident language")
        if fear_score > 0.35:
            feedback.append("💡 High anxiety signals in speech — practice breathing and pacing")
        if joy_score > 0.4:
            feedback.append("✅ Genuine enthusiasm evident in transcript — very positive signal")

    if not feedback:
        feedback.append("ℹ️ Insufficient emotion data for detailed feedback")

    return feedback


# ── CLI convenience ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys

    if len(sys.argv) >= 2:
        # Video analysis
        result = analyze_emotions(video_path=sys.argv[1])
        facial = result["facial"]
        print(f"\n😮 Dominant Emotion: {result['combined_dominant_emotion']}")
        if not facial.get("error"):
            print(f"📊 Distribution: {facial['emotion_distribution']}")
            print(f"😊 Positive: {facial['positive_pct']}% | "
                  f"😟 Negative: {facial['negative_pct']}% | "
                  f"😐 Neutral: {facial['neutral_pct']}%")
            print(f"🎯 Score: {facial['interview_score']}/10 ({facial['interview_label']})")
    else:
        # Text-only demo
        sample = """
        I'm really excited about this position. I successfully delivered several 
        challenging projects and I'm confident in my ability to contribute meaningfully.
        I love working with teams and solving complex technical problems.
        """
        result = analyze_emotions(transcript=sample)
        text = result["text"]
        print(f"\n📝 Text Emotion: {text['overall_emotion']}")
        print(f"📊 Scores: {text['emotion_scores']}")
        print(f"💬 Summary: {text['emotion_summary']}")
