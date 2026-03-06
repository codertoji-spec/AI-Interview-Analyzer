"""
sentiment_analysis.py
─────────────────────
Performs multi-level sentiment analysis on interview responses using
HuggingFace Transformers (DistilBERT / RoBERTa).

Analyzes:
  - Overall transcript sentiment
  - Per-segment sentiment progression
  - Emotion detection (optional)
  - Confidence and professionalism tone markers
"""

import re
import time
import warnings
from typing import Dict, List, Optional, Tuple

import numpy as np

warnings.filterwarnings("ignore")


# ── Model cache ────────────────────────────────────────────────────────────────
_sentiment_pipeline = None
_emotion_pipeline = None


def load_sentiment_model(model_name: str = "distilbert-base-uncased-finetuned-sst-2-english"):
    """
    Load and cache the sentiment analysis pipeline.

    Default model: DistilBERT SST-2 (fast, accurate for binary sentiment)
    Alternative:   cardiffnlp/twitter-roberta-base-sentiment-latest (3-class)
    """
    global _sentiment_pipeline

    if _sentiment_pipeline is not None:
        return _sentiment_pipeline

    try:
        from transformers import pipeline
        print("⏳ Loading sentiment model...")
        start = time.time()
        _sentiment_pipeline = pipeline(
            "sentiment-analysis",
            model=model_name,
            truncation=True,
            max_length=512,
            device=-1  # CPU; change to 0 for GPU
        )
        print(f"✅ Sentiment model loaded in {time.time() - start:.1f}s")
        return _sentiment_pipeline

    except ImportError:
        raise ImportError("transformers not installed. Run: pip install transformers torch")


def load_emotion_model():
    """
    Load emotion detection model (j-hartmann/emotion-english-distilroberta-base).
    Detects: anger, disgust, fear, joy, neutral, sadness, surprise
    """
    global _emotion_pipeline

    if _emotion_pipeline is not None:
        return _emotion_pipeline

    try:
        from transformers import pipeline
        _emotion_pipeline = pipeline(
            "text-classification",
            model="j-hartmann/emotion-english-distilroberta-base",
            truncation=True,
            max_length=512,
            device=-1
        )
        return _emotion_pipeline
    except Exception:
        return None  # Emotion model is optional


def chunk_text(text: str, max_words: int = 80) -> List[str]:
    """
    Split long text into chunks for segment-level sentiment analysis.

    Args:
        text: Input text
        max_words: Maximum words per chunk

    Returns:
        List of text chunks
    """
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    chunks = []
    current_chunk = []
    current_len = 0

    for sentence in sentences:
        words = sentence.split()
        if current_len + len(words) > max_words and current_chunk:
            chunks.append(" ".join(current_chunk))
            current_chunk = words
            current_len = len(words)
        else:
            current_chunk.extend(words)
            current_len += len(words)

    if current_chunk:
        chunks.append(" ".join(current_chunk))

    return [c for c in chunks if len(c.strip()) > 10]


def map_to_three_class(label: str, score: float) -> Tuple[str, float]:
    """
    Map binary (POSITIVE/NEGATIVE) model output to 3-class sentiment.

    Returns:
        (sentiment, confidence)
    """
    label_upper = label.upper()

    if label_upper == "POSITIVE":
        if score >= 0.85:
            return "Positive", score
        elif score >= 0.65:
            return "Neutral", score * 0.7
        else:
            return "Neutral", score
    else:  # NEGATIVE
        if score >= 0.85:
            return "Negative", score
        elif score >= 0.65:
            return "Neutral", score * 0.7
        else:
            return "Neutral", score


def analyze_sentiment(transcript: str, include_segments: bool = True) -> Dict:
    """
    Perform comprehensive sentiment analysis on interview transcript.

    Args:
        transcript: Full interview transcript text
        include_segments: Whether to analyze per-chunk sentiment progression

    Returns:
        Complete sentiment analysis dictionary
    """
    if not transcript or not transcript.strip():
        return {
            "overall_sentiment": "Neutral",
            "overall_confidence": 0.5,
            "sentiment_score": 0.0,
            "positive_ratio": 0.0,
            "neutral_ratio": 1.0,
            "negative_ratio": 0.0,
            "segments": [],
            "progression": "Unknown",
            "tone_markers": {},
            "error": "Empty transcript"
        }

    try:
        sentiment_pipe = load_sentiment_model()

        # ── Overall Sentiment ──────────────────────────────────────────────
        # Truncate to 512 tokens for overall analysis
        truncated = " ".join(transcript.split()[:400])
        overall_result = sentiment_pipe(truncated)[0]
        overall_label, overall_conf = map_to_three_class(
            overall_result["label"], overall_result["score"]
        )

        # ── Segment-Level Analysis ─────────────────────────────────────────
        segment_results = []
        positive_count = 0
        negative_count = 0
        neutral_count = 0

        if include_segments:
            chunks = chunk_text(transcript, max_words=80)

            if chunks:
                # Batch inference for efficiency
                raw_results = sentiment_pipe(chunks, batch_size=8, truncation=True)

                for i, (chunk, result) in enumerate(zip(chunks, raw_results)):
                    label, conf = map_to_three_class(result["label"], result["score"])

                    if label == "Positive":
                        positive_count += 1
                    elif label == "Negative":
                        negative_count += 1
                    else:
                        neutral_count += 1

                    segment_results.append({
                        "segment_id": i + 1,
                        "text": chunk[:120] + "..." if len(chunk) > 120 else chunk,
                        "sentiment": label,
                        "confidence": round(conf, 3)
                    })
        else:
            # Count from overall only
            if overall_label == "Positive":
                positive_count = 1
            elif overall_label == "Negative":
                negative_count = 1
            else:
                neutral_count = 1

        total_segments = max(len(segment_results), 1)
        positive_ratio = round(positive_count / total_segments, 3)
        negative_ratio = round(negative_count / total_segments, 3)
        neutral_ratio = round(neutral_count / total_segments, 3)

        # Continuous sentiment score: -1 (very negative) → +1 (very positive)
        sentiment_score = round(positive_ratio - negative_ratio, 3)

        # ── Sentiment Progression ─────────────────────────────────────────
        progression = "Stable"
        if len(segment_results) >= 4:
            first_half = [s["sentiment"] for s in segment_results[:len(segment_results)//2]]
            second_half = [s["sentiment"] for s in segment_results[len(segment_results)//2:]]
            pos_first = first_half.count("Positive") / len(first_half)
            pos_second = second_half.count("Positive") / len(second_half)

            if pos_second - pos_first > 0.3:
                progression = "Improving"
            elif pos_first - pos_second > 0.3:
                progression = "Declining"
            elif max(positive_ratio, neutral_ratio, negative_ratio) == neutral_ratio:
                progression = "Consistently Neutral"
            else:
                progression = "Stable"

        # ── Tone Markers ──────────────────────────────────────────────────
        tone_markers = analyze_professional_tone(transcript)

        # ── Interview-Specific Interpretation ─────────────────────────────
        interview_tone = interpret_interview_sentiment(
            overall_label, sentiment_score, positive_ratio, negative_ratio, tone_markers
        )

        print(f"✅ Sentiment: {overall_label} ({overall_conf:.2f}) | "
              f"Score: {sentiment_score} | Progression: {progression}")

        return {
            "overall_sentiment": overall_label,
            "overall_confidence": round(overall_conf, 3),
            "sentiment_score": sentiment_score,
            "positive_ratio": positive_ratio,
            "neutral_ratio": neutral_ratio,
            "negative_ratio": negative_ratio,
            "segments": segment_results,
            "progression": progression,
            "tone_markers": tone_markers,
            "interview_tone": interview_tone,
            "error": None
        }

    except Exception as e:
        print(f"❌ Sentiment analysis error: {e}")
        return {
            "overall_sentiment": "Neutral",
            "overall_confidence": 0.5,
            "sentiment_score": 0.0,
            "positive_ratio": 0.33,
            "neutral_ratio": 0.33,
            "negative_ratio": 0.33,
            "segments": [],
            "progression": "Unknown",
            "tone_markers": {},
            "interview_tone": "Unable to analyze",
            "error": str(e)
        }


def analyze_professional_tone(text: str) -> Dict:
    """
    Detect professional tone markers beyond simple sentiment.
    Rule-based analysis for interview-specific signals.

    Returns:
        Dictionary of tone marker categories and findings
    """
    text_lower = text.lower()

    # ── Enthusiasm markers ─────────────────────────────────────────────────
    enthusiasm_words = [
        "excited", "passionate", "love", "enjoy", "enthusiastic",
        "motivated", "eager", "thrive", "driven", "inspiring",
        "challenge", "opportunity", "growth", "fascinated"
    ]
    enthusiasm_count = sum(1 for w in enthusiasm_words if w in text_lower)

    # ── Professional language ──────────────────────────────────────────────
    professional_words = [
        "collaborate", "stakeholder", "deliverable", "initiative",
        "strategic", "leverage", "implement", "optimize", "streamline",
        "cross-functional", "objective", "kpi", "roi", "agile", "scrum"
    ]
    professional_count = sum(1 for w in professional_words if w in text_lower)

    # ── Negativity signals ─────────────────────────────────────────────────
    negative_signals = [
        "hate", "terrible", "worst", "horrible", "fired", "quit",
        "toxic", "nightmare", "disaster", "awful", "boring", "useless"
    ]
    negative_signal_count = sum(1 for w in negative_signals if w in text_lower)

    # ── Achievement language ───────────────────────────────────────────────
    achievement_words = [
        "achieved", "delivered", "implemented", "improved", "increased",
        "reduced", "optimized", "built", "developed", "launched", "led",
        "managed", "created", "designed", "automated", "saved"
    ]
    achievement_count = sum(1 for w in achievement_words if w in text_lower)

    # ── Hedging language ───────────────────────────────────────────────────
    hedging_words = [
        "maybe", "possibly", "might", "could be", "perhaps",
        "not sure", "i think", "i guess", "probably"
    ]
    hedging_count = sum(1 for w in hedging_words if w in text_lower)

    return {
        "enthusiasm": {
            "count": enthusiasm_count,
            "level": "High" if enthusiasm_count >= 3 else "Medium" if enthusiasm_count >= 1 else "Low"
        },
        "professionalism": {
            "count": professional_count,
            "level": "High" if professional_count >= 3 else "Medium" if professional_count >= 1 else "Low"
        },
        "achievements_focus": {
            "count": achievement_count,
            "level": "Strong" if achievement_count >= 4 else "Moderate" if achievement_count >= 2 else "Weak"
        },
        "negative_signals": {
            "count": negative_signal_count,
            "concern": negative_signal_count >= 2
        },
        "hedging": {
            "count": hedging_count,
            "concern": hedging_count >= 4
        }
    }


def interpret_interview_sentiment(
    sentiment: str,
    score: float,
    positive_ratio: float,
    negative_ratio: float,
    tone_markers: Dict
) -> str:
    """
    Translate sentiment data into an interview-specific interpretation.

    Returns:
        Human-readable interview tone description
    """
    enthusiasm = tone_markers.get("enthusiasm", {}).get("level", "Low")
    achievements = tone_markers.get("achievements_focus", {}).get("level", "Weak")
    negative_concern = tone_markers.get("negative_signals", {}).get("concern", False)
    hedging_concern = tone_markers.get("hedging", {}).get("concern", False)

    # Build description
    parts = []

    if sentiment == "Positive" and score > 0.3:
        parts.append("Generally positive and confident tone")
    elif sentiment == "Neutral":
        parts.append("Balanced, professional tone")
    elif sentiment == "Negative":
        parts.append("Somewhat negative or uncertain tone detected")

    if enthusiasm == "High":
        parts.append("shows genuine enthusiasm for the role")
    elif achievements == "Strong":
        parts.append("demonstrates strong achievement orientation")

    if negative_concern:
        parts.append("⚠️ some negative language detected (potential concern)")
    if hedging_concern:
        parts.append("⚠️ frequent hedging may indicate lack of confidence")

    return "; ".join(parts) if parts else "Neutral professional tone"


def get_sentiment_emoji(sentiment: str) -> str:
    """Return an emoji for a sentiment label."""
    mapping = {
        "Positive": "😊",
        "Neutral": "😐",
        "Negative": "😟"
    }
    return mapping.get(sentiment, "❓")


def format_sentiment_report(sentiment_data: Dict) -> str:
    """
    Format sentiment analysis as a human-readable report.

    Args:
        sentiment_data: Output from analyze_sentiment()

    Returns:
        Formatted report string
    """
    emoji = get_sentiment_emoji(sentiment_data["overall_sentiment"])
    lines = [
        "=" * 55,
        "         SENTIMENT ANALYSIS REPORT",
        "=" * 55,
        "",
        f"🎭 OVERALL SENTIMENT: {emoji} {sentiment_data['overall_sentiment']}",
        f"   Confidence      : {sentiment_data['overall_confidence']:.1%}",
        f"   Sentiment Score : {sentiment_data['sentiment_score']:+.3f} (-1 to +1)",
        "",
        "📊 SENTIMENT BREAKDOWN",
        f"   Positive Segments: {sentiment_data['positive_ratio']:.1%}",
        f"   Neutral Segments : {sentiment_data['neutral_ratio']:.1%}",
        f"   Negative Segments: {sentiment_data['negative_ratio']:.1%}",
        "",
        f"📈 PROGRESSION: {sentiment_data['progression']}",
        "",
        "🎯 INTERVIEW TONE",
        f"   {sentiment_data.get('interview_tone', 'N/A')}",
        "",
        "🏷️  TONE MARKERS",
    ]

    tm = sentiment_data.get("tone_markers", {})
    if tm:
        lines.append(f"   Enthusiasm      : {tm.get('enthusiasm', {}).get('level', 'N/A')}")
        lines.append(f"   Professionalism : {tm.get('professionalism', {}).get('level', 'N/A')}")
        lines.append(f"   Achievement Focus: {tm.get('achievements_focus', {}).get('level', 'N/A')}")
        if tm.get("negative_signals", {}).get("concern"):
            lines.append("   ⚠️  Negative language detected")
        if tm.get("hedging", {}).get("concern"):
            lines.append("   ⚠️  Frequent hedging language detected")

    lines.append("=" * 55)
    return "\n".join(lines)


# ── CLI convenience ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    sample = """
    I'm really excited about this opportunity because I've always been passionate about 
    building scalable machine learning systems. In my previous role, I successfully 
    implemented a recommendation engine that increased user engagement by 35%. 
    I enjoy collaborating with cross-functional teams and I believe I can bring 
    significant value to your engineering team. I've worked with Python, PyTorch, 
    and AWS extensively and I'm very confident in my technical abilities.
    """

    result = analyze_sentiment(sample)
    print(format_sentiment_report(result))
