"""
analyze_speech.py
─────────────────
Performs comprehensive speech analysis on interview transcripts.
Orchestrates filler word detection, speaking speed, and fluency metrics.
"""

import re
import string
from typing import Dict, List, Optional
import numpy as np

from utils.filler_words import detect_filler_words, get_filler_summary, calculate_filler_penalty
from utils.speech_metrics import (
    compute_speaking_speed,
    analyze_audio_features,
    generate_speech_profile
)


def preprocess_text(text: str) -> str:
    """
    Clean and normalize transcript text for analysis.

    Args:
        text: Raw transcript string

    Returns:
        Cleaned text
    """
    if not text:
        return ""

    # Normalize whitespace
    text = re.sub(r'\s+', ' ', text.strip())

    # Remove special formatting artifacts from Whisper
    text = re.sub(r'\[.*?\]', '', text)   # Remove [MUSIC], [LAUGHTER], etc.
    text = re.sub(r'\(.*?\)', '', text)   # Remove (inaudible), etc.

    # Normalize punctuation spacing
    text = re.sub(r'\s([?.!,;:])', r'\1', text)

    return text.strip()


def count_sentences(text: str) -> int:
    """Count approximate number of sentences in text."""
    sentences = re.split(r'[.!?]+', text)
    return len([s for s in sentences if s.strip()])


def compute_vocabulary_richness(text: str) -> Dict:
    """
    Compute vocabulary diversity metrics.

    Returns:
        Dict with type-token ratio and unique word count
    """
    if not text:
        return {"unique_words": 0, "total_words": 0, "ttr": 0.0, "richness": "N/A"}

    # Tokenize and normalize
    words = text.lower().split()
    words = [re.sub(r'[^\w]', '', w) for w in words if w]
    words = [w for w in words if len(w) > 1]  # Remove single chars

    total = len(words)
    unique = len(set(words))
    ttr = round(unique / total, 3) if total > 0 else 0

    if ttr >= 0.75:
        richness = "Excellent"
    elif ttr >= 0.60:
        richness = "Good"
    elif ttr >= 0.45:
        richness = "Average"
    elif ttr >= 0.30:
        richness = "Limited"
    else:
        richness = "Poor"

    return {
        "unique_words": unique,
        "total_words": total,
        "ttr": ttr,
        "richness": richness
    }


def detect_answer_structure(text: str) -> Dict:
    """
    Detect whether candidate uses structured answer techniques (STAR, etc.).

    Returns:
        Structure analysis dictionary
    """
    text_lower = text.lower()

    # STAR method indicators
    situation_words = ["situation", "context", "background", "when i", "working at", "in my previous"]
    task_words = ["task", "responsible", "needed to", "had to", "my role was", "goal was"]
    action_words = ["i did", "i implemented", "i built", "i developed", "i created", "action i took"]
    result_words = ["result", "outcome", "achieved", "improved", "reduced", "increased", "led to", "resulted in"]

    has_situation = any(w in text_lower for w in situation_words)
    has_task = any(w in text_lower for w in task_words)
    has_action = any(w in text_lower for w in action_words)
    has_result = any(w in text_lower for w in result_words)

    star_score = sum([has_situation, has_task, has_action, has_result])

    # Technical depth indicators
    technical_terms = [
        "algorithm", "framework", "api", "database", "model", "architecture",
        "pipeline", "microservice", "deployment", "optimization", "scalability",
        "machine learning", "deep learning", "neural", "transformer", "docker",
        "kubernetes", "cloud", "aws", "azure", "gcp", "python", "java", "sql",
        "regression", "classification", "clustering", "feature engineering",
        "cross-validation", "hyperparameter", "precision", "recall", "f1"
    ]
    tech_count = sum(1 for term in technical_terms if term in text_lower)

    # Confidence indicators
    confident_phrases = [
        "i am confident", "i have experience", "i successfully",
        "i achieved", "i led", "i managed", "proven track record",
        "i believe", "in my experience"
    ]
    uncertain_phrases = [
        "i think maybe", "i'm not sure", "possibly", "i guess",
        "kind of", "sort of", "not really", "i don't know",
        "i'm not certain", "maybe i"
    ]

    confidence_positive = sum(1 for p in confident_phrases if p in text_lower)
    confidence_negative = sum(1 for p in uncertain_phrases if p in text_lower)
    net_confidence = confidence_positive - confidence_negative

    return {
        "star_method": {
            "has_situation": has_situation,
            "has_task": has_task,
            "has_action": has_action,
            "has_result": has_result,
            "star_score": star_score,
            "uses_star": star_score >= 3
        },
        "technical_depth": {
            "tech_term_count": tech_count,
            "level": "High" if tech_count >= 5 else "Medium" if tech_count >= 2 else "Low"
        },
        "confidence_indicators": {
            "positive_count": confidence_positive,
            "negative_count": confidence_negative,
            "net_score": net_confidence,
            "confidence": "High" if net_confidence > 1 else "Medium" if net_confidence >= 0 else "Low"
        }
    }


def analyze_speech(
    transcript: str,
    audio_duration_seconds: float,
    audio_path: Optional[str] = None
) -> Dict:
    """
    Master speech analysis function.
    Combines all linguistic and acoustic metrics.

    Args:
        transcript: Full transcript text from Whisper
        audio_duration_seconds: Length of audio in seconds
        audio_path: Optional path to audio for acoustic analysis

    Returns:
        Complete speech analysis dictionary
    """
    print("🔍 Analyzing speech metrics...")

    # ── Text Preprocessing ─────────────────────────────────────────────────
    clean_text = preprocess_text(transcript)
    total_words = len(clean_text.split()) if clean_text else 0

    # ── Filler Word Detection ──────────────────────────────────────────────
    print("   → Detecting filler words...")
    filler_data = detect_filler_words(clean_text)

    # ── Speaking Speed ─────────────────────────────────────────────────────
    print("   → Computing speaking speed...")
    speed_metrics = compute_speaking_speed(total_words, audio_duration_seconds)

    # ── Vocabulary Richness ────────────────────────────────────────────────
    print("   → Analyzing vocabulary...")
    vocab_metrics = compute_vocabulary_richness(clean_text)

    # ── Answer Structure ───────────────────────────────────────────────────
    print("   → Detecting answer structure...")
    structure_metrics = detect_answer_structure(clean_text)

    # ── Acoustic Features (if audio path provided) ─────────────────────────
    acoustic_features = {}
    if audio_path:
        print("   → Extracting acoustic features...")
        acoustic_features = analyze_audio_features(audio_path)

    # ── Speech Profile ─────────────────────────────────────────────────────
    speech_profile = generate_speech_profile(speed_metrics, filler_data)

    # ── Sentence Statistics ────────────────────────────────────────────────
    sentence_count = count_sentences(clean_text)
    avg_sentence_length = round(total_words / sentence_count, 1) if sentence_count > 0 else 0

    # ── Paragraph / Response Length ───────────────────────────────────────
    if total_words < 50:
        response_length = "Very Short"
        length_score = 3
    elif total_words < 150:
        response_length = "Short"
        length_score = 6
    elif total_words < 400:
        response_length = "Appropriate"
        length_score = 9
    elif total_words < 700:
        response_length = "Detailed"
        length_score = 8
    else:
        response_length = "Overly Long"
        length_score = 6

    print("✅ Speech analysis complete.")

    return {
        # Core stats
        "total_words": total_words,
        "sentence_count": sentence_count,
        "avg_sentence_length": avg_sentence_length,
        "response_length": response_length,
        "response_length_score": length_score,

        # Filler words
        "filler_data": filler_data,
        "filler_summary": get_filler_summary(filler_data),

        # Speaking speed
        "speed_metrics": speed_metrics,

        # Vocabulary
        "vocabulary": vocab_metrics,

        # Answer structure
        "structure": structure_metrics,

        # Acoustic features
        "acoustic": acoustic_features,

        # Overall profile
        "speech_profile": speech_profile,

        # Quick-access summary fields
        "wpm": speed_metrics["wpm"],
        "pace": speed_metrics["pace"],
        "total_fillers": filler_data["total_fillers"],
        "filler_rate": filler_data["filler_rate"],
        "fluency_score": speech_profile["fluency_score"],
        "fluency_label": speech_profile["fluency_label"],
    }


def format_speech_report(analysis: Dict) -> str:
    """
    Format speech analysis as a human-readable report.

    Args:
        analysis: Output from analyze_speech()

    Returns:
        Formatted report string
    """
    lines = [
        "=" * 55,
        "         SPEECH ANALYSIS REPORT",
        "=" * 55,
        "",
        "📊 BASIC STATISTICS",
        f"   Total Words       : {analysis['total_words']}",
        f"   Sentences         : {analysis['sentence_count']}",
        f"   Avg Sentence Len  : {analysis['avg_sentence_length']} words",
        f"   Response Length   : {analysis['response_length']}",
        "",
        "🗣️  SPEAKING SPEED",
        f"   Words Per Minute  : {analysis['wpm']}",
        f"   Pace              : {analysis['pace']}",
        f"   Evaluation        : {analysis['speed_metrics']['evaluation']}",
        "",
        "⚠️  FILLER WORDS",
        analysis['filler_summary'],
        "",
        "📚 VOCABULARY",
        f"   Unique Words      : {analysis['vocabulary']['unique_words']}",
        f"   Type-Token Ratio  : {analysis['vocabulary']['ttr']}",
        f"   Richness          : {analysis['vocabulary']['richness']}",
        "",
        "🏗️  ANSWER STRUCTURE",
        f"   STAR Method       : {'Yes' if analysis['structure']['star_method']['uses_star'] else 'No'} "
        f"(Score: {analysis['structure']['star_method']['star_score']}/4)",
        f"   Technical Depth   : {analysis['structure']['technical_depth']['level']}",
        f"   Confidence Level  : {analysis['structure']['confidence_indicators']['confidence']}",
        "",
        "🎯 OVERALL FLUENCY",
        f"   Fluency Score     : {analysis['fluency_score']}/10",
        f"   Fluency Label     : {analysis['fluency_label']}",
        "=" * 55,
    ]

    return "\n".join(lines)


# ── CLI convenience ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys

    # Demo analysis
    sample_transcript = """
    Um, so I built a machine learning resume screening system using sentence transformers, 
    you know, and like it was really quite challenging. I mean, I used BERT embeddings 
    to represent resumes and job descriptions, and then basically computed cosine similarity 
    to rank candidates. Uh, the result was like a 40% reduction in screening time and 
    I improved the quality of shortlisted candidates by about 25%. I worked closely with 
    the HR team to collect labeled data, and I deployed the solution on AWS using FastAPI 
    and Docker containers.
    """

    result = analyze_speech(sample_transcript, audio_duration_seconds=90.0)
    print(format_speech_report(result))
