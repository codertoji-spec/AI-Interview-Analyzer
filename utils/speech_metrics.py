"""
Speech Metrics Utility
Computes speaking speed, pause analysis, and fluency metrics
from audio signals using librosa.
"""

import numpy as np
from typing import Dict, Optional, Tuple
import warnings

warnings.filterwarnings("ignore")


def compute_speaking_speed(total_words: int, audio_duration_seconds: float) -> Dict:
    """
    Calculate words per minute and classify speaking pace.

    Args:
        total_words: Number of words in transcript
        audio_duration_seconds: Total audio duration in seconds

    Returns:
        Dictionary with WPM and pace classification
    """
    if audio_duration_seconds <= 0:
        return {
            "wpm": 0,
            "pace": "Unknown",
            "evaluation": "Unable to calculate — no audio duration",
            "score": 5
        }

    minutes = audio_duration_seconds / 60.0
    wpm = total_words / minutes if minutes > 0 else 0
    wpm = round(wpm, 1)

    # WPM classifications based on research:
    # Optimal conversational speech: 120–180 WPM
    # Presentations: 100–150 WPM
    if wpm < 80:
        pace = "Very Slow"
        evaluation = "Too slow — may indicate lack of confidence or over-thinking"
        score = 4
    elif wpm < 110:
        pace = "Slow"
        evaluation = "Slightly slow — could be more natural and fluid"
        score = 6
    elif wpm <= 160:
        pace = "Optimal"
        evaluation = "Excellent pace — clear, natural, and easy to follow"
        score = 10
    elif wpm <= 190:
        pace = "Fast"
        evaluation = "Slightly fast — may reduce clarity for listeners"
        score = 7
    elif wpm <= 230:
        pace = "Too Fast"
        evaluation = "Too fast — listener may struggle to keep up"
        score = 5
    else:
        pace = "Very Fast"
        evaluation = "Extremely fast — significantly impacts comprehension"
        score = 3

    return {
        "wpm": wpm,
        "pace": pace,
        "evaluation": evaluation,
        "score": score,
        "total_words": total_words,
        "duration_seconds": round(audio_duration_seconds, 1),
        "duration_minutes": round(minutes, 2)
    }


def analyze_audio_features(audio_path: str) -> Dict:
    """
    Extract acoustic features from audio file using librosa.

    Args:
        audio_path: Path to audio file

    Returns:
        Dictionary with audio features
    """
    try:
        import librosa

        y, sr = librosa.load(audio_path, sr=16000, mono=True)
        duration = librosa.get_duration(y=y, sr=sr)

        # ── Energy / Volume ────────────────────────────────────────────────
        rms = librosa.feature.rms(y=y)[0]
        avg_energy = float(np.mean(rms))
        energy_std = float(np.std(rms))

        # ── Pitch (Fundamental Frequency) ──────────────────────────────────
        pitches, magnitudes = librosa.piptrack(y=y, sr=sr, fmin=50, fmax=400)
        pitch_values = pitches[magnitudes > np.median(magnitudes)]
        pitch_values = pitch_values[pitch_values > 0]
        avg_pitch = float(np.mean(pitch_values)) if len(pitch_values) > 0 else 0
        pitch_variance = float(np.std(pitch_values)) if len(pitch_values) > 0 else 0

        # ── Silence / Pause Detection ──────────────────────────────────────
        # Detect non-silent intervals
        non_silent = librosa.effects.split(y, top_db=30)
        speech_duration = sum((end - start) for start, end in non_silent) / sr
        silence_duration = duration - speech_duration
        silence_ratio = silence_duration / duration if duration > 0 else 0

        # Count pauses (gaps in non-silent regions > 0.5s)
        pause_count = 0
        if len(non_silent) > 1:
            for i in range(1, len(non_silent)):
                gap = (non_silent[i][0] - non_silent[i - 1][1]) / sr
                if gap > 0.5:
                    pause_count += 1

        # ── Spectral Features (vocal quality) ─────────────────────────────
        spectral_centroid = float(np.mean(librosa.feature.spectral_centroid(y=y, sr=sr)))
        spectral_rolloff = float(np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr)))

        # ── MFCCs (vocal tract characteristics) ───────────────────────────
        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
        mfcc_means = np.mean(mfccs, axis=1).tolist()

        # ── Zero Crossing Rate (voice roughness) ──────────────────────────
        zcr = float(np.mean(librosa.feature.zero_crossing_rate(y=y)))

        # Vocal energy classification
        if avg_energy < 0.02:
            energy_level = "Very Low (Soft-spoken)"
            energy_score = 5
        elif avg_energy < 0.05:
            energy_level = "Low"
            energy_score = 6
        elif avg_energy < 0.12:
            energy_level = "Moderate"
            energy_score = 8
        elif avg_energy < 0.20:
            energy_level = "Good"
            energy_score = 9
        else:
            energy_level = "High"
            energy_score = 7

        # Pitch variation (expressiveness)
        if pitch_variance < 20:
            expressiveness = "Monotone"
            expressiveness_score = 4
        elif pitch_variance < 50:
            expressiveness = "Slightly Monotone"
            expressiveness_score = 6
        elif pitch_variance < 90:
            expressiveness = "Natural Variation"
            expressiveness_score = 9
        elif pitch_variance < 130:
            expressiveness = "Expressive"
            expressiveness_score = 8
        else:
            expressiveness = "Over-Expressive"
            expressiveness_score = 6

        return {
            "duration_seconds": round(duration, 2),
            "speech_duration": round(speech_duration, 2),
            "silence_duration": round(silence_duration, 2),
            "silence_ratio": round(silence_ratio, 3),
            "pause_count": pause_count,
            "avg_energy": round(avg_energy, 4),
            "energy_std": round(energy_std, 4),
            "energy_level": energy_level,
            "energy_score": energy_score,
            "avg_pitch_hz": round(avg_pitch, 1),
            "pitch_variance": round(pitch_variance, 1),
            "expressiveness": expressiveness,
            "expressiveness_score": expressiveness_score,
            "spectral_centroid": round(spectral_centroid, 1),
            "spectral_rolloff": round(spectral_rolloff, 1),
            "mfcc_means": [round(v, 3) for v in mfcc_means],
            "zero_crossing_rate": round(zcr, 5),
            "error": None
        }

    except Exception as e:
        return {
            "duration_seconds": 0,
            "speech_duration": 0,
            "silence_duration": 0,
            "silence_ratio": 0,
            "pause_count": 0,
            "avg_energy": 0,
            "energy_level": "Unknown",
            "energy_score": 5,
            "avg_pitch_hz": 0,
            "pitch_variance": 0,
            "expressiveness": "Unknown",
            "expressiveness_score": 5,
            "spectral_centroid": 0,
            "spectral_rolloff": 0,
            "mfcc_means": [],
            "zero_crossing_rate": 0,
            "error": str(e)
        }


def generate_speech_profile(metrics: Dict, filler_data: Dict) -> Dict:
    """
    Generate a holistic speech profile from all metrics.

    Args:
        metrics: Output from compute_speaking_speed()
        filler_data: Output from detect_filler_words()

    Returns:
        Comprehensive speech profile
    """
    scores = []

    # WPM score (0-10)
    wpm_score = metrics.get("score", 5)
    scores.append(wpm_score)

    # Filler score (0-10)
    filler_rate = filler_data.get("filler_rate", 0)
    if filler_rate < 2:
        filler_score = 10
    elif filler_rate < 5:
        filler_score = 8
    elif filler_rate < 8:
        filler_score = 6
    elif filler_rate < 12:
        filler_score = 4
    else:
        filler_score = 2
    scores.append(filler_score)

    # Overall fluency score
    fluency_score = round(np.mean(scores), 1)

    if fluency_score >= 8.5:
        fluency_label = "Excellent"
    elif fluency_score >= 7.0:
        fluency_label = "Good"
    elif fluency_score >= 5.5:
        fluency_label = "Average"
    elif fluency_score >= 3.5:
        fluency_label = "Below Average"
    else:
        fluency_label = "Poor"

    return {
        "fluency_score": fluency_score,
        "fluency_label": fluency_label,
        "wpm_score": wpm_score,
        "filler_score": filler_score,
        "component_scores": {
            "speaking_pace": wpm_score,
            "filler_words": filler_score,
        }
    }
