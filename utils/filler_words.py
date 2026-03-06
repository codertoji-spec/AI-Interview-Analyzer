"""
Filler Word Detection Utility
Detects and quantifies filler words in candidate transcripts.
"""

import re
from collections import Counter
from typing import Dict, List, Tuple


# Comprehensive filler word lexicon
FILLER_WORDS = [
    "uh", "um", "uhh", "umm", "ugh",
    "like", "literally", "basically", "actually",
    "you know", "you know what i mean",
    "kind of", "sort of", "i mean",
    "right", "okay", "so", "well",
    "just", "honestly", "obviously",
    "anyway", "whatever", "stuff",
    "thing", "things", "and stuff",
]

# Multi-word fillers (phrases)
PHRASE_FILLERS = [
    "you know",
    "you know what i mean",
    "kind of",
    "sort of",
    "i mean",
    "and stuff",
    "like i said",
    "at the end of the day",
    "to be honest",
    "to be fair",
    "as i said",
    "like i was saying",
]

# Single-word fillers
WORD_FILLERS = [
    "uh", "um", "uhh", "umm", "ugh",
    "like", "basically", "actually",
    "right", "okay", "so", "well",
    "just", "literally", "honestly",
    "obviously", "anyway", "whatever",
]


def detect_filler_words(transcript: str) -> Dict:
    """
    Detect and count filler words in a transcript.

    Args:
        transcript: Raw interview transcript text

    Returns:
        Dictionary with filler word statistics
    """
    if not transcript or not transcript.strip():
        return {
            "total_fillers": 0,
            "filler_frequency": {},
            "filler_rate": 0.0,
            "filler_details": [],
            "severity": "None"
        }

    text_lower = transcript.lower().strip()
    words = text_lower.split()
    total_words = len(words)

    filler_counts = Counter()
    filler_positions = []

    # Detect multi-word phrase fillers first
    for phrase in PHRASE_FILLERS:
        pattern = r'\b' + re.escape(phrase) + r'\b'
        matches = list(re.finditer(pattern, text_lower))
        if matches:
            filler_counts[phrase] += len(matches)
            for match in matches:
                filler_positions.append({
                    "word": phrase,
                    "position": match.start(),
                    "type": "phrase"
                })

    # Detect single-word fillers
    for i, word in enumerate(words):
        clean_word = re.sub(r'[^\w]', '', word)
        if clean_word in WORD_FILLERS:
            filler_counts[clean_word] += 1
            filler_positions.append({
                "word": clean_word,
                "position": i,
                "type": "word"
            })

    total_fillers = sum(filler_counts.values())
    filler_rate = (total_fillers / total_words * 100) if total_words > 0 else 0

    # Severity classification
    if filler_rate == 0:
        severity = "None"
    elif filler_rate < 3:
        severity = "Low"
    elif filler_rate < 7:
        severity = "Moderate"
    elif filler_rate < 12:
        severity = "High"
    else:
        severity = "Very High"

    # Sort by frequency
    sorted_fillers = dict(
        sorted(filler_counts.items(), key=lambda x: x[1], reverse=True)
    )

    return {
        "total_fillers": total_fillers,
        "filler_frequency": sorted_fillers,
        "filler_rate": round(filler_rate, 2),
        "total_words": total_words,
        "filler_details": filler_positions[:20],  # Top 20 instances
        "severity": severity,
        "most_common": list(sorted_fillers.keys())[:5]
    }


def get_filler_summary(filler_data: Dict) -> str:
    """
    Generate a human-readable filler word summary.

    Args:
        filler_data: Output from detect_filler_words()

    Returns:
        Formatted summary string
    """
    if filler_data["total_fillers"] == 0:
        return "✅ No significant filler words detected. Excellent speech clarity."

    summary_lines = [
        f"⚠️  Total Filler Words: {filler_data['total_fillers']}",
        f"📊 Filler Rate: {filler_data['filler_rate']}% of total speech",
        f"🔴 Severity: {filler_data['severity']}",
    ]

    if filler_data["filler_frequency"]:
        top_fillers = list(filler_data["filler_frequency"].items())[:5]
        filler_str = ", ".join([f'"{w}" ({c}x)' for w, c in top_fillers])
        summary_lines.append(f"🗣️  Most Used: {filler_str}")

    return "\n".join(summary_lines)


def calculate_filler_penalty(filler_data: Dict) -> float:
    """
    Calculate a penalty score (0-1) based on filler word usage.
    Used in scoring pipeline.

    Returns:
        0.0 = no penalty (excellent), 1.0 = maximum penalty (very poor)
    """
    rate = filler_data.get("filler_rate", 0)

    if rate == 0:
        return 0.0
    elif rate < 3:
        return 0.1
    elif rate < 5:
        return 0.25
    elif rate < 8:
        return 0.45
    elif rate < 12:
        return 0.65
    else:
        return 0.85
