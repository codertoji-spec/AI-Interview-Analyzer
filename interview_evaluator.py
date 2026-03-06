"""
interview_evaluator.py
──────────────────────
Generates a structured AI-powered candidate evaluation using the
Anthropic Claude API.

Combines transcript + speech metrics + sentiment → expert HR report
with per-category scores and hiring recommendation.
"""

import json
import re
import time
from typing import Dict, Optional

import numpy as np


# ── Evaluation categories ──────────────────────────────────────────────────────
EVALUATION_CATEGORIES = [
    "Communication Clarity",
    "Confidence",
    "Technical Depth",
    "Conciseness",
    "Professionalism",
]


def build_evaluation_prompt(
    transcript: str,
    speech_metrics: Dict,
    sentiment_data: Dict,
) -> str:
    """
    Build the structured evaluation prompt for the LLM.

    Args:
        transcript: Full interview transcript
        speech_metrics: Output from analyze_speech()
        sentiment_data: Output from analyze_sentiment()

    Returns:
        Complete prompt string
    """
    # Truncate transcript for context window
    transcript_excerpt = transcript[:2500] + "..." if len(transcript) > 2500 else transcript

    # Format speech metrics
    wpm = speech_metrics.get("wpm", 0)
    pace = speech_metrics.get("pace", "Unknown")
    filler_count = speech_metrics.get("total_fillers", 0)
    filler_rate = speech_metrics.get("filler_rate", 0)
    total_words = speech_metrics.get("total_words", 0)
    vocab_richness = speech_metrics.get("vocabulary", {}).get("richness", "Unknown")
    tech_depth = speech_metrics.get("structure", {}).get("technical_depth", {}).get("level", "Unknown")
    uses_star = speech_metrics.get("structure", {}).get("star_method", {}).get("uses_star", False)
    confidence_level = speech_metrics.get("structure", {}).get("confidence_indicators", {}).get("confidence", "Unknown")

    # Format sentiment
    overall_sentiment = sentiment_data.get("overall_sentiment", "Neutral")
    sentiment_score = sentiment_data.get("sentiment_score", 0)
    enthusiasm = sentiment_data.get("tone_markers", {}).get("enthusiasm", {}).get("level", "Unknown")
    professionalism_tone = sentiment_data.get("tone_markers", {}).get("professionalism", {}).get("level", "Unknown")
    achievement_focus = sentiment_data.get("tone_markers", {}).get("achievements_focus", {}).get("level", "Unknown")
    progression = sentiment_data.get("progression", "Stable")

    prompt = f"""You are a senior HR expert and technical interviewer with 15+ years of experience evaluating candidates for software engineering and data science roles.

Analyze the following interview transcript and objective speech/sentiment metrics to produce a precise, evidence-based candidate evaluation.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
INTERVIEW TRANSCRIPT:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
{transcript_excerpt}

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
OBJECTIVE SPEECH METRICS:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
• Words Per Minute (WPM)   : {wpm} ({pace})
• Total Words              : {total_words}
• Filler Words Count       : {filler_count} ({filler_rate}% of speech)
• Vocabulary Richness      : {vocab_richness}
• Technical Terminology    : {tech_depth}
• Uses STAR Method         : {"Yes" if uses_star else "No"}
• Confidence Indicators    : {confidence_level}

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
SENTIMENT & TONE ANALYSIS:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
• Overall Sentiment        : {overall_sentiment} (score: {sentiment_score:+.2f})
• Enthusiasm Level         : {enthusiasm}
• Professionalism Tone     : {professionalism_tone}
• Achievement Focus        : {achievement_focus}
• Sentiment Progression    : {progression}

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
EVALUATION TASK:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Evaluate the candidate on exactly these 5 dimensions. Base scores strictly on evidence from the transcript and metrics above.

Scoring guide:
  10  = Exceptional, top 5% of candidates
  8–9 = Strong, above average
  6–7 = Adequate, meets requirements
  4–5 = Below expectations, needs improvement
  1–3 = Significant gaps, major concerns

RESPOND ONLY WITH A VALID JSON OBJECT in this exact structure (no markdown, no extra text):

{{
  "scores": {{
    "communication_clarity": <1-10>,
    "confidence": <1-10>,
    "technical_depth": <1-10>,
    "conciseness": <1-10>,
    "professionalism": <1-10>
  }},
  "overall_score": <1-10 weighted average>,
  "strengths": [
    "<specific strength 1 with evidence from transcript>",
    "<specific strength 2 with evidence>",
    "<specific strength 3 with evidence>"
  ],
  "weaknesses": [
    "<specific weakness 1 with evidence>",
    "<specific weakness 2 with evidence>"
  ],
  "key_observations": [
    "<notable observation about communication style>",
    "<notable observation about technical knowledge>",
    "<notable observation about cultural fit>"
  ],
  "improvement_suggestions": [
    "<actionable suggestion 1>",
    "<actionable suggestion 2>"
  ],
  "hiring_recommendation": "<one of: Strong Hire | Hire | Borderline | No Hire | Strong No Hire>",
  "recommendation_reasoning": "<2-3 sentence explanation of the hiring decision>",
  "interview_grade": "<one of: A | B | C | D | F>",
  "confidence_in_evaluation": "<High | Medium | Low>"
}}"""

    return prompt


def call_claude_api(prompt: str, max_tokens: int = 1200) -> Dict:
    """
    Call the Anthropic Claude API for evaluation.

    Args:
        prompt: Evaluation prompt
        max_tokens: Maximum response tokens

    Returns:
        Parsed JSON response dict
    """
    try:
        import anthropic

        client = anthropic.Anthropic()

        response = client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=max_tokens,
            messages=[
                {"role": "user", "content": prompt}
            ]
        )

        raw_text = response.content[0].text.strip()
        return {"raw_response": raw_text, "error": None}

    except ImportError:
        return {"raw_response": None, "error": "anthropic library not installed. Run: pip install anthropic"}
    except Exception as e:
        return {"raw_response": None, "error": str(e)}


def parse_evaluation_response(raw_response: str) -> Dict:
    """
    Parse the JSON evaluation response from Claude.

    Args:
        raw_response: Raw API response text

    Returns:
        Parsed evaluation dictionary
    """
    if not raw_response:
        return None

    try:
        # Remove markdown code fences if present
        clean = re.sub(r'```json\s*', '', raw_response)
        clean = re.sub(r'```\s*', '', clean)
        clean = clean.strip()

        # Find JSON object
        json_match = re.search(r'\{.*\}', clean, re.DOTALL)
        if json_match:
            return json.loads(json_match.group())
        else:
            return json.loads(clean)

    except json.JSONDecodeError:
        return None


def compute_rule_based_scores(speech_metrics: Dict, sentiment_data: Dict) -> Dict:
    """
    Compute rule-based evaluation scores as fallback when API is unavailable.
    Uses objective metrics to estimate category scores.

    Returns:
        Evaluation dictionary matching Claude's output format
    """
    # ── Communication Clarity ──────────────────────────────────────────────
    filler_rate = speech_metrics.get("filler_rate", 0)
    wpm_score = speech_metrics.get("speed_metrics", {}).get("score", 5)
    vocab = speech_metrics.get("vocabulary", {}).get("richness", "Average")
    vocab_map = {"Excellent": 10, "Good": 8, "Average": 6, "Limited": 4, "Poor": 2}
    vocab_score = vocab_map.get(vocab, 6)

    # Filler penalty
    if filler_rate < 2: filler_penalty = 0
    elif filler_rate < 5: filler_penalty = 1
    elif filler_rate < 8: filler_penalty = 2
    elif filler_rate < 12: filler_penalty = 3
    else: filler_penalty = 4

    clarity_score = round(np.clip((wpm_score + vocab_score) / 2 - filler_penalty, 1, 10))

    # ── Confidence ─────────────────────────────────────────────────────────
    conf_level = speech_metrics.get("structure", {}).get("confidence_indicators", {}).get("confidence", "Medium")
    conf_map = {"High": 8, "Medium": 6, "Low": 4}
    sentiment_boost = 1 if sentiment_data.get("overall_sentiment") == "Positive" else 0
    confidence_score = round(np.clip(conf_map.get(conf_level, 6) + sentiment_boost, 1, 10))

    # ── Technical Depth ─────────────────────────────────────────────────────
    tech = speech_metrics.get("structure", {}).get("technical_depth", {}).get("level", "Low")
    tech_map = {"High": 8, "Medium": 6, "Low": 4}
    technical_score = tech_map.get(tech, 5)

    # ── Conciseness ────────────────────────────────────────────────────────
    resp_len_score = speech_metrics.get("response_length_score", 6)
    conciseness_score = round(np.clip(resp_len_score - (filler_penalty * 0.5), 1, 10))

    # ── Professionalism ────────────────────────────────────────────────────
    prof_tone = sentiment_data.get("tone_markers", {}).get("professionalism", {}).get("level", "Low")
    prof_map = {"High": 9, "Medium": 7, "Low": 5}
    neg_concern = sentiment_data.get("tone_markers", {}).get("negative_signals", {}).get("concern", False)
    prof_score = prof_map.get(prof_tone, 6)
    if neg_concern:
        prof_score = max(1, prof_score - 2)

    scores = {
        "communication_clarity": int(clarity_score),
        "confidence": int(confidence_score),
        "technical_depth": int(technical_score),
        "conciseness": int(conciseness_score),
        "professionalism": int(prof_score)
    }

    # Weighted overall
    weights = [0.25, 0.20, 0.25, 0.15, 0.15]
    vals = list(scores.values())
    overall = round(sum(w * v for w, v in zip(weights, vals)), 1)

    # Build strengths / weaknesses
    strengths = []
    weaknesses = []
    sorted_cats = sorted(scores.items(), key=lambda x: x[1], reverse=True)

    for cat, score in sorted_cats[:3]:
        if score >= 7:
            strengths.append(f"{cat.replace('_', ' ').title()}: scoring {score}/10")

    for cat, score in sorted_cats:
        if score <= 5:
            weaknesses.append(f"{cat.replace('_', ' ').title()}: needs improvement (score: {score}/10)")

    # Hiring recommendation
    if overall >= 8.5:
        recommendation = "Strong Hire"
        grade = "A"
    elif overall >= 7.5:
        recommendation = "Hire"
        grade = "B"
    elif overall >= 6.0:
        recommendation = "Borderline"
        grade = "C"
    elif overall >= 4.5:
        recommendation = "No Hire"
        grade = "D"
    else:
        recommendation = "Strong No Hire"
        grade = "F"

    return {
        "scores": scores,
        "overall_score": overall,
        "strengths": strengths if strengths else ["Shows adequate communication skills"],
        "weaknesses": weaknesses if weaknesses else ["Limited data for detailed weakness analysis"],
        "key_observations": [
            f"Speaking pace: {speech_metrics.get('pace', 'N/A')} at {speech_metrics.get('wpm', 0)} WPM",
            f"Filler word usage: {filler_rate}% of speech",
            f"Vocabulary richness: {vocab}"
        ],
        "improvement_suggestions": [
            "Practice reducing filler words through mock interviews" if filler_rate > 5 else "Maintain current speech fluency",
            "Consider using the STAR method for structured answers" if not speech_metrics.get("structure", {}).get("star_method", {}).get("uses_star", False) else "Continue using structured answer frameworks"
        ],
        "hiring_recommendation": recommendation,
        "recommendation_reasoning": f"Based on objective metrics: WPM={speech_metrics.get('wpm', 0)}, filler rate={filler_rate}%, technical depth={tech}, overall score={overall}/10.",
        "interview_grade": grade,
        "confidence_in_evaluation": "Medium",
        "source": "rule_based"
    }


def generate_evaluation(
    transcript: str,
    speech_metrics: Dict,
    sentiment_data: Dict,
    use_api: bool = True
) -> Dict:
    """
    Main evaluation function.
    Attempts API-based evaluation, falls back to rule-based scoring.

    Args:
        transcript: Full interview transcript
        speech_metrics: Output from analyze_speech()
        sentiment_data: Output from analyze_sentiment()
        use_api: Whether to attempt the Claude API call

    Returns:
        Complete evaluation dictionary
    """
    print("🤖 Generating AI evaluation...")
    start = time.time()

    evaluation = None

    if use_api:
        # Build prompt
        prompt = build_evaluation_prompt(transcript, speech_metrics, sentiment_data)

        # Call API
        api_response = call_claude_api(prompt)

        if api_response["error"] is None and api_response["raw_response"]:
            evaluation = parse_evaluation_response(api_response["raw_response"])
            if evaluation:
                evaluation["source"] = "claude_api"
                print(f"✅ AI evaluation complete via Claude API ({time.time()-start:.1f}s)")
            else:
                print("⚠️  JSON parsing failed, falling back to rule-based scoring...")
        else:
            print(f"⚠️  API unavailable ({api_response['error']}), using rule-based scoring...")

    # Fallback to rule-based
    if evaluation is None:
        evaluation = compute_rule_based_scores(speech_metrics, sentiment_data)
        print(f"✅ Rule-based evaluation complete ({time.time()-start:.1f}s)")

    # ── Normalize and validate ─────────────────────────────────────────────
    evaluation = validate_evaluation(evaluation)

    return evaluation


def validate_evaluation(evaluation: Dict) -> Dict:
    """
    Validate and normalize evaluation output to ensure consistent structure.
    """
    # Ensure all required fields exist
    defaults = {
        "scores": {
            "communication_clarity": 5,
            "confidence": 5,
            "technical_depth": 5,
            "conciseness": 5,
            "professionalism": 5
        },
        "overall_score": 5.0,
        "strengths": [],
        "weaknesses": [],
        "key_observations": [],
        "improvement_suggestions": [],
        "hiring_recommendation": "Borderline",
        "recommendation_reasoning": "Insufficient data for recommendation.",
        "interview_grade": "C",
        "confidence_in_evaluation": "Low",
        "source": "unknown"
    }

    for key, default_val in defaults.items():
        if key not in evaluation:
            evaluation[key] = default_val

    # Clamp scores to 1-10
    for cat in evaluation["scores"]:
        evaluation["scores"][cat] = int(np.clip(evaluation["scores"][cat], 1, 10))

    evaluation["overall_score"] = round(np.clip(evaluation["overall_score"], 1, 10), 1)

    return evaluation


def format_evaluation_report(evaluation: Dict, candidate_name: str = "Candidate") -> str:
    """
    Format evaluation as a professional HR report.

    Args:
        evaluation: Output from generate_evaluation()
        candidate_name: Name of candidate (optional)

    Returns:
        Formatted report string
    """
    scores = evaluation.get("scores", {})
    overall = evaluation.get("overall_score", 0)
    recommendation = evaluation.get("hiring_recommendation", "Unknown")
    grade = evaluation.get("interview_grade", "?")

    # Recommendation emoji
    rec_emoji = {
        "Strong Hire": "🟢",
        "Hire": "🟩",
        "Borderline": "🟡",
        "No Hire": "🟠",
        "Strong No Hire": "🔴"
    }.get(recommendation, "⚪")

    lines = [
        "=" * 60,
        f"    AI INTERVIEW EVALUATION REPORT — {candidate_name.upper()}",
        "=" * 60,
        "",
        f"📊 OVERALL SCORE: {overall}/10   |   GRADE: {grade}",
        "",
        "━━ CATEGORY SCORES ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━",
        f"  Communication Clarity  : {'█' * scores.get('communication_clarity', 0):10s} {scores.get('communication_clarity', 0)}/10",
        f"  Confidence             : {'█' * scores.get('confidence', 0):10s} {scores.get('confidence', 0)}/10",
        f"  Technical Depth        : {'█' * scores.get('technical_depth', 0):10s} {scores.get('technical_depth', 0)}/10",
        f"  Conciseness            : {'█' * scores.get('conciseness', 0):10s} {scores.get('conciseness', 0)}/10",
        f"  Professionalism        : {'█' * scores.get('professionalism', 0):10s} {scores.get('professionalism', 0)}/10",
        "",
        "━━ STRENGTHS ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━",
    ]

    for s in evaluation.get("strengths", []):
        lines.append(f"  ✅ {s}")

    lines.append("")
    lines.append("━━ WEAKNESSES ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")

    for w in evaluation.get("weaknesses", []):
        lines.append(f"  ⚠️  {w}")

    lines.append("")
    lines.append("━━ KEY OBSERVATIONS ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")

    for o in evaluation.get("key_observations", []):
        lines.append(f"  📌 {o}")

    lines.append("")
    lines.append("━━ IMPROVEMENT SUGGESTIONS ━━━━━━━━━━━━━━━━━━━━━━━━━━━━")

    for i in evaluation.get("improvement_suggestions", []):
        lines.append(f"  💡 {i}")

    lines.extend([
        "",
        "━━ HIRING RECOMMENDATION ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━",
        f"  {rec_emoji} {recommendation}",
        f"  {evaluation.get('recommendation_reasoning', '')}",
        "",
        f"  Evaluation Source     : {evaluation.get('source', 'unknown').replace('_', ' ').title()}",
        f"  Evaluation Confidence : {evaluation.get('confidence_in_evaluation', 'Unknown')}",
        "=" * 60
    ])

    return "\n".join(lines)


# ── CLI convenience ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # Demo with sample data
    sample_transcript = """
    I built a machine learning resume screening system using sentence transformers and BERT.
    The system achieved 40 percent reduction in manual screening time. I enjoy building 
    scalable ML pipelines and I have strong Python and AWS experience.
    """

    sample_speech = {
        "wpm": 135,
        "pace": "Optimal",
        "total_words": 420,
        "total_fillers": 7,
        "filler_rate": 1.7,
        "speed_metrics": {"score": 9, "evaluation": "Optimal"},
        "vocabulary": {"richness": "Good", "ttr": 0.65},
        "structure": {
            "technical_depth": {"level": "High"},
            "star_method": {"uses_star": True, "star_score": 4},
            "confidence_indicators": {"confidence": "High"}
        },
        "response_length": "Appropriate",
        "response_length_score": 9
    }

    sample_sentiment = {
        "overall_sentiment": "Positive",
        "sentiment_score": 0.4,
        "progression": "Stable",
        "tone_markers": {
            "enthusiasm": {"level": "High"},
            "professionalism": {"level": "Medium"},
            "achievements_focus": {"level": "Strong"},
            "negative_signals": {"concern": False},
            "hedging": {"concern": False}
        }
    }

    result = generate_evaluation(sample_transcript, sample_speech, sample_sentiment)
    print(format_evaluation_report(result))
