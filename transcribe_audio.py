"""
transcribe_audio.py
───────────────────
Transcribes interview audio or video files using OpenAI Whisper.
Supports: .mp4, .mkv, .avi, .mov, .mp3, .wav, .m4a, .ogg, .flac
"""

import os
import tempfile
import time
from pathlib import Path
from typing import Dict, Optional, Union
import warnings

warnings.filterwarnings("ignore")


# ── Whisper model cache (loaded once per session) ──────────────────────────────
_whisper_model = None
_loaded_model_size = None


def load_whisper_model(model_size: str = "base") -> object:
    """
    Load and cache the Whisper model.

    Args:
        model_size: Whisper model variant.
            - "tiny"   → fastest,  lowest accuracy  (~39M params)
            - "base"   → balanced, good accuracy     (~74M params)
            - "small"  → better,   moderate speed    (~244M params)
            - "medium" → great,    slower            (~769M params)
            - "large"  → best,     slowest           (~1550M params)

    Returns:
        Loaded Whisper model instance
    """
    global _whisper_model, _loaded_model_size

    if _whisper_model is not None and _loaded_model_size == model_size:
        return _whisper_model

    try:
        import whisper
        print(f"⏳ Loading Whisper '{model_size}' model...")
        start = time.time()
        _whisper_model = whisper.load_model(model_size)
        _loaded_model_size = model_size
        elapsed = time.time() - start
        print(f"✅ Whisper model loaded in {elapsed:.1f}s")
        return _whisper_model

    except ImportError:
        raise ImportError(
            "OpenAI Whisper is not installed.\n"
            "Run: pip install openai-whisper"
        )


def extract_audio_from_video(video_path: str, output_dir: Optional[str] = None) -> str:
    """
    Extract audio track from a video file using ffmpeg via subprocess.

    Args:
        video_path: Path to input video file
        output_dir: Directory for temporary audio file (uses system temp if None)

    Returns:
        Path to extracted .wav audio file
    """
    import subprocess

    if output_dir is None:
        output_dir = tempfile.gettempdir()

    video_name = Path(video_path).stem
    audio_path = os.path.join(output_dir, f"{video_name}_extracted.wav")

    cmd = [
        "ffmpeg", "-y",
        "-i", video_path,
        "-vn",                    # No video
        "-acodec", "pcm_s16le",  # WAV format
        "-ar", "16000",          # 16 kHz sample rate (Whisper default)
        "-ac", "1",              # Mono channel
        audio_path
    ]

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=120
        )
        if result.returncode != 0:
            raise RuntimeError(f"FFmpeg error: {result.stderr}")
        return audio_path

    except FileNotFoundError:
        # ffmpeg not available — attempt with moviepy as fallback
        try:
            from moviepy.editor import VideoFileClip
            clip = VideoFileClip(video_path)
            clip.audio.write_audiofile(audio_path, fps=16000, nbytes=2, codec='pcm_s16le', logger=None)
            clip.close()
            return audio_path
        except ImportError:
            raise RuntimeError(
                "ffmpeg not found and moviepy not installed.\n"
                "Install ffmpeg: https://ffmpeg.org/download.html\n"
                "Or: pip install moviepy"
            )


def transcribe_file(
    file_path: str,
    model_size: str = "base",
    language: Optional[str] = None,
    task: str = "transcribe"
) -> Dict:
    """
    Main transcription function.
    Accepts audio or video files and returns full transcript with metadata.

    Args:
        file_path: Path to audio (.mp3, .wav, .m4a, .flac, .ogg)
                   or video (.mp4, .mkv, .avi, .mov) file
        model_size: Whisper model size (default: "base")
        language: Force language (e.g. "en") or None for auto-detect
        task: "transcribe" or "translate" (translate → English)

    Returns:
        Dict with:
            - transcript (str): Full transcript text
            - segments (list): Word/segment-level timestamps
            - language (str): Detected language
            - duration_seconds (float): Audio duration
            - word_count (int): Total word count
            - processing_time (float): Transcription wall time
            - error (str|None): Error message if any
    """
    if not os.path.exists(file_path):
        return {
            "transcript": "",
            "segments": [],
            "language": "unknown",
            "duration_seconds": 0,
            "word_count": 0,
            "processing_time": 0,
            "error": f"File not found: {file_path}"
        }

    ext = Path(file_path).suffix.lower()
    VIDEO_EXTS = {".mp4", ".mkv", ".avi", ".mov", ".webm", ".flv"}
    AUDIO_EXTS = {".mp3", ".wav", ".m4a", ".ogg", ".flac", ".aac", ".opus"}

    audio_path = file_path
    temp_audio = None

    try:
        # ── Extract audio from video if needed ────────────────────────────
        if ext in VIDEO_EXTS:
            print(f"🎬 Extracting audio from video: {Path(file_path).name}")
            audio_path = extract_audio_from_video(file_path)
            temp_audio = audio_path
        elif ext not in AUDIO_EXTS:
            return {
                "transcript": "",
                "segments": [],
                "language": "unknown",
                "duration_seconds": 0,
                "word_count": 0,
                "processing_time": 0,
                "error": f"Unsupported file type: {ext}"
            }

        # ── Load model ────────────────────────────────────────────────────
        model = load_whisper_model(model_size)

        # ── Run transcription ─────────────────────────────────────────────
        print(f"🎙️  Transcribing: {Path(audio_path).name}")
        start_time = time.time()

        options = {
            "task": task,
            "verbose": False,
            "word_timestamps": True,
        }
        if language:
            options["language"] = language

        result = model.transcribe(audio_path, **options)
        processing_time = time.time() - start_time

        # ── Post-process ──────────────────────────────────────────────────
        transcript = result.get("text", "").strip()
        segments = result.get("segments", [])
        detected_language = result.get("language", "unknown")

        # Calculate audio duration from segments
        duration = 0.0
        if segments:
            duration = segments[-1].get("end", 0)

        # Clean up segments for serialization
        clean_segments = []
        for seg in segments:
            clean_segments.append({
                "id": seg.get("id"),
                "start": round(seg.get("start", 0), 2),
                "end": round(seg.get("end", 0), 2),
                "text": seg.get("text", "").strip(),
                "confidence": round(seg.get("avg_logprob", 0), 4)
            })

        word_count = len(transcript.split()) if transcript else 0

        print(f"✅ Transcription complete in {processing_time:.1f}s")
        print(f"   Words: {word_count} | Language: {detected_language} | Duration: {duration:.1f}s")

        return {
            "transcript": transcript,
            "segments": clean_segments,
            "language": detected_language,
            "duration_seconds": round(duration, 2),
            "word_count": word_count,
            "processing_time": round(processing_time, 2),
            "error": None
        }

    except Exception as e:
        return {
            "transcript": "",
            "segments": [],
            "language": "unknown",
            "duration_seconds": 0,
            "word_count": 0,
            "processing_time": 0,
            "error": str(e)
        }

    finally:
        # Clean up temporary audio file
        if temp_audio and os.path.exists(temp_audio):
            try:
                os.remove(temp_audio)
            except Exception:
                pass


def format_transcript_with_timestamps(segments: list) -> str:
    """
    Format transcript segments with human-readable timestamps.

    Args:
        segments: List of segment dicts from transcribe_file()

    Returns:
        Formatted transcript string with [MM:SS] timestamps
    """
    if not segments:
        return "No segments available."

    lines = []
    for seg in segments:
        start = seg.get("start", 0)
        minutes = int(start // 60)
        seconds = int(start % 60)
        timestamp = f"[{minutes:02d}:{seconds:02d}]"
        text = seg.get("text", "").strip()
        if text:
            lines.append(f"{timestamp} {text}")

    return "\n".join(lines)


# ── CLI convenience ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python transcribe_audio.py <audio_or_video_file> [model_size]")
        sys.exit(1)

    file_path = sys.argv[1]
    model_size = sys.argv[2] if len(sys.argv) > 2 else "base"

    result = transcribe_file(file_path, model_size=model_size)

    if result["error"]:
        print(f"❌ Error: {result['error']}")
    else:
        print("\n" + "=" * 60)
        print("TRANSCRIPT")
        print("=" * 60)
        print(result["transcript"])
        print("\n" + "=" * 60)
        print(f"Words      : {result['word_count']}")
        print(f"Duration   : {result['duration_seconds']}s")
        print(f"Language   : {result['language']}")
        print(f"Processed  : {result['processing_time']}s")
        print("=" * 60)
