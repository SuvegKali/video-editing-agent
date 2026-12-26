"""Index a folder of trip videos/photos into short scene records.

Default mode: send each whole video/photo to Gemini, get structured JSON.

    python index_media.py <input_folder> --out records.json [--prefilter]

Prefilter mode (--prefilter) is NOT implemented yet: default mode is built
and reviewed first, per project plan. The flag is accepted so the CLI
surface is fixed; it exits with a clear message for now.

Original files are only read, never modified. Results are cached by file
hash + mode next to the output file, so reruns do not pay twice.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import mimetypes
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

# --------------------------------------------------------------------------
# CONFIG — model, prices, thresholds. Everything tunable lives here.
# Prices: Gemini Developer API paid tier, USD per 1M tokens (official
# pricing page, checked 2026-12-26). gemini-3.5-flash-lite bills one input
# rate for all modalities (text / image / video / audio).
# --------------------------------------------------------------------------
CONFIG = {
    "model": "gemini-3.5-flash-lite",
    # USD per 1M tokens
    "price_input_per_million": 0.30,        # all input tokens
    "price_input_audio_per_million": 0.30,  # audio tokens (same rate)
    "price_output_per_million": 2.50,       # output incl. thinking tokens
    # Inline request cap: docs say total inline request must stay < 20 MB.
    # Larger files go through the Files API (upload + poll until ACTIVE).
    "inline_limit_bytes": 20 * 1024 * 1024,
    "upload_poll_interval_s": 5,
    "upload_timeout_s": 600,
    # Depth levels (--depth). All thresholds/settings live here.
    # media_resolution / video_fps: Gemini per-media settings (docs checked
    # 2026-12-26: low/medium video = 70 tok/frame, high = 280 tok/frame on
    # Gemini 3/4 models; custom fps via static processing VideoMetadata).
    # quick merges shots into longer scenes; detailed keeps per-shot records
    # and lowers the detector threshold so gradual cuts register.
    "depths": {
        "quick": {
            "scene_threshold": 27.0,
            "min_scene_duration_s": 20.0,
            "media_resolution": "MEDIA_RESOLUTION_LOW",
            "video_fps": 1.0,
        },
        "standard": {
            "scene_threshold": 27.0,
            "min_scene_duration_s": 3.0,
            "media_resolution": "MEDIA_RESOLUTION_MEDIUM",
            "video_fps": 1.0,
        },
        "detailed": {
            # AdaptiveDetector: measured on the 201s test video, tuned
            # adaptive (2.0 / min_content 10) = ContentDetector th=10
            # (39 cuts, longest 18.2s) vs th=15 (20 cuts, longest 35.1s).
            "detector": "adaptive",
            "adaptive_threshold": 2.0,
            "min_content_val": 10.0,
            "min_scene_duration_s": 0.5,
            # Fallback: split any remaining segment longer than this into
            # smaller equal windows, so records stay per-shot-scale.
            "max_segment_s": 6.0,
            "media_resolution": "MEDIA_RESOLUTION_HIGH",
            "video_fps": 2.0,
        },
    },
    # Lyrics (faster-whisper):
    "whisper_model": "small",       # faster-whisper model size
    "whisper_vad_filter": False,    # VAD can drop singing; keep it off for lyrics
    # Prefilter thresholds (used by --prefilter mode, added after review):
    "prefilter": {
        "min_blur_score": 100.0,       # OpenCV Laplacian variance below = blurry
        "duplicate_hamming_distance": 6,  # ImageHash distance <= = near-duplicate
    },
}

MODE = "default"
PROMPT_VERSION = "v6"

VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".webm", ".m4v", ".avi"}
PHOTO_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif", ".gif"}

# Structured-output schema for the five description fields. Gemini docs:
# pass the schema via config, do not duplicate it in the prompt text.
def _nullable_string(description: str) -> dict:
    # SDK Schema enum does not accept JSON-Schema ["string", "null"] type
    # lists (verified locally); anyOf STRING/NULL is the documented form.
    return {"anyOf": [{"type": "STRING"}, {"type": "NULL"}],
            "description": description}


def _nullable_number(description: str) -> dict:
    return {"anyOf": [{"type": "NUMBER"}, {"type": "NULL"}],
            "description": description}


MUSIC_SECTIONS = ["intro", "verse", "chorus", "instrumental", "bridge", "outro", "other"]

MUSIC_SECTION_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "start": _nullable_number("Section start in seconds from file start."),
        "end": _nullable_number("Section end in seconds from file start."),
        "section": {"type": "STRING", "enum": MUSIC_SECTIONS,
                    "description": "Musical section type."},
        "mood": _nullable_string("Mood/style of this section; instruments or vocals if clear. Never a guessed song title or artist."),
    },
    "required": ["start", "end", "section", "mood"],
}

SEGMENT_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "start": _nullable_number("Scene start in seconds from file start. Null for photos."),
        "end": _nullable_number("Scene end in seconds from file start. Null for photos."),
        "visual": _nullable_string("What is seen (excluding on-screen text, which goes in screen_text). Null if it cannot be told."),
        "screen_text": _nullable_string("Prominent on-screen text only: titles, credits, signs, captions, lyric overlays. Transcribe the main text. Null if there is no on-screen text or it cannot be read."),
        "speech": _nullable_string("Spoken dialogue only, in brief. Never singing and never on-screen text. Null if nobody speaks intelligibly."),
        "sounds": _nullable_string("Notable non-speech, non-music sounds. Null if none or cannot be told."),
        "people": _nullable_string("Brief count/description of people visible. Null if no people, or cannot be told."),
        "quality": _nullable_string("Brief quality judgement: sharpness, lighting, stability. Null if cannot be told."),
    },
    "required": ["start", "end", "visual", "screen_text", "speech", "sounds", "people", "quality"],
}

# Whole-file result: one scene record per detected shot (boundaries given
# in the prompt), plus music sections for the whole file as a separate list.
FILE_RESULT_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "scenes": {"type": "ARRAY", "items": SEGMENT_SCHEMA},
        "music": {"type": "ARRAY", "items": MUSIC_SECTION_SCHEMA},
        "music_theme": _nullable_string("Short one-sentence theme/mood of the music overall. Null if no music."),
    },
    "required": ["scenes", "music", "music_theme"],
}

# Music-only result, used for the focused retry when a combined call
# collapses the music timeline into a single block.
MUSIC_RESULT_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "music": {"type": "ARRAY", "items": MUSIC_SECTION_SCHEMA},
        "music_theme": _nullable_string("Short one-sentence theme/mood of the music overall. Null if no music."),
    },
    "required": ["music", "music_theme"],
}

PROMPT_TEMPLATE = """Describe this {kind} from a trip.

Known file facts (from file metadata, may be incomplete): {facts}

{segment_rules}
{depth_rules}

Rules:
{audio_rules}
- Describe only what you can actually see{hear_clause}.
- Put prominent on-screen text (titles, credits including names shown,
  signs, captions, lyric overlays) in screen_text only - not in visual
  and not in speech. Transcribe the main text rather than summarising
  it away. speech is spoken dialogue only, never singing or on-screen text.
- Do not invent names, places, dates, or events that are not clear.
- Use null for anything that does not apply or cannot be told."""


# --------------------------------------------------------------------------
# File discovery and ffprobe metadata
# --------------------------------------------------------------------------

def find_media_files(input_folder: Path) -> list[Path]:
    """All videos/photos under the folder, recursively, sorted by path."""
    files = []
    for path in sorted(input_folder.rglob("*")):
        if not path.is_file() or path.name.startswith("."):
            continue
        suffix = path.suffix.lower()
        if suffix in VIDEO_EXTENSIONS or suffix in PHOTO_EXTENSIONS:
            files.append(path)
    return files


def _parse_location(raw: str | None) -> dict | None:
    """Parse an ffprobe location tag like '+12.345+067.890/' into lat/lon."""
    if not raw:
        return None
    match = re.match(r"([+-]?\d+(?:\.\d+)?)([+-]?\d+(?:\.\d+)?)", raw.strip())
    if not match:
        return None
    return {"lat": float(match.group(1)), "lon": float(match.group(2))}


def probe_file(path: Path, kind: str) -> dict:
    """File details (date, location if present, length, orientation) via ffprobe."""
    ffprobe = _require_tool("ffprobe")
    result = subprocess.run(
        [ffprobe, "-v", "error", "-show_format", "-show_streams",
         "-of", "json", str(path)],
        capture_output=True, text=True, timeout=120, check=True,
    )
    data = json.loads(result.stdout)
    fmt = data.get("format", {})
    tags = {str(k).lower(): v for k, v in fmt.get("tags", {}).items()}
    streams = data.get("streams", [])
    video = next((s for s in streams if s.get("codec_type") == "video"), {})

    width, height = int(video.get("width") or 0), int(video.get("height") or 0)
    rotation = 0
    for side in video.get("side_data_list", []):
        if isinstance(side, dict) and "rotation" in side:
            rotation = int(side["rotation"])
    if not rotation and video.get("tags", {}).get("rotate"):
        try:
            rotation = int(video["tags"]["rotate"])
        except (TypeError, ValueError):
            rotation = 0
    if rotation % 180 != 0:
        width, height = height, width

    duration = None
    if kind == "video":
        raw = fmt.get("duration")
        duration = round(float(raw), 3) if raw else None

    date = tags.get("creation_time") or datetime.fromtimestamp(
        path.stat().st_mtime, tz=timezone.utc).isoformat()

    location = (
        _parse_location(tags.get("com.apple.quicktime.location.iso6701.03"))
        or _parse_location(tags.get("location"))
    )

    orientation = None
    if width and height:
        orientation = "landscape" if width >= height else "portrait"

    return {
        "date": date,
        "location": location,
        "duration_s": duration,
        "width": width or None,
        "height": height or None,
        "orientation": orientation,
        "has_audio": any(s.get("codec_type") == "audio" for s in streams),
    }


def _require_tool(name: str) -> str:
    found = _which(name)
    if not found:
        raise RuntimeError(f"{name} not found on PATH. Install ffmpeg first.")
    return found


def _which(name: str) -> str | None:
    for directory in os.environ.get("PATH", "").split(os.pathsep):
        candidate = Path(directory) / name
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    return None


# --------------------------------------------------------------------------
# Hashing and cache
# --------------------------------------------------------------------------

def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def cache_key(file_hash: str, lyrics: bool = False, depth: str = "standard") -> str:
    model = re.sub(r"[^A-Za-z0-9_.-]+", "-", CONFIG["model"])
    suffix = "_lyrics" if lyrics else ""
    return f"{file_hash}_{MODE}_{model}_{PROMPT_VERSION}_{depth}{suffix}"


def load_cached(cache_dir: Path, key: str) -> dict | None:
    path = cache_dir / f"{key}.json"
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def save_cached(cache_dir: Path, key: str, payload: dict) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    (cache_dir / f"{key}.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


# --------------------------------------------------------------------------
# Gemini
# --------------------------------------------------------------------------

def create_client():
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY environment variable is not set. "
            "Export it first: export GEMINI_API_KEY=<your key>")
    from google import genai  # imported lazily: --help etc. work without SDK
    return genai.Client(api_key=api_key)


def _media_part(client, path: Path, mime_type: str, preset: dict, is_video: bool):
    """Inline Part for small files; Files API upload for larger ones.

    Applies the depth preset's media_resolution (and video fps for videos)
    per media item, per current Gemini docs/SDK (PartMediaResolution +
    VideoMetadata on the Part). Note: with Gemini 3/4 models, low/medium
    video resolution both tokenize at 70/frame; high is 280/frame.
    """
    from google.genai import types

    resolution = types.PartMediaResolution(
        level=getattr(types.PartMediaResolutionLevel, preset["media_resolution"]))
    video_metadata = (types.VideoMetadata(fps=preset["video_fps"])
                      if is_video else None)

    if path.stat().st_size <= CONFIG["inline_limit_bytes"]:
        return types.Part(
            inline_data=types.Blob(data=path.read_bytes(), mime_type=mime_type),
            media_resolution=resolution, video_metadata=video_metadata)

    uploaded = client.files.upload(
        file=str(path), config=types.UploadFileConfig(mime_type=mime_type))
    deadline = time.monotonic() + CONFIG["upload_timeout_s"]
    while getattr(uploaded.state, "name", str(uploaded.state)) != "ACTIVE":
        if getattr(uploaded.state, "name", "") == "FAILED":
            raise RuntimeError(f"Gemini Files API processing failed for {path.name}")
        if time.monotonic() > deadline:
            raise RuntimeError(f"Timed out waiting for Gemini to process {path.name}")
        time.sleep(CONFIG["upload_poll_interval_s"])
        uploaded = client.files.get(name=uploaded.name)
    return types.Part(
        file_data=types.FileData(file_uri=uploaded.uri,
                                  mime_type=uploaded.mime_type or mime_type),
        media_resolution=resolution, video_metadata=video_metadata)


def _usage_totals(response) -> dict:
    """Input/output token counts and per-modality input cost from usage metadata."""
    usage = getattr(response, "usage_metadata", None)
    input_tokens = int(getattr(usage, "prompt_token_count", 0) or 0)
    output_tokens = int(getattr(usage, "candidates_token_count", 0) or 0)
    output_tokens += int(getattr(usage, "thoughts_token_count", 0) or 0)

    def _field(obj, name):
        return obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)

    cost = 0.0
    details = getattr(usage, "prompt_tokens_details", None) or []
    if details:
        for detail in details:
            modality = str(_field(detail, "modality") or "")
            count = int(_field(detail, "token_count") or 0)
            rate = (CONFIG["price_input_audio_per_million"] if "AUDIO" in modality.upper()
                    else CONFIG["price_input_per_million"])
            cost += count / 1_000_000 * rate
    else:
        cost = input_tokens / 1_000_000 * CONFIG["price_input_per_million"]
    cost += output_tokens / 1_000_000 * CONFIG["price_output_per_million"]
    return {"input_tokens": input_tokens, "output_tokens": output_tokens,
            "estimated_cost_usd": round(cost, 6)}


def _as_float(value) -> float | None:
    return round(float(value), 3) if isinstance(value, (int, float)) else None


def _clean_scene(raw: dict) -> dict:
    scene = {"start": _as_float(raw.get("start")), "end": _as_float(raw.get("end"))}
    for field in ("visual", "screen_text", "speech", "sounds", "people", "quality"):
        value = raw.get(field)
        scene[field] = value if isinstance(value, str) else None
    return scene


def merge_short_shots(ranges: list[tuple[float, float]],
                      min_duration: float) -> list[tuple[float, float]]:
    """Group consecutive shots until each group lasts >= min_duration.

    A trailing group shorter than min_duration merges back into the
    previous group. Shots are contiguous (PySceneDetect output), so
    merged ranges stay contiguous and cover the same span.
    """
    merged: list[tuple[float, float]] = []
    for start, end in ranges:
        if merged and merged[-1][1] - merged[-1][0] < min_duration:
            merged[-1] = (merged[-1][0], end)
        else:
            merged.append((start, end))
    if len(merged) > 1 and merged[-1][1] - merged[-1][0] < min_duration:
        merged[-2] = (merged[-2][0], merged[-1][1])
        merged.pop()
    return merged


def detect_scenes(path: Path, duration: float | None,
                  preset: dict) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    """(raw shots, merged scenes) in seconds, per the depth preset.

    Falls back to one whole-file range when detection fails or finds
    nothing, so indexing never dies on scene detection alone.
    """
    fallback = [(0.0, duration)] if duration else []
    try:
        from scenedetect import AdaptiveDetector, ContentDetector, detect

        if preset.get("detector") == "adaptive":
            detector = AdaptiveDetector(
                adaptive_threshold=preset["adaptive_threshold"],
                min_content_val=preset["min_content_val"])
        else:
            detector = ContentDetector(threshold=preset["scene_threshold"])
        raw = detect(str(path), detector, start_in_scene=True)
        ranges = []
        for start_tc, end_tc in raw:
            def _seconds(tc):
                value = getattr(tc, "seconds", None)
                return float(value) if value is not None else float(tc.get_seconds())
            start, end = _seconds(start_tc), _seconds(end_tc)
            if end > start:
                ranges.append((round(start, 3), round(end, 3)))
    except Exception as exc:
        print(f"WARNING scene detection failed for {path}: {exc}", file=sys.stderr)
        return [], fallback

    if ranges and duration:
        ranges[0] = (0.0, ranges[0][1])
        ranges[-1] = (ranges[-1][0], round(duration, 3))
    merged = merge_short_shots(ranges, preset["min_scene_duration_s"])
    merged = split_long_segments(merged, preset.get("max_segment_s"))
    return ranges, (merged or fallback)


def split_long_segments(ranges: list[tuple[float, float]],
                        max_segment_s: float | None) -> list[tuple[float, float]]:
    """Split any segment longer than max_segment_s into equal windows.

    Fallback for detailed mode: gradual transitions detectors miss must
    not leave 17-35s records claiming to be single shots.
    """
    if not max_segment_s:
        return ranges
    result = []
    for start, end in ranges:
        duration = end - start
        if duration <= max_segment_s:
            result.append((start, end))
            continue
        count = -(-int(duration * 1000) // int(max_segment_s * 1000))  # ceil
        step = duration / count
        for i in range(count):
            result.append((round(start + i * step, 3),
                           round(start + (i + 1) * step, 3)))
    return result


def normalize_scenes(raw_scenes: list, kind: str,
                     boundaries: list[tuple[float, float]]) -> list[dict]:
    """One scene per detected boundary, timestamps taken from the boundaries.

    The model is given the boundaries and asked for one record per range;
    its returned start/end are ignored in favour of the local (accurate)
    boundaries. Descriptions are matched to ranges by position. Photos
    always yield exactly one scene with null times.
    """
    cleaned = [_clean_scene(s) for s in raw_scenes if isinstance(s, dict)]

    if kind == "photo":
        scene = cleaned[0] if cleaned else _clean_scene({})
        scene.update({"start": None, "end": None, "speech": None, "sounds": None})
        return [scene]

    if not boundaries:
        raise RuntimeError("Gemini returned no usable scenes")

    scenes = []
    for index, (start, end) in enumerate(boundaries):
        scene = cleaned[index] if index < len(cleaned) else _clean_scene({})
        scene["start"], scene["end"] = round(start, 3), round(end, 3)
        scenes.append(scene)
    return scenes


def normalize_music(raw_music, duration: float | None, has_audio: bool) -> list[dict]:
    """Validate whole-file music sections: sorted, clamped, known labels."""
    if not has_audio or not isinstance(raw_music, list):
        return []
    sections = []
    for raw in raw_music:
        if not isinstance(raw, dict):
            continue
        start, end = _as_float(raw.get("start")), _as_float(raw.get("end"))
        if start is None or end is None:
            continue
        start, end = max(0.0, start), max(0.0, end)
        if duration is not None:
            start, end = min(start, duration), min(end, duration)
        if end <= start:
            continue
        section = raw.get("section")
        mood = raw.get("mood")
        sections.append({
            "start": round(start, 3),
            "end": round(end, 3),
            "section": section if section in MUSIC_SECTIONS else "other",
            "mood": mood if isinstance(mood, str) else None,
        })
    sections.sort(key=lambda s: s["start"])
    return sections


def describe_file(client, path: Path, kind: str, metadata: dict,
                  boundaries: list[tuple[float, float]] | None = None,
                  depth: str = "standard"
                  ) -> tuple[list[dict], list[dict], str | None, dict]:
    """Send one whole photo/video to Gemini.

    Returns (scenes, music_sections, music_theme, usage). Scene timestamps
    are the locally detected boundaries (videos), not the model's.

    Audio check: videos are sent as a whole file (inline <20MB, Files API
    upload above that), which includes the audio track. The December 2026
    test run on credits_out.mp4 (AAC stereo, 25.9MB, Files API path)
    returned `sounds="Instrumental music with male vocals"`, proving the
    model received and decoded audio. `has_audio` comes from ffprobe so
    silent files are never expected to yield speech/music.
    """
    from google.genai import types

    mime_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    facts = ", ".join(
        f"{key}={metadata[key]}"
        for key in ("date", "location", "orientation", "duration_s", "has_audio")
        if metadata.get(key) is not None)
    duration = metadata.get("duration_s")
    boundaries = boundaries or []
    preset = CONFIG["depths"][depth]

    if depth == "quick":
        depth_rules = ("- Depth quick: keep every description field to one "
                       "short sentence (about 20 words or fewer).")
    elif depth == "detailed":
        depth_rules = ("- Depth detailed: in visual, cover the actions, "
                       "people's expressions, camera framing (shot scale, "
                       "angle, movement) and setting. In people, note "
                       "expressions and actions. Be specific; do not pad.")
    else:
        depth_rules = "- Depth standard: describe each scene in a few sentences."

    if kind == "video":
        ranges_text = ", ".join(f"{s}-{e}" for s, e in boundaries) or "none detected"
        segment_rules = (
            f"- Shot boundaries were detected locally. Scene ranges in "
            f"seconds: {ranges_text}.\n"
            f"- Return exactly one scene record per range above, in order, "
            f"using exactly those start and end values. Do not invent, "
            f"merge, or split ranges.")
        audio_rules = (
            "- Listen to the audio track as well as watching the frames, "
            "for the whole video.\n"
            "- Report the music for the WHOLE file in the separate music "
            "list, timed by musical section (intro, verse, chorus, "
            "instrumental, bridge, outro, other) - not by scene. Give each "
            "section start/end in seconds from file start and its mood. "
            "Use an empty list when no music plays.\n"
            "- music_theme: one short sentence on the theme/mood of the "
            "music overall, or null if no music.\n"
            "- Music belongs in the music list, not in sounds. sounds "
            "covers non-music, non-speech sounds only (traffic, wind, "
            "footsteps, ...).\n"
            "- Do not guess the song title or artist. Describe mood, style "
            "and vocals only, unless the title/artist is clearly sung, "
            "spoken, or shown on screen.\n"
            "- If has_audio is False, speech and sounds are null, music "
            "is an empty list, and music_theme is null.")
    else:
        segment_rules = ("- Return exactly one scene record for this photo, "
                         "with start and end null. music is an empty list "
                         "and music_theme is null.")
        audio_rules = "- For photos, speech and sounds do not apply: use null."

    prompt = PROMPT_TEMPLATE.format(
        kind=kind,
        facts=facts or "none known",
        segment_rules=segment_rules,
        depth_rules=depth_rules,
        audio_rules=audio_rules,
        hear_clause=" and hear" if kind == "video" else "")
    media = _media_part(client, path, mime_type, preset, kind == "video")

    response = client.models.generate_content(
        model=CONFIG["model"],
        contents=[media, prompt],
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=FILE_RESULT_SCHEMA,
        ),
    )
    try:
        parsed = json.loads(response.text)
    except (TypeError, ValueError) as exc:
        raise RuntimeError(f"Gemini returned non-JSON output for {path.name}") from exc
    if not isinstance(parsed, dict):
        raise RuntimeError(f"Gemini returned unexpected output for {path.name}")

    returned = parsed.get("scenes") or []
    if kind == "video" and len(returned) != len(boundaries):
        print(f"WARNING scene count mismatch for {path.name}: expected "
              f"{len(boundaries)} (one per segment), Gemini returned "
              f"{len(returned)}", file=sys.stderr)
    scenes = normalize_scenes(returned, kind, boundaries)
    assert len(scenes) == (1 if kind == "photo" else len(boundaries)), \
        "scene count must equal segment count"
    music = normalize_music(parsed.get("music"), duration, metadata.get("has_audio", False))
    theme = parsed.get("music_theme")
    theme = theme if music and isinstance(theme, str) else None
    usage = _usage_totals(response)

    # Focused music retry: a combined call sometimes collapses the whole
    # song into one "other" block (seen in the detailed test run). When
    # that happens on a long audio file, ask again with a music-only
    # prompt and keep the retry only if it finds more sections.
    whole_file_block = (
        len(music) == 1 and duration
        and (music[0]["end"] - music[0]["start"]) >= 0.9 * duration)
    if (kind == "video" and metadata.get("has_audio") and duration
            and duration >= 30 and (not music or whole_file_block)):
        try:
            retry_music, retry_theme, retry_usage = _describe_music(
                client, path, mime_type, preset, metadata)
            usage = {k: round(usage[k] + retry_usage[k], 6) if k == "estimated_cost_usd"
                     else usage[k] + retry_usage[k] for k in usage}
            if len(retry_music) > len(music):
                print(f"WARNING music sections collapsed to "
                      f"{len(music)} block(s) for {path.name}; focused retry "
                      f"returned {len(retry_music)} sections")
                music, theme = retry_music, retry_theme
        except Exception as exc:
            print(f"WARNING music retry failed for {path.name}: {exc}",
                  file=sys.stderr)

    return scenes, music, theme, usage


def _describe_music(client, path: Path, mime_type: str, preset: dict,
                    metadata: dict) -> tuple[list[dict], str | None, dict]:
    """Music-only Gemini call: timed sections for the whole file."""
    from google.genai import types

    duration = metadata.get("duration_s")
    prompt = (
        "Music-only task. Listen to the audio track of this video for the "
        "whole file and ignore the visuals. Return the music timeline as "
        "separate timed sections, breaking at every musical change: intro, "
        "verse, chorus, instrumental, bridge, outro, or other. Give each "
        "section start/end in seconds from file start "
        f"(file duration {duration}s) and its mood. Do not return one "
        "single 'other' block for the whole song unless the music truly "
        "never changes section. Do not guess the song title or artist. "
        "music_theme: one short sentence on the overall theme/mood.")
    media = _media_part(client, path, mime_type, preset, True)
    response = client.models.generate_content(
        model=CONFIG["model"],
        contents=[media, prompt],
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=MUSIC_RESULT_SCHEMA,
        ),
    )
    parsed = json.loads(response.text)
    if not isinstance(parsed, dict):
        raise RuntimeError("music retry returned unexpected output")
    music = normalize_music(parsed.get("music"), duration, True)
    theme = parsed.get("music_theme")
    theme = theme if music and isinstance(theme, str) else None
    return music, theme, _usage_totals(response)


def build_entry(path: Path, metadata: dict, scenes: list[dict], music: list[dict],
                music_theme: str | None, lyrics: list[dict] | None,
                lyrics_source: str | None, input_folder: Path,
                depth: str = "standard") -> dict:
    """One output entry per file: scenes + whole-file music (+ lyrics)."""
    return {
        "file": str(path.relative_to(input_folder)),
        "depth": depth,
        "metadata": metadata,
        "scenes": scenes,
        "music": music,
        "music_theme": music_theme,
        "lyrics": lyrics,
        "lyrics_source": lyrics_source,
    }


_WHISPER_MODEL = None


def transcribe_lyrics(path: Path) -> tuple[list[dict], str]:
    """Extract audio and transcribe locally with faster-whisper.

    Returns (timed lines, provenance note). VAD filtering is OFF per
    CONFIG (it can drop singing). Lyrics stay local: this text is never
    sent to Gemini and never copied into scene records.
    """
    global _WHISPER_MODEL
    from faster_whisper import WhisperModel

    ffmpeg = _require_tool("ffmpeg")
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        wav_path = Path(tmp) / "audio.wav"
        subprocess.run(
            [ffmpeg, "-y", "-v", "error", "-i", str(path),
             "-vn", "-ac", "1", "-ar", "16000", str(wav_path)],
            capture_output=True, text=True, timeout=600, check=True)

        if _WHISPER_MODEL is None:
            _WHISPER_MODEL = WhisperModel(CONFIG["whisper_model"],
                                          device="auto", compute_type="int8")
        segments, info = _WHISPER_MODEL.transcribe(
            str(wav_path), beam_size=5,
            vad_filter=CONFIG["whisper_vad_filter"])
        lines = [
            {"start": round(segment.start, 3), "end": round(segment.end, 3),
             "text": segment.text.strip()}
            for segment in segments if segment.text.strip()
        ]

    source = (f"faster-whisper ({CONFIG['whisper_model']}), machine-generated, "
              f"possibly inaccurate; VAD filter off; language={info.language}")
    return lines, source


# --------------------------------------------------------------------------
# Main pipeline (default mode)
# --------------------------------------------------------------------------

def index_folder(input_folder: Path, output_path: Path, client=None,
                 lyrics: bool = False, depth: str = "standard") -> dict:
    """Index every media file. One failing file is logged, never fatal."""
    started = time.monotonic()
    files = find_media_files(input_folder)
    cache_dir = output_path.parent / ".media_index_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    entries: list[dict] = []
    errors: list[str] = []
    totals = {"input_tokens": 0, "output_tokens": 0, "estimated_cost_usd": 0.0}
    cached_count = 0
    scene_count = 0

    if files and client is None:
        client = create_client()  # raises if GEMINI_API_KEY missing

    for path in files:
        kind = "video" if path.suffix.lower() in VIDEO_EXTENSIONS else "photo"
        try:
            digest = file_sha256(path)
            key = cache_key(digest, lyrics, depth)
            cached = load_cached(cache_dir, key)
            if cached is not None:
                entry = cached["entry"]
                entries.append(entry)
                scene_count += len(entry.get("scenes", []))
                cached_count += 1
                print(f"cache hit: {path.name} ({len(entry.get('scenes', []))} scene(s))")
                continue

            metadata = probe_file(path, kind)
            preset = CONFIG["depths"][depth]
            if kind == "video":
                raw_shots, boundaries = detect_scenes(
                    path, metadata.get("duration_s"), preset)
                det_label = (f"adaptive {preset.get('adaptive_threshold')}/"
                             f"{preset.get('min_content_val')}"
                             if preset.get("detector") == "adaptive"
                             else f"threshold {preset['scene_threshold']}")
                print(f"shots {path.name}: {len(raw_shots)} detected "
                      f"({det_label}) {raw_shots} "
                      f"-> merged (min {preset['min_scene_duration_s']}s"
                      f"{f', split >{preset['max_segment_s']}s' if preset.get('max_segment_s') else ''}): "
                      f"{len(boundaries)} {boundaries}")
            else:
                boundaries = []
            scenes, music, theme, usage = describe_file(
                client, path, kind, metadata, boundaries, depth)

            # Lyrics are transcribed locally and kept out of the Gemini
            # call and out of scene records. Failure here logs a warning
            # only; the file entry is still written with lyrics=null.
            lyric_lines, lyric_source = None, None
            if lyrics and kind == "video" and metadata.get("has_audio"):
                try:
                    lyric_lines, lyric_source = transcribe_lyrics(path)
                except Exception as exc:
                    print(f"WARNING lyrics failed for {path}: {exc}", file=sys.stderr)

            entry = build_entry(path, metadata, scenes, music, theme,
                                lyric_lines, lyric_source, input_folder, depth)
            save_cached(cache_dir, key, {"entry": entry, "usage": usage})
            entries.append(entry)
            scene_count += len(scenes)
            for field in totals:
                totals[field] += usage[field]
            print(f"indexed: {path.relative_to(input_folder)} "
                  f"({len(scenes)} scene(s), {len(music)} music section(s))")
        except Exception as exc:  # one file fails -> log and continue
            message = f"ERROR {path}: {exc}"
            errors.append(message)
            print(message, file=sys.stderr)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(entries, ensure_ascii=False, indent=2), encoding="utf-8")

    elapsed = time.monotonic() - started
    summary = {
        "files_found": len(files),
        "records_written": len(entries),
        "scenes_written": scene_count,
        "cached": cached_count,
        "failed": len(errors),
        "errors": errors,
        "input_tokens": totals["input_tokens"],
        "output_tokens": totals["output_tokens"],
        "estimated_cost_usd": round(totals["estimated_cost_usd"], 6),
        "elapsed_s": round(elapsed, 1),
        "model": CONFIG["model"],
        "mode": MODE,
        "depth": depth,
        "lyrics": lyrics,
    }
    print("\n--- Summary ---")
    print(f"Model: {CONFIG['model']}  Mode: {MODE}  Depth: {depth}")
    print(f"Files found: {len(files)}  Entries written: {len(entries)}  "
          f"Scenes: {scene_count}  Cached: {cached_count}  Failed: {len(errors)}")
    for message in errors:
        print(message)
    print(f"Input tokens: {totals['input_tokens']}")
    print(f"Output tokens: {totals['output_tokens']}")
    print(f"Estimated cost: ${totals['estimated_cost_usd']:.4f} USD "
          f"(paid-tier list prices from CONFIG)")
    print(f"Time taken: {elapsed:.1f}s")
    print(f"Records: {output_path}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Index trip videos/photos into scene records with Gemini.")
    parser.add_argument("input_folder", help="Folder containing trip videos and photos")
    parser.add_argument("--out", required=True, help="Output records.json path")
    parser.add_argument("--depth", choices=["quick", "standard", "detailed"],
                        default="standard",
                        help="quick: longer merged scenes, short text, low "
                             "resolution. standard: per-scene records (default). "
                             "detailed: per-shot records, high resolution, "
                             "2fps, actions/expressions/framing/setting.")
    parser.add_argument("--lyrics", action="store_true",
                        help="Also transcribe sung/spoken words locally with "
                             "faster-whisper (VAD off). Lyrics are saved per "
                             "file, machine-generated, never sent to Gemini.")
    parser.add_argument("--prefilter", action="store_true",
                        help="Scene-split + local prefilter mode (added after "
                             "default mode review; not yet implemented)")
    args = parser.parse_args()

    if args.prefilter:
        parser.exit(2, "--prefilter mode is not implemented yet. "
                       "Default mode comes first; prefilter is added after review.\n")

    input_folder = Path(args.input_folder)
    if not input_folder.is_dir():
        parser.exit(2, f"Error: input folder not found: {input_folder}\n")

    try:
        index_folder(input_folder, Path(args.out), lyrics=args.lyrics,
                     depth=args.depth)
    except RuntimeError as exc:
        parser.exit(2, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
