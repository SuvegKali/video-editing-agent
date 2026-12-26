"""Trim an MP4 clip with ffmpeg.

Usage as a library:
    from video_trimmer import trim_video

    clip_path = trim_video("input.mp4", "00:00:10", "00:00:25")
    # -> Path("input_clip_000010-000025.mp4")

Usage as a CLI:
    python video_trimmer.py input.mp4 00:00:10 00:00:25 [output.mp4]
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
from pathlib import Path


def parse_time(value: float | int | str) -> float:
    """Convert a time value to seconds.

    Accepts:
        - seconds as a number: 90, 90.5
        - seconds as a string: "90", "90.5"
        - "MM:SS" or "HH:MM:SS" (hours/minutes may be 1-2 digits,
          fractional seconds allowed): "01:30", "00:01:30.5"
    """
    if isinstance(value, (int, float)):
        seconds = float(value)
    elif isinstance(value, str):
        text = value.strip()
        if not text:
            raise ValueError("Time string is empty.")
        if ":" not in text:
            try:
                seconds = float(text)
            except ValueError:
                raise ValueError(f"Invalid time value: {value!r}") from None
        else:
            parts = text.split(":")
            if len(parts) not in (2, 3) or any(p == "" for p in parts):
                raise ValueError(f"Invalid time value: {value!r}")
            try:
                numbers = [float(p) for p in parts]
            except ValueError:
                raise ValueError(f"Invalid time value: {value!r}") from None
            if len(numbers) == 2:
                hours, (minutes, sec) = 0.0, numbers
            else:
                hours, minutes, sec = numbers
            if minutes >= 60 or sec >= 60:
                raise ValueError(f"Invalid time value: {value!r}")
            seconds = hours * 3600 + minutes * 60 + sec
    else:
        raise TypeError(f"Unsupported time type: {type(value).__name__}")

    if seconds < 0:
        raise ValueError(f"Time must not be negative: {value!r}")
    return seconds


def _get_duration(video_path: Path) -> float | None:
    """Return video duration in seconds via ffprobe, or None if unavailable."""
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return None
    try:
        result = subprocess.run(
            [
                ffprobe, "-v", "error",
                "-show_entries", "format=duration",
                "-of", "json", str(video_path),
            ],
            capture_output=True, text=True, timeout=30, check=True,
        )
        return float(json.loads(result.stdout)["format"]["duration"])
    except (subprocess.SubprocessError, KeyError, ValueError, TypeError):
        return None


def _format_timestamp(seconds: float) -> str:
    """Format seconds as HHMMSS for use in a filename."""
    total = int(seconds)
    hours, rem = divmod(total, 3600)
    minutes, sec = divmod(rem, 60)
    return f"{hours:02d}{minutes:02d}{sec:02d}"


def trim_video(
    video_path: str | Path,
    start_time: float | int | str,
    end_time: float | int | str,
    output_path: str | Path | None = None,
) -> Path:
    """Trim `video_path` from `start_time` to `end_time` and return the clip path.

    Times may be seconds (number or numeric string) or "MM:SS" / "HH:MM:SS".
    If `output_path` is omitted, the clip is saved next to the input as
    "<stem>_clip_<start>-<end>.mp4".

    The cut is frame-accurate: input seeking (`-ss` before `-i`) plus
    re-encoding to H.264/AAC.
    """
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg not found on PATH. Install ffmpeg first.")

    source = Path(video_path)
    if not source.is_file():
        raise FileNotFoundError(f"Video file not found: {source}")
    if source.suffix.lower() != ".mp4":
        raise ValueError(f"Only .mp4 files are currently supported: {source}")

    start = parse_time(start_time)
    end = parse_time(end_time)
    if end <= start:
        raise ValueError(f"End time ({end}s) must be after start time ({start}s).")

    duration = _get_duration(source)
    if duration is not None and start >= duration:
        raise ValueError(
            f"Start time ({start}s) is beyond the video duration ({duration:.2f}s)."
        )
    if duration is not None and end > duration:
        raise ValueError(
            f"End time ({end}s) exceeds the video duration ({duration:.2f}s)."
        )

    if output_path is None:
        output = source.with_name(
            f"{source.stem}_clip_"
            f"{_format_timestamp(start)}-{_format_timestamp(end)}{source.suffix}"
        )
    else:
        output = Path(output_path)
        if output.suffix.lower() != ".mp4":
            raise ValueError(f"Output must be an .mp4 file: {output}")
        if output.parent and not output.parent.exists():
            raise FileNotFoundError(f"Output directory not found: {output.parent}")

    command = [
        ffmpeg, "-y",
        "-ss", f"{start:.3f}",          # fast seek before decoding
        "-i", str(source),
        "-t", f"{end - start:.3f}",     # clip length
        "-c:v", "libx264",
        "-preset", "medium",
        "-crf", "18",
        "-c:a", "aac",
        "-b:a", "192k",
        "-movflags", "+faststart",
        str(output),
    ]

    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        tail = "\n".join(result.stderr.strip().splitlines()[-5:])
        raise RuntimeError(f"ffmpeg failed to trim video:\n{tail}")

    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="Trim an MP4 video clip with ffmpeg.")
    parser.add_argument("video_path", help="Path to the input .mp4 file")
    parser.add_argument(
        "start_time",
        help='Clip start time: seconds (e.g. 90) or "MM:SS" / "HH:MM:SS"',
    )
    parser.add_argument(
        "end_time",
        help='Clip end time: seconds (e.g. 120) or "MM:SS" / "HH:MM:SS"',
    )
    parser.add_argument("output_path", nargs="?", help="Optional output .mp4 path")
    args = parser.parse_args()

    try:
        clip = trim_video(args.video_path, args.start_time, args.end_time, args.output_path)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"Error: {exc}\n")

    print(clip)


if __name__ == "__main__":
    main()
