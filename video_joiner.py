"""Join two MP4 clips with ffmpeg: second clip plays after the first.

Usage as a library:
    from video_joiner import join_videos

    joined_path = join_videos("part1.mp4", "part2.mp4")
    # -> Path("part1_joined_part2.mp4")

Usage as a CLI:
    python video_joiner.py part1.mp4 part2.mp4 [output.mp4]
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path


def _probe_streams(ffprobe: str, video_path: Path) -> list[dict]:
    """Return ffprobe stream entries for a file, or [] if probing fails."""
    try:
        result = subprocess.run(
            [
                ffprobe, "-v", "error",
                "-show_entries", "stream=codec_type,codec_name,width,height,"
                                 "pix_fmt,avg_frame_rate,sample_rate,channels",
                "-of", "json", str(video_path),
            ],
            capture_output=True, text=True, timeout=30, check=True,
        )
        return json.loads(result.stdout).get("streams", [])
    except (subprocess.SubprocessError, ValueError, TypeError):
        return []


def _stream(streams: list[dict], codec_type: str) -> dict | None:
    return next((s for s in streams if s.get("codec_type") == codec_type), None)


def _compatible(first: list[dict], second: list[dict]) -> bool:
    """True if both clips share video/audio parameters for stream-copy concat."""
    if not first or not second:
        return False
    v1, v2 = _stream(first, "video"), _stream(second, "video")
    if v1 is None or v2 is None:
        return False
    video_keys = ("codec_name", "width", "height", "pix_fmt", "avg_frame_rate")
    if any(v1.get(k) != v2.get(k) for k in video_keys):
        return False
    a1, a2 = _stream(first, "audio"), _stream(second, "audio")
    if (a1 is None) != (a2 is None):
        return False
    if a1 is not None:
        audio_keys = ("codec_name", "sample_rate", "channels")
        if any(a1.get(k) != a2.get(k) for k in audio_keys):
            return False
    return True


def _run(command: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(command, capture_output=True, text=True)


def _fail(result: subprocess.CompletedProcess, action: str) -> RuntimeError:
    tail = "\n".join(result.stderr.strip().splitlines()[-5:])
    return RuntimeError(f"ffmpeg failed to {action}:\n{tail}")


def _join_copy(ffmpeg: str, first: Path, second: Path, output: Path) -> None:
    """Fast lossless join via the concat demuxer. Clips must be compatible."""
    with tempfile.NamedTemporaryFile(
        "w", suffix=".txt", delete=False, encoding="utf-8"
    ) as handle:
        handle.write(f"file '{first.resolve().as_posix()}'\n")
        handle.write(f"file '{second.resolve().as_posix()}'\n")
        list_file = handle.name

    try:
        result = _run([
            ffmpeg, "-y",
            "-f", "concat", "-safe", "0",
            "-i", list_file,
            "-c", "copy",
            "-movflags", "+faststart",
            str(output),
        ])
    finally:
        Path(list_file).unlink(missing_ok=True)

    if result.returncode != 0:
        raise _fail(result, "join clips")


def _join_reencode(
    ffmpeg: str,
    first: Path,
    second: Path,
    output: Path,
    first_streams: list[dict],
    second_streams: list[dict],
) -> None:
    """Join by normalising both clips to the first clip's format, then concat."""
    video = _stream(first_streams, "video") or {}
    width = int(video.get("width") or 1920)
    height = int(video.get("height") or 1080)
    fps_raw = str(video.get("avg_frame_rate") or "30/1")
    try:
        num, den = fps_raw.split("/")
        fps = float(num) / float(den) if float(den) else 30.0
    except (ValueError, ZeroDivisionError):
        fps = 30.0
    if fps <= 0:
        fps = 30.0

    has_audio = (
        _stream(first_streams, "audio") is not None
        and _stream(second_streams, "audio") is not None
    )

    # Even dimensions: libx264 with yuv420p requires them.
    width -= width % 2
    height -= height % 2

    video_chain = (
        f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
        f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,"
        f"fps={fps:.3f},setsar=1,format=yuv420p"
    )

    if has_audio:
        audio_chain = "aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo"
        filter_complex = (
            f"[0:v]{video_chain}[v0];[1:v]{video_chain}[v1];"
            f"[0:a]{audio_chain}[a0];[1:a]{audio_chain}[a1];"
            "[v0][a0][v1][a1]concat=n=2:v=1:a=1[v][a]"
        )
        map_args = ["-map", "[v]", "-map", "[a]",
                    "-c:v", "libx264", "-preset", "medium", "-crf", "18",
                    "-c:a", "aac", "-b:a", "192k"]
    else:
        filter_complex = (
            f"[0:v]{video_chain}[v0];[1:v]{video_chain}[v1];"
            "[v0][v1]concat=n=2:v=0:a=0[v]"
        )
        map_args = ["-map", "[v]",
                    "-c:v", "libx264", "-preset", "medium", "-crf", "18"]

    result = _run([
        ffmpeg, "-y",
        "-i", str(first),
        "-i", str(second),
        "-filter_complex", filter_complex,
        *map_args,
        "-movflags", "+faststart",
        str(output),
    ])
    if result.returncode != 0:
        raise _fail(result, "join clips")


def join_videos(
    first_path: str | Path,
    second_path: str | Path,
    output_path: str | Path | None = None,
) -> Path:
    """Join two MP4 clips (second after first) and return the output path.

    If `output_path` is omitted, the joined file is saved next to the first
    clip as "<first_stem>_joined_<second_stem>.mp4".

    Compatible clips are joined losslessly by stream copy. Clips with
    differing codec, resolution, frame rate, or audio format are normalised
    to the first clip's format and re-encoded.
    """
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg not found on PATH. Install ffmpeg first.")

    first = Path(first_path)
    second = Path(second_path)
    for source in (first, second):
        if not source.is_file():
            raise FileNotFoundError(f"Video file not found: {source}")
        if source.suffix.lower() != ".mp4":
            raise ValueError(f"Only .mp4 files are currently supported: {source}")

    if output_path is None:
        output = first.with_name(f"{first.stem}_joined_{second.stem}.mp4")
    else:
        output = Path(output_path)
        if output.suffix.lower() != ".mp4":
            raise ValueError(f"Output must be an .mp4 file: {output}")
        if output.parent and not output.parent.exists():
            raise FileNotFoundError(f"Output directory not found: {output.parent}")

    if output.resolve() in (first.resolve(), second.resolve()):
        raise ValueError("Output path must differ from both input files.")

    ffprobe = shutil.which("ffprobe")
    first_streams = _probe_streams(ffprobe, first) if ffprobe else []
    second_streams = _probe_streams(ffprobe, second) if ffprobe else []

    if _compatible(first_streams, second_streams):
        try:
            _join_copy(ffmpeg, first, second, output)
            return output
        except RuntimeError:
            output.unlink(missing_ok=True)  # partial file from failed copy
            # fall through to re-encode

    _join_reencode(ffmpeg, first, second, output, first_streams, second_streams)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Join two MP4 clips with ffmpeg (second after first)."
    )
    parser.add_argument("first_path", help="Path to the first .mp4 file")
    parser.add_argument("second_path", help="Path to the second .mp4 file (plays after the first)")
    parser.add_argument("output_path", nargs="?", help="Optional output .mp4 path")
    args = parser.parse_args()

    try:
        joined = join_videos(args.first_path, args.second_path, args.output_path)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"Error: {exc}\n")

    print(joined)


if __name__ == "__main__":
    main()
