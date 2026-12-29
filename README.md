# Video Editing Agent — Prototype

> **This is an early prototype.** It contains the first standalone tools,
> built one at a time to prove each piece works before connecting them.
> There is more on the way: a tool registry, a timeline editor, rendering,
> and an AI agent that drives all of it are already in development on a
> separate branch and will land here next.

A Python project that edits video with FFmpeg and understands your media
with Google Gemini — folder by folder, scene by scene.

## What's in this prototype

| Script | What it does |
|---|---|
| `video_trimmer.py` | Frame-accurate MP4 trimming (re-encodes to H.264/AAC). |
| `video_joiner.py` | Joins two clips (second after first). Lossless stream-copy when clips match; automatic normalisation/re-encode when they don't. |
| `index_media.py` | Indexes a folder of trip videos/photos into short scene-by-scene JSON records using Gemini, with PySceneDetect shot boundaries, timed music sections, and optional local speech transcription. |

### Media indexing highlights

- **Depth levels** (`--depth`): `quick` (long merged scenes, short text),
  `standard` (one record per scene), `detailed` (one record per shot,
  high resolution/2 fps, actions, expressions, camera framing, setting).
- **Music, separately**: timed sections (intro/verse/chorus/instrumental…)
  for the whole file, with mood and a one-line theme. Song names are never
  guessed.
- **On-screen text** goes in its own `screen_text` field; `speech` is
  spoken dialogue only.
- **`--lyrics`**: faster-whisper transcribes singing locally (voice-activity
  filtering off — it drops singing), marked machine-generated. Lyrics are
  never sent to Gemini.
- Results are **cached by file hash**, so reruns don't pay twice, and every
  run reports tokens and estimated cost.

## Quick start

Requirements: Python 3.10+, FFmpeg + ffprobe on `PATH`
(`brew install ffmpeg` on macOS), and a Gemini API key.

```bash
pip install -r requirements.txt
export GEMINI_API_KEY=<your key>
```

### Trim

```bash
python video_trimmer.py media/clip.mp4 00:00:10 00:00:25
# -> media/clip_clip_000010-000025.mp4
```

Times accept seconds (`90`, `90.5`) or `"MM:SS"` / `"HH:MM:SS"`.

### Join

```bash
python video_joiner.py part1.mp4 part2.mp4
# -> part1_joined_part2.mp4   (part2 plays after part1)
```

### Index a folder

```bash
python index_media.py /path/to/trip-media --out records.json
python index_media.py /path/to/trip-media --out records.json --depth detailed --lyrics
```

Output is one entry per file with scene records, a whole-file music list
and (with `--lyrics`) timed lyric lines:

```json
{
  "file": "beach/clip01.mp4",
  "scenes": [
    {"start": 0.0, "end": 12.4, "visual": "...", "screen_text": "...",
     "speech": null, "sounds": "...", "people": "...", "quality": "..."}
  ],
  "music": [
    {"start": 0.0, "end": 8.0, "section": "intro", "mood": "upbeat"}
  ],
  "music_theme": "One short sentence on the music's overall theme.",
  "lyrics": [{"start": 8.0, "end": 11.5, "text": "..."}]
}
```

Any field is `null` when it doesn't apply or can't be told — the model is
instructed not to guess.

Originals are never modified, and one bad file never stops a run.

## Known limitations (prototype)

- Trim/join target MP4/MOV-family files; other containers may need conversion.
- No timeline, rendering pipeline, or agent yet — coming next (see above).
- Indexing costs Gemini tokens per file (cached afterwards); the final
  summary of each run shows usage and estimated cost.

## License

All rights reserved. This prototype is shared for demonstration; feel free
to look around, but please don't redistribute without asking.
