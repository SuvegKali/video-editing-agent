# index_media.py — trip media indexer

Turns a folder of trip videos and photos into short scene-by-scene records
(JSON) using ffprobe metadata + Gemini descriptions. No website, no video
editing, originals are never modified.

## Setup

```bash
pip install -r requirements.txt
brew install ffmpeg   # provides ffmpeg + ffprobe; check: ffprobe -version
export GEMINI_API_KEY=<your key>
```

## Usage

```bash
python index_media.py <input_folder> --out records.json
```

## Modes

- **Default (implemented):** shot boundaries are detected locally with
  PySceneDetect (very short shots merged), those timestamps are given to
  Gemini, and the whole video/photo (audio included) is sent for
  descriptions. One video returns one scene record per detected scene —
  boundaries come from PySceneDetect, not the model. Photos return exactly
  one scene with `start`/`end` = `null`. Files over 20 MB go via the
  Gemini Files API.
- **Depth (`--depth quick|standard|detailed`, default `standard`):**
  presets live in `CONFIG["depths"]` (detector + threshold, minimum scene
  duration, Gemini media resolution + video fps). `quick` merges shots into
  longer scenes with short descriptions at low resolution; `standard` is
  one record per scene of a few seconds; `detailed` uses AdaptiveDetector
  (tuned in config) for one record per shot at high resolution / 2fps,
  describing actions, expressions, camera framing and setting, with any
  segment still longer than `max_segment_s` (6s) split into smaller
  windows as a fallback. Each run
  prints the detected shots, the merged ranges, and token/cost totals for
  that level. Scene counts are checked: exactly one record per segment.
- **Lyrics (`--lyrics`, optional):** audio is extracted and transcribed
  locally with faster-whisper (VAD filter off, as it can drop singing).
  Timed lines are saved per file, marked machine-generated/possibly
  inaccurate. Lyrics text is never sent to Gemini and never appears inside
  scene records.
- **Prefilter (`--prefilter`):** planned, not yet implemented. Scenes via
  PySceneDetect, blur/duplicate skips via OpenCV/ImageHash (every skip
  logged with reason), local speech via faster-whisper. Added after
  default mode is reviewed.

## Record format

One entry per file; `records.json` is a list of entries:

```json
{
  "file": "beach/clip01.mp4",
  "metadata": {"date": "...", "location": {"lat": 0.0, "lon": 0.0},
               "duration_s": 42.5, "width": 1920, "height": 1080,
               "orientation": "landscape", "has_audio": true},
  "scenes": [
    {"start": 0.0, "end": 42.5,
     "visual": "...", "screen_text": "titles/signs seen on screen",
     "speech": null, "sounds": "...",
     "people": "...", "quality": "..."}
  ],
  "music": [
    {"start": 0.0, "end": 12.0, "section": "intro", "mood": "upbeat"},
    {"start": 12.0, "end": 42.5, "section": "verse", "mood": "male vocals"}
  ],
  "music_theme": "One short sentence on the music's overall theme/mood.",
  "lyrics": [{"start": 12.0, "end": 15.5, "text": "..."}],
  "lyrics_source": "faster-whisper (small), machine-generated, possibly inaccurate"
}
```

`music` is timed by musical section for the whole file (separate from
scenes); empty when no music. If a combined call collapses music into one
whole-file block on a long audio file, a focused music-only retry runs
automatically and its sections are kept when it finds more. The model is
told to listen to the audio, keep songs out of `sounds`, and never guess
a song title/artist. `screen_text` holds on-screen text only; `speech`
is spoken dialogue only (never singing or on-screen text).
`lyrics` is `null` unless `--lyrics` was passed. Any description field is
`null` when it does not apply or cannot be told — the model is instructed
not to guess. `metadata.location` is `null` when the file has no
location tag.

## Cache, failures, cost

- Results cache in `.media_index_cache/` next to the output file, keyed by
  file SHA-256 + mode + model + prompt version. Reruns reuse cache — no
  second charge.
- One failing file is logged (`ERROR <path>: ...`) and skipped; the run
  continues and failures are listed in the final summary.
- The summary prints input/output tokens, estimated cost (prices in the
  `CONFIG` section at the top of `index_media.py`), and elapsed time.
  Free-tier usage costs $0 — the estimate uses paid-tier list prices.
