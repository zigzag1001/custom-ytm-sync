# Vendored Essentia Music Tagger (CPU path)

This directory contains verbatim files from
<https://github.com/zigzag1001/opus_Essentia-to-Metadata> (the Opus-supporting
fork of `WB2024/Essentia-to-Metadata`):

- `tag_music.py` — from branch `origin/copilot/create-wav-for-analysis`,
  commit `d1749f4f7b979e216bbd51be08bd8e03e53b4384`
  ("Add temporary WAV conversion for Opus analysis", 2026-09-18)
- `download_models.sh` — downloads the Essentia Discogs-400 genre and
  MTG-Jamendo mood models into `~/essentia_models`
- `LICENSE` — MIT license (Copyright (c) 2026 WB2024)

Why this branch rather than `main`?  The fork's `main` (`ff03317`) reverts the
earlier merged Opus temp-WAV analysis commit (`a49437f`, PR #1).  Essentia's
CPU `MonoLoader` in `essentia-tensorflow` cannot decode Ogg Opus directly
(verified in the built image: `AudioLoader: Unsupported codec!`), so with
`ff03317` every `.opus` file fails analysis.  The actual, newer temp-WAV
conversion lives on `origin/copilot/create-wav-for-analysis` (`d1749f4`):
`_load_audio_for_analysis()` converts `.opus` to a temporary 16 kHz mono
`pcm_s16le` WAV with `ffmpeg` (`-vn -ac 1 -ar 16000 -c:a pcm_s16le`) for
analysis, deletes the temp file in a `finally`, and the existing tag writer
writes `GENRE`/`MOOD`/`ESSENTIA_*` back to the Opus file.  ytm-sync vendors
that branch's `tag_music.py` verbatim; no source changes were made.

`ffmpeg` is required at runtime for the conversion and must be on `PATH`.
The ytm-sync Docker image already installs `ffmpeg` (for Opus encoding); note
that the fork branch's own `Dockerfile` does not add an `ffmpeg` package, so
if you build the tagger's standalone CPU/GPU containers from that branch, add
`ffmpeg` to their apt dependencies.  ytm-sync's model downloader and LICENSE
are from the fork (unchanged on that branch).

ytm-sync invokes `tag_music.py` as a subprocess in single-file CPU mode for
each newly encoded track before it is published. The root `Dockerfile` installs
`essentia-tensorflow==2.1b6.dev1389` (CPU wheel, Python 3.12) and downloads
the models into `/app/essentia_models`. The tagger is not imported into the
ytm-sync process.
