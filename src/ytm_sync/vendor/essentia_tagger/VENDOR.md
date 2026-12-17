# Vendored Essentia Music Tagger (CPU path)

This directory contains verbatim files from
<https://github.com/zigzag1001/opus_Essentia-to-Metadata> (the Opus-supporting
fork of `WB2024/Essentia-to-Metadata`):

- `tag_music.py` — from commit `a49437f512b34ee9edbf7ae0d3d30d46b1ac59e0`
  ("Handle opus analysis via temp wav conversion", merged in PR #1)
- `download_models.sh` — downloads the Essentia Discogs-400 genre and
  MTG-Jamendo mood models into `~/essentia_models`
- `LICENSE` — MIT license (Copyright (c) 2026 WB2024)

Why `a49437f` rather than the fork's current `main` (`ff03317`)?  `ff03317`
reverts the Opus temp-WAV analysis commit.  Essentia's CPU `MonoLoader` in
`essentia-tensorflow` cannot decode Ogg Opus directly (verified in the built
image: `AudioLoader: Unsupported codec!`), so with `ff03317` every `.opus`
file fails analysis.  `a49437f` is the fork's own Opus-support implementation:
for `.opus` inputs it converts to a temporary 16 kHz mono WAV with `ffmpeg`
for analysis, then writes the tags back to the Opus file.  ytm-sync installs
`ffmpeg` in the image and calls this vendored copy explicitly, so upstream
changes/reverts cannot break Opus tagging.  No source changes were made to
the vendored files.

ytm-sync invokes `tag_music.py` as a subprocess in single-file CPU mode for
each newly encoded track before it is published. The root `Dockerfile` installs
`essentia-tensorflow==2.1b6.dev1389` (CPU wheel, Python 3.12) and downloads
the models into `/app/essentia_models`. The tagger is not imported into the
ytm-sync process.
