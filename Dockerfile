# ytm-sync — YouTube Music -> self-hosted library synchronizer (rewrite)
# Build:  docker compose build ytm-sync
# Run:    docker compose run --rm ytm-sync sync
#         docker compose run --rm ytm-sync control
# ---------------------------------------------------------------------------

FROM python:3.12-slim

# ---------------------------------------------------------------------------
# System dependencies
#   ffmpeg     — audio extraction / Opus transcode
#   rsgain     — ReplayGain tagging
#   curl/unzip — used to install Deno (JS runtime for yt-dlp EJS challenges)
#   ca-certificates — HTTPS requests
# ---------------------------------------------------------------------------
RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg \
        curl \
        unzip \
        rsgain \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# ---------------------------------------------------------------------------
# Deno (recommended JS runtime for yt-dlp EJS challenge solving). Installed to
# /usr/local/bin/deno so it is on PATH for all users.
# ---------------------------------------------------------------------------
RUN curl -fsSL https://deno.land/install.sh | DENO_INSTALL=/usr/local sh

# ---------------------------------------------------------------------------
# Worker user (UID/GID 1000:1000) matching the mounted library ownership.
# ---------------------------------------------------------------------------
RUN groupadd --gid 1000 ytm \
    && useradd --uid 1000 --gid 1000 --create-home --home-dir /home/ytm --shell /usr/sbin/nologin ytm

# Working SQLite state + advisory locks live on a local directory.  Compose
# bind-mounts the host project's ./state directory here; the cold copy of each
# DB is written inside the library root.  Keeping the active DB off the music
# mount avoids SQLite WAL/locking failures on SMB/NFS/mergerfs/FUSE storage.
# Pre-create the path owned by the worker for standalone `docker run` use.
RUN install -d -o ytm -g ytm -m 0750 /var/lib/ytm-sync

# ---------------------------------------------------------------------------
# Application + Python dependencies (declared in pyproject.toml)
# ---------------------------------------------------------------------------
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir .

# The compose files mount ./src over /app/src so deployed code is the checkout;
# PYTHONPATH makes the mounted source take precedence over the image copy.
ENV PYTHONPATH=/app/src \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOME=/home/ytm \
    YTM_SYNC_STATE_DIR=/var/lib/ytm-sync

# ---------------------------------------------------------------------------
# Runtime
# ---------------------------------------------------------------------------
VOLUME ["/music", "/var/lib/ytm-sync"]
USER 1000:1000

# The console script is the entrypoint so a single Compose service can be run
# with different subcommands:
#   docker compose run --rm ytm-sync sync
#   docker compose run --rm ytm-sync control
#   docker compose run --rm ytm-sync sync --full-replaygain
ENTRYPOINT ["ytm-sync"]
CMD ["sync"]
