"""Deployment-shape assertions for the single-Compose-file consolidation.

Static, offline checks on the committed deployment artifacts:

* exactly one ``docker-compose.yml`` defining both ``bgutil-provider`` and the
  single ``ytm-sync`` worker service (no per-job cron overlays remain);
* the worker uses ``restart: "no"``, the shared env file, source/.env/music
  volume mounts, ``depends_on`` the provider, the external ``caddy_network``
  and UID/GID ``1000:1000``;
* ``forcron.sh`` is the only host-cron helper: it defaults to ``sync``, accepts
  only ``sync`` or ``control`` (usage error otherwise) and passes the chosen
  subcommand to the same Compose file/service; and
* README / Dockerfile / env example describe the same one-file workflow and do
  not reference the deleted cron compose overlays or ``forcron_2.sh``.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest


def _read(repo_root: Path, name: str) -> str:
    return (repo_root / name).read_text(encoding="utf-8")


def _load_compose(repo_root: Path) -> dict:
    yaml = pytest.importorskip("yaml")
    data = yaml.safe_load(_read(repo_root, "docker-compose.yml"))
    assert isinstance(data, dict)
    return data


def _service_networks(service: dict) -> set[str]:
    raw = service.get("networks", [])
    if isinstance(raw, dict):
        return set(raw)
    return set(raw or [])


def _depends_on_names(service: dict) -> set[str]:
    raw = service.get("depends_on", [])
    if isinstance(raw, dict):
        return set(raw)
    return set(raw or [])


# ---------------------------------------------------------------------------
# Compose
# ---------------------------------------------------------------------------


def test_one_compose_file_defines_provider_and_single_worker(repo_root: Path) -> None:
    # The per-job cron compose overlays were removed; only one compose file remains.
    assert (repo_root / "docker-compose.yml").is_file()
    for removed in ("docker-compose.cron.yml", "docker-compose.cron_2.yml", "forcron_2.sh"):
        assert not (repo_root / removed).exists(), f"{removed} should have been removed"
    compose_files = sorted(p.name for p in repo_root.glob("docker-compose*.y*ml"))
    assert compose_files == ["docker-compose.yml"]

    data = _load_compose(repo_root)
    services = data.get("services", {})
    assert isinstance(services, dict)
    assert list(services) == ["bgutil-provider", "ytm-sync"]

    # ---- long-running bgutil PO-token provider --------------------------------
    provider = services["bgutil-provider"]
    assert "bgutil-ytdlp-pot-provider" in str(provider.get("image", ""))
    assert provider.get("restart") == "unless-stopped"
    assert "caddy_network" in _service_networks(provider)
    assert "volumes" not in provider  # provider is stateless; only the worker mounts music

    # ---- single ytm-sync worker service used by both cron jobs ----------------
    worker = services["ytm-sync"]
    assert worker.get("restart") == "no"  # one-shot `docker compose run --rm` worker
    assert worker.get("user") == "1000:1000"
    build = worker.get("build")
    assert isinstance(build, dict) and build.get("context") == "./"
    assert worker.get("env_file") == ".env"
    # State DB + locks live on a local named volume, never on the music mounts.
    environment = worker.get("environment", {})
    assert isinstance(environment, dict)
    assert environment.get("YTM_SYNC_STATE_DIR") == "/var/lib/ytm-sync"
    assert "bgutil-provider" in _depends_on_names(worker)
    assert "caddy_network" in _service_networks(worker)
    # The image ENTRYPOINT is the ytm-sync console script; the service command is
    # only the subcommand, so `run ... control` replaces it with ["control"].
    assert worker.get("command") == ["sync"]

    volumes = [str(v) for v in worker.get("volumes", [])]
    assert "./src:/app/src:ro" in volumes
    assert "./.env:/app/.env:ro" in volumes
    # The working state dir is a HOST BIND inside the project (./state), not a
    # Docker named volume; each root's cold copy lives in its library instead.
    assert "./state:/var/lib/ytm-sync" in volumes
    assert any(":/music" in v for v in volumes)
    assert any(":/emma_music" in v for v in volumes)
    compose_text = _read(repo_root, "docker-compose.yml")
    assert "ytm-sync-state" not in compose_text
    assert "named volume" not in compose_text.lower()

    networks = data.get("networks", {})
    assert "caddy_network" in networks
    assert networks["caddy_network"].get("external") is True
    # No top-level named volumes remain in the single Compose file.
    assert "volumes" not in data

    # No second worker/service variant (e.g. a separate cron service) exists.
    worker_like = [
        name
        for name, spec in services.items()
        if name != "bgutil-provider"
        and (
            "ytm-sync" in str(spec.get("command", ""))
            or "ytm-sync" in str(spec.get("image", ""))
            or spec.get("build") is not None
        )
    ]
    assert worker_like == ["ytm-sync"]


def test_compose_and_docs_have_no_references_to_removed_cron_overlays(repo_root: Path) -> None:
    for name in ("README.md", "forcron.sh", "Dockerfile", ".env.example"):
        text = _read(repo_root, name)
        assert "docker-compose.cron" not in text, f"{name} still references a cron compose overlay"
        assert "forcron_2" not in text, f"{name} still references forcron_2.sh"
    # docker-compose.yml may keep a historical comment saying the old overlays
    # are no longer needed, but no active YAML (non-comment) content may
    # reference or include them.
    active_compose = "\n".join(
        line for line in _read(repo_root, "docker-compose.yml").splitlines() if not line.lstrip().startswith("#")
    )
    assert "docker-compose.cron" not in active_compose
    assert "forcron_2" not in active_compose
    assert "include:" not in active_compose and "extends:" not in active_compose

    readme = _read(repo_root, "README.md")
    # Both jobs are documented through the same compose file/service and helper.
    assert "docker compose run --rm ytm-sync sync" in readme
    assert "docker compose run --rm ytm-sync control" in readme
    assert "forcron.sh sync" in readme
    assert "forcron.sh control" in readme
    assert "forcron.sh" in readme
    assert "docker-compose.yml" in readme
    assert "bgutil-provider" in readme and "caddy_network" in readme
    # Docs describe the host bind + in-library cold copy, not the old named volume.
    assert "./state" in readme
    assert "cold copy" in readme.lower()
    assert "<root>/.ytm-sync/state.sqlite3" in readme
    assert "bind-mounts" in readme.lower() or "bind mount" in readme.lower()
    # The old named volume may only be mentioned as something to clean up, never
    # as the architecture (no "named volume ytm-sync-state at /var/lib/ytm-sync").
    for line in readme.splitlines():
        if "ytm-sync-state" in line:
            assert "can be removed" in line or "docker volume rm" in line or "old" in line.lower(), line

    env_example = _read(repo_root, ".env.example")
    assert "YTM_SYNC_REPLAYGAIN_MODE" in env_example
    assert "YTM_SYNC_REPLAYGAIN_BATCH_SIZE" in env_example
    assert "YTM_SYNC_STATE_DIR" in env_example
    assert "ytm-sync-state" not in env_example
    assert "./state" in env_example
    assert "cold copy" in env_example.lower()


# ---------------------------------------------------------------------------
# forcron.sh
# ---------------------------------------------------------------------------


def test_forcron_is_the_only_helper_and_passes_sync_or_control_to_the_worker(
    repo_root: Path,
) -> None:
    script_path = repo_root / "forcron.sh"
    assert script_path.is_file()
    assert not (repo_root / "forcron_2.sh").exists()
    script = script_path.read_text(encoding="utf-8")

    lines = [line.strip() for line in script.splitlines()]
    assert lines[0] == "#!/usr/bin/env bash"
    assert "set -euo pipefail" in lines

    # Default job is sync; only sync|control are accepted, anything else is a
    # usage error with exit code 2.
    assert re.search(r'COMMAND="\$\{1:-sync\}"', script) or re.search(
        r"COMMAND=\$\{1:-sync\}", script
    ), script
    assert re.search(r"^\s*sync\|control\)\s*;;", script, re.MULTILINE), script
    assert re.search(r"^\s*\*\)", script, re.MULTILINE), script
    assert "usage:" in script
    assert "exit 2" in script

    # One Compose file, one ytm-sync service; the chosen subcommand is passed as
    # the service command rather than hard-coded per helper.
    assert "sudo docker compose" in script
    # Host bind state dir: created next to the compose file (override supported)
    # and chowned to the worker UID before the single compose run line.
    assert "YTM_SYNC_HOST_STATE_DIR" in script
    assert 'COMPOSE_DIR="$(cd "$(dirname "$COMPOSE_FILE")" && pwd -P)"' in script
    assert 'STATE_HOST_DIR="${YTM_SYNC_HOST_STATE_DIR:-$COMPOSE_DIR/state}"' in script
    assert 'sudo mkdir -p "$STATE_HOST_DIR"' in script
    assert 'sudo chown 1000:1000 "$STATE_HOST_DIR"' in script
    assert script.index('sudo mkdir -p "$STATE_HOST_DIR"') < script.index("sudo docker compose")
    assert script.index('sudo chown 1000:1000 "$STATE_HOST_DIR"') < script.index("sudo docker compose")
    assert re.search(r'-f\s+"\$COMPOSE_FILE"', script), script
    assert re.search(r"run\s+--rm\s+ytm-sync\s+\"\$COMMAND\"", script), script
    assert "YTM_SYNC_COMPOSE_FILE" in script
    assert "docker-compose.yml" in script
    # No cron-specific compose overlay or second helper switch.
    assert "docker-compose.cron" not in script
    assert "forcron_2" not in script
    assert "case" in script

    # The helper never hard-codes sync/control into the compose call: both flow
    # through "$COMMAND" (asserted above), and there is exactly one docker
    # compose invocation in the script.
    assert script.count("docker compose") == 1


def test_dockerfile_and_readme_keep_one_worker_image_with_sync_and_control_commands(
    repo_root: Path,
) -> None:
    dockerfile = _read(repo_root, "Dockerfile")
    # The console script is the ENTRYPOINT; CMD is only the default subcommand,
    # so one image/service serves `sync`, `control` and `sync --full-replaygain`.
    assert 'ENTRYPOINT ["ytm-sync"]' in dockerfile
    assert 'CMD ["sync"]' in dockerfile
    assert "rsgain" in dockerfile
    assert "USER 1000:1000" in dockerfile
    # State lives on a local volume owned by the worker user; the image
    # pre-creates the directory so an empty named volume inherits ownership.
    assert "RUN install -d -o ytm -g ytm -m 0750 /var/lib/ytm-sync" in dockerfile
    assert "YTM_SYNC_STATE_DIR=/var/lib/ytm-sync" in dockerfile
    assert 'VOLUME ["/music", "/var/lib/ytm-sync"]' in dockerfile
    assert "docker compose run --rm ytm-sync sync" in dockerfile
    assert "docker compose run --rm ytm-sync control" in dockerfile
    # The worker image is built for both commands; no per-job cron image/entry.
    assert "Dockerfile.cron" not in dockerfile
    assert "forcron" not in dockerfile  # host-side helper is not baked into the image
    assert "COPY src ./src" in dockerfile
