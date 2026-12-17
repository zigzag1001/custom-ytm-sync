"""Static guardrails for the single-Compose-file deployment setup."""

from __future__ import annotations

from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]


def test_single_compose_file_defines_provider_and_worker_services() -> None:
    compose_path = REPO / "docker-compose.yml"
    data = yaml.safe_load(compose_path.read_text(encoding="utf-8"))
    services = data["services"]
    assert set(services) == {"bgutil-provider", "ytm-sync"}
    assert "profiles" not in services["ytm-sync"]
    provider = services["bgutil-provider"]
    assert provider["image"] == "brainicism/bgutil-ytdlp-pot-provider"
    assert provider["restart"] == "unless-stopped"

    worker = services["ytm-sync"]
    assert worker["build"]["context"] == "./"
    assert worker["env_file"] == ".env"
    assert worker["depends_on"] == ["bgutil-provider"]
    assert worker["user"] == "1000:1000"
    assert worker["environment"]["YTM_SYNC_STATE_DIR"] == "/var/lib/ytm-sync"
    assert worker["restart"] == "no"
    # One service, invoked with different subcommands; no per-job copies.
    # The image ENTRYPOINT is `ytm-sync`, so overriding command with
    # ["control"] yields `ytm-sync control`.
    assert worker["command"] == ["sync"]
    assert worker["networks"] == ["caddy_network"]
    assert data["networks"]["caddy_network"] == {"external": True}
    volumes = worker["volumes"]
    assert "./src:/app/src:ro" in volumes
    assert "./.env:/app/.env:ro" in volumes
    assert any(v.endswith(":/music") for v in volumes)
    assert any(v.endswith(":/emma_music") for v in volumes)
    # Working state lives on a host bind directory, not a named Docker volume.
    assert "./state:/var/lib/ytm-sync" in volumes
    assert "volumes" not in data


def test_per_job_compose_overlays_and_duplicate_cron_helpers_are_gone() -> None:
    for obsolete in (
        "docker-compose.cron.yml",
        "docker-compose.cron_2.yml",
        "forcron_2.sh",
    ):
        assert not (REPO / obsolete).exists(), f"{obsolete} should not exist anymore"
    # Only one compose manifest and one host cron helper in the repo root.
    assert sorted(p.name for p in REPO.glob("docker-compose*.yml")) == ["docker-compose.yml"]
    assert sorted(p.name for p in REPO.glob("docker-compose*.yaml")) == []
    assert sorted(p.name for p in REPO.glob("forcron*.sh")) == ["forcron.sh"]


def test_cron_helper_targets_one_service_with_a_subcommand() -> None:
    text = (REPO / "forcron.sh").read_bytes().decode("utf-8")
    assert "\r" not in text, "forcron.sh must keep LF line endings for bash on the host"
    assert text.startswith("#!/usr/bin/env bash\n")
    assert "sync|control" in text
    assert 'docker compose -f "$COMPOSE_FILE" run --rm ytm-sync "$COMMAND"' in text
    assert "docker-compose.cron" not in text
    assert "ytmusic-dl" not in text


def test_dockerfile_runs_as_uid_1000_and_uses_the_package_entrypoint() -> None:
    text = (REPO / "Dockerfile").read_text(encoding="utf-8")
    assert "USER 1000:1000" in text
    assert "PYTHONDONTWRITEBYTECODE=1" in text
    assert "PYTHONPATH=/app/src" in text
    assert "YTM_SYNC_STATE_DIR=/var/lib/ytm-sync" in text
    assert "/var/lib/ytm-sync" in text
    assert 'VOLUME ["/music", "/var/lib/ytm-sync"]' in text
    assert "pip install --no-cache-dir ." in text
    assert 'ENTRYPOINT ["ytm-sync"]' in text
    assert 'CMD ["sync"]' in text
    assert "rsgain" in text and "ffmpeg" in text
    assert "docker-compose.cron" not in text


def test_env_example_documents_read_only_and_incremental_replaygain() -> None:
    text = (REPO / ".env.example").read_text(encoding="utf-8")
    assert "YTM_SYNC_READ_ONLY = 0" in text
    assert "YTM_SYNC_REPLAYGAIN_MODE = incremental" in text
    assert "YTM_SYNC_REPLAYGAIN_BATCH_SIZE = 50" in text
    assert "YTM_SYNC_REPLAYGAIN_DISCOVERY = fast" in text
    assert "YTM_SYNC_REPLAYGAIN_AUDIT_HOURS = 24" in text
    assert "YTM_SYNC_STATE_DIR = /var/lib/ytm-sync" in text
    assert "NAVI_PATH_MAP" in text


def test_readme_documents_single_compose_workflow_and_incremental_replaygain() -> None:
    text = (REPO / "README.md").read_text(encoding="utf-8")
    assert "docker compose run --rm ytm-sync sync" in text
    assert "docker compose run --rm ytm-sync control" in text
    assert "forcron.sh sync" in text
    assert "forcron.sh control" in text
    assert "Incremental ReplayGain" in text
    assert "full-force" in text
    assert "--force-replaygain" in text
    assert "YTM_SYNC_REPLAYGAIN_DISCOVERY" in text
    assert "docker-compose.cron" not in text
    assert "forcron_2.sh" not in text
