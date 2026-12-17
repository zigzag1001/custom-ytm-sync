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

import os
import re
import shutil
import subprocess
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
    # Options after the job name are forwarded unchanged: the helper shifts the
    # job name off and passes "$@" as extra ytm-sync arguments.
    assert "ytm-sync options" in script
    assert "./forcron.sh sync -v" in script
    assert "./forcron.sh control --quiet" in script
    assert re.search(r'if \[ "\$#" -gt 0 \]; then\s*\n?\s*shift\s*\n?\s*fi', script), script
    assert 'run --rm ytm-sync "$COMMAND" "$@"' in script
    assert re.search(r'run\s+--rm\s+ytm-sync\s+"\$COMMAND"\s+"\$@"', script), script
    assert script.index("shift") < script.index("sudo docker compose")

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


# ---------------------------------------------------------------------------
# Cold-mirror docs + forcron argument forwarding (task-13)
# ---------------------------------------------------------------------------


def _bash_works(bash: str) -> bool:
    try:
        proc = subprocess.run(
            [bash, "-c", "printf bash-ok"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=20,
        )
    except Exception:
        return False
    return proc.returncode == 0 and "bash-ok" in proc.stdout


def _find_working_bash() -> str | None:
    """Locate a bash that can actually run commands from this Python process.

    On Windows ``shutil.which("bash")`` may resolve to the WSL launcher, which
    can reject subprocess execution; Git Bash works when installed.  Returns
    None when no functional bash is available so the runtime test can skip.
    """

    candidates: list[str] = []
    which = shutil.which("bash")
    if which:
        candidates.append(which)
    for raw in (
        r"C:\Program Files\Git\bin\bash.exe",
        r"C:\Program Files\Git\usr\bin\bash.exe",
        r"C:\Program Files (x86)\Git\bin\bash.exe",
    ):
        if Path(raw).is_file():
            candidates.append(raw)
    seen: set[str] = set()
    for candidate in candidates:
        if candidate in seen:
            continue
        seen.add(candidate)
        if _bash_works(candidate):
            return candidate
    return None


def _bash_visible_dir(path: Path, bash: str) -> str | None:
    """Translate a Windows directory to a path the available bash can cd into."""

    raw = str(path)
    candidates = [raw]
    match = re.match(r"^([A-Za-z]):[\\/](.*)$", raw)
    if match:
        drive = match.group(1).lower()
        rest = match.group(2).replace("\\", "/")
        candidates = [f"/mnt/{drive}/{rest}", f"/{drive}/{rest}", raw.replace("\\", "/")]
    for candidate in candidates:
        try:
            probe = subprocess.run(
                [bash, "-c", 'cd "$1" && pwd -P', "_", candidate],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=20,
            )
        except Exception:
            continue
        if probe.returncode == 0 and probe.stdout.strip():
            return probe.stdout.strip().splitlines()[-1].strip()
    return None


def _read_sudo_calls(log_path: Path) -> list[list[str]]:
    if not log_path.is_file():
        return []
    calls: list[list[str]] = []
    current: list[str] = []
    for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line == "CALL":
            if current:
                calls.append(current)
            current = []
        elif line.startswith("ARG:"):
            current.append(line[4:])
    if current:
        calls.append(current)
    return calls


def test_mirror_docs_describe_local_snapshot_timeout_and_forcron_examples(
    repo_root: Path,
) -> None:
    readme = _read(repo_root, "README.md")
    arch = _read(repo_root, "docs/ARCHITECTURE.md")
    env_example = _read(repo_root, ".env.example")
    script = _read(repo_root, "forcron.sh")

    # README current-build mechanics: SQLite snapshot built LOCALLY, plain-byte
    # copy to library temp, fsync file only, atomic rename, no library dir fsync.
    assert "SQLite's online backup API builds a snapshot **locally**" in readme
    assert ".state.sqlite3.mirror.<pid>.<token>.local.tmp" in readme
    assert "plain bytes" in readme
    assert "copy written ... fsyncing library temp" in readme
    assert re.search(r"No directory\s+`fsync` is attempted on the library filesystem", readme), (
        "README must state that no directory fsync is attempted on the library filesystem"
    )
    assert "YTM_SYNC_COLD_MIRROR_TIMEOUT_SECONDS" in readme
    assert "timed out after 60s" in readme and "cold state mirror failed" in readme
    assert "If a run appears stuck right after `Root <root>: finished exit=...`" in readme
    assert "Cold mirror for" in readme
    # The old design (SQLite backup temp written directly on the library mount,
    # then a directory fsync) is not described as current behaviour; it only
    # appears in the explicit "old build" troubleshooting note.
    assert "Writing the cold copy uses SQLite's online backup API to a temporary file" not in readme
    assert "online backup API to a temporary file" not in readme
    old_build_note = readme[readme.index("**Old build (no `Cold mirror ...` lines):**"):]
    assert ".state.sqlite3.<pid>.<token>.tmp" in old_build_note
    assert "This is why current builds stage SQLite" in old_build_note
    # Docs for the mirror timeout env var agree with the config default.
    assert "# YTM_SYNC_COLD_MIRROR_TIMEOUT_SECONDS = 60" in env_example
    assert "plain byte copy + fsync + atomic rename" in env_example

    # ARCHITECTURE: same local-snapshot / plain-copy / timeout / no-dir-fsync model.
    assert "never lets SQLite open or write a database on" in arch
    assert ".state.sqlite3.mirror.<pid>.<token>.local.tmp" in arch
    assert "plain bytes" in arch
    assert "No directory fsync is attempted on" in arch
    assert "YTM_SYNC_COLD_MIRROR_TIMEOUT_SECONDS" in arch
    assert "cold_mirror_timeout_seconds" in arch
    assert "timeout cancels the worker" in arch
    # Code-side anchors for the documented mechanics (no production edits).
    state_copies = _read(repo_root, "src/ytm_sync/state_copies.py")
    assert 'local_temp = active.parent / f".{active.name}.mirror.{token}.local.tmp"' in state_copies
    assert 'library_temp = cold.parent / f".{cold.name}.mirror.{token}.tmp"' in state_copies
    assert "os.fsync(dst_handle.fileno())" in state_copies
    assert "os.replace(library_temp, cold)" in state_copies
    assert "dir_fd" not in state_copies  # no directory fsync anywhere in the mirror
    assert "DEFAULT_LIBRARY_MIRROR_TIMEOUT_SECONDS = 60.0" in state_copies
    # The module-level docstring states the new rules too (not the old
    # "SQLite backup temp written under the library" semantics).
    module_doc = state_copies.split('"""', 2)[1]
    assert "SQLite only ever runs on local active-state storage." in module_doc
    assert "online-backup snapshot" in module_doc
    assert "quick-checked locally" in module_doc
    assert "copied as plain bytes to a temp file in" in module_doc
    assert (
        "No SQLite database,\n  journal, lock or directory fsync is created on the library filesystem"
        in module_doc
    ), module_doc
    assert "hard timeout" in module_doc and "Stage logs identify where it stopped" in module_doc
    assert "written via SQLite's online backup API to a temporary file in" not in module_doc
    assert "sqlite3.connect(str(local_temp)" in state_copies
    assert "sqlite3.connect(str(cold" not in state_copies and "sqlite3.connect(uri" in state_copies

    # forcron + docs: flags go after the job name and are forwarded unchanged.
    for text, name in ((readme, "README"), (env_example, ".env.example"), (script, "forcron.sh")):
        assert "./forcron.sh sync -v" in text, f"{name} should show ./forcron.sh sync -v"
        assert "./forcron.sh control --quiet" in text, f"{name} should show ./forcron.sh control --quiet"
    readme_flat = " ".join(readme.split())
    assert "forwards arguments after the job name to ytm-sync unchanged" in readme_flat
    assert "the job name must come first" in readme
    for example in (
        "./forcron.sh sync --verbose",
        "./forcron.sh sync --read-only",
        "./forcron.sh sync --root /music",
    ):
        assert example in readme, example
    assert "Arguments after the job name are forwarded to ytm-sync unchanged" in script
    assert "usage: $0 [sync|control] [ytm-sync options...]" in script
    # README cron examples still use the job-name-first form (no flags before job).
    assert "forcron.sh -v" not in readme and "forcron.sh --quiet" not in readme
    assert "forcron.sh -v" not in env_example and "forcron.sh --quiet" not in env_example


def test_forcron_forwards_extra_arguments_to_worker_via_fake_sudo(
    repo_root: Path, tmp_path: Path
) -> None:
    """Runtime proof using a temp copy + fake `sudo` in PATH (no real Docker)."""

    bash = _find_working_bash()
    if not bash:
        pytest.skip("bash is not available/functional; static forwarding assertions still apply")
    tmp_posix = _bash_visible_dir(tmp_path, bash)
    if tmp_posix is None:
        pytest.skip("bash cannot see the pytest temp directory on this platform")

    fakebin = tmp_path / "fakebin"
    fakebin.mkdir()
    # Fake sudo records each invocation's exact argv. `sudo docker compose ...`
    # is intercepted here too, so no real Docker/Compose is ever involved.
    fake_sudo = fakebin / "sudo"
    sudo_body = (
        "#!/usr/bin/env bash\n"
        "{\n"
        "  printf 'CALL\\n'\n"
        '  for arg in "$@"; do\n'
        "    printf 'ARG:%s\\n' \"$arg\"\n"
        "  done\n"
        '} >> "$FAKE_SUDO_LOG"\n'
    )
    fake_sudo.write_bytes(sudo_body.encode("utf-8"))
    os.chmod(fake_sudo, 0o755)
    fakebin_posix = tmp_posix + "/fakebin"
    log_path = tmp_path / "sudo.log"
    log_posix = tmp_posix + "/sudo.log"

    project = tmp_path / "project"
    project.mkdir()
    (project / "docker-compose.yml").write_text("services: {}\n", encoding="utf-8")
    project_posix = tmp_posix + "/project"
    compose_posix = project_posix + "/docker-compose.yml"
    default_state_posix = project_posix + "/state"
    custom_state_posix = project_posix + "/custom-host-state"
    script_path = tmp_path / "forcron.sh"
    script_path.write_bytes((repo_root / "forcron.sh").read_bytes())
    script_posix = tmp_posix + "/forcron.sh"

    env = dict(os.environ)
    env["PATH"] = fakebin_posix + ":/usr/local/bin:/usr/bin:/bin"
    env["YTM_SYNC_COMPOSE_FILE"] = compose_posix
    env["FAKE_SUDO_LOG"] = log_posix
    env.pop("YTM_SYNC_HOST_STATE_DIR", None)

    def invoke(*args: str, extra: dict[str, str] | None = None):
        if log_path.exists():
            log_path.unlink()
        run_env = dict(env)
        if extra:
            run_env.update(extra)
        proc = subprocess.run(
            [bash, script_posix, *args],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=40,
            env=run_env,
        )
        return proc, _read_sudo_calls(log_path)

    def check_wrapped(proc, calls, expected_tail: list[str], state_posix: str = default_state_posix) -> None:
        assert proc.returncode == 0, f"stdout={proc.stdout!r}\nstderr={proc.stderr!r}\ncalls={calls}"
        assert len(calls) == 3, calls
        assert calls[0] == ["mkdir", "-p", state_posix], calls
        assert calls[1] == ["chown", "1000:1000", state_posix], calls
        assert calls[2] == [
            "docker",
            "compose",
            "-f",
            compose_posix,
            "run",
            "--rm",
            "ytm-sync",
            *expected_tail,
        ], calls

    # ---- default: sync with no extra options ----------------------------------
    proc, calls = invoke()
    if proc.returncode != 0 and not calls:
        pytest.skip(f"bash runtime cannot execute the temp helper/fake sudo here: {proc.stderr[-400:]}")
    check_wrapped(proc, calls, ["sync"])

    # ---- `./forcron.sh sync -v` => `ytm-sync sync -v` -------------------------
    proc, calls = invoke("sync", "-v")
    check_wrapped(proc, calls, ["sync", "-v"])
    assert "Traceback" not in proc.stderr

    # ---- control with several options: order and values preserved ------------
    proc, calls = invoke("control", "--quiet", "--root", "/music")
    check_wrapped(proc, calls, ["control", "--quiet", "--root", "/music"])

    # ---- long/mixed options after sync keep their exact order ----------------
    proc, calls = invoke("sync", "--read-only", "--root", "/music", "-v")
    check_wrapped(proc, calls, ["sync", "--read-only", "--root", "/music", "-v"])

    # ---- host state dir override still applies to mkdir/chown ----------------
    proc, calls = invoke("sync", "-v", extra={"YTM_SYNC_HOST_STATE_DIR": custom_state_posix})
    check_wrapped(proc, calls, ["sync", "-v"], state_posix=custom_state_posix)

    # ---- invalid FIRST arg (`-v sync`) still exits 2 with usage, no sudo ------
    proc, calls = invoke("-v", "sync")
    assert proc.returncode == 2, f"stdout={proc.stdout!r}\nstderr={proc.stderr!r}"
    assert calls == [], f"invalid first arg must not invoke sudo/docker: {calls}"
    assert "usage:" in proc.stderr and "[sync|control] [ytm-sync options...]" in proc.stderr, proc.stderr
    for missing_job in (["--quiet", "control"], ["--read-only"], ["--verbose"]):
        proc, calls = invoke(*missing_job)
        assert proc.returncode == 2, (missing_job, proc.returncode, proc.stderr)
        assert calls == [], (missing_job, calls)
    assert _read_sudo_calls(log_path) == []
