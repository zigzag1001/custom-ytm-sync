"""CLI console logging / verbosity integration tests (task-12).

Covers the user-facing contract of ``ytm_sync.console`` through the real CLI:

* default ``info`` logs are timestamped lines on STDOUT for ``sync`` /
  ``control`` / ``requeue`` and are interleaved before the printed summaries;
* ``inventory`` (and its ``audit`` alias) send logs to STDERR so STDOUT stays a
  pure text/JSON report;
* ``-v/--verbose`` (before or after the subcommand) adds DEBUG pipeline
  details; ``-q/--quiet`` suppresses INFO/DEBUG but keeps WARNING/ERROR lines,
  summaries and ``Done. exit=...``;
* ``YTM_SYNC_LOG_LEVEL`` (off/debug/warning/error + aliases) sets the default
  and is overridden by flags; invalid values and ``--verbose --quiet`` are
  clean ConfigErrors on stderr with exit 12 and empty stdout;
* warning/error/mirror-failure lines are emitted and summary/exit codes still
  report the failure; read-only sync logs INFO without writing anything;
* configured secret values never reach console output.

Sync runs use the real CLI in-process with fake adapters injected at
``sync.default_adapters`` (the same pattern as the other CLI integration
tests); inventory/requeue/read-only runs use isolated subprocesses via
``fakes.run_cli`` where no adapter injection is needed.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
from fakes import (
    FakeRsgain,
    FakeSubsonic,
    FakeYtMusic,
    Fakes,
    listed,
    make_info,
    navidrome_entry,
    navidrome_env,
    playlist_listing,
    run_cli,
    seed_playlist,
    snapshot_diff,
    snapshot_tree,
)

from ytm_sync.adapters.state import StateStore
from ytm_sync.adapters.ytmusic import SourceInspectionError, TrackDownloadError
from ytm_sync.domain import naming
from ytm_sync.exit_codes import (
    EXIT_CONFIG_ERROR,
    EXIT_OK,
    EXIT_PARTIAL_FAILURE,
    EXIT_ROOT_FAILURE,
)
from ytm_sync.models import FailureCategory, ItemState
from ytm_sync.state_paths import root_key, state_db_path

import ytm_sync.cli as cli_module
import ytm_sync.services.controls as controls_module
import ytm_sync.services.requeue as requeue_module
import ytm_sync.services.sync as sync_module

TS_RE = re.compile(
    r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} (DEBUG|INFO|WARNING|ERROR)\s+(.*)$",
    re.MULTILINE,
)
INFO_RE = re.compile(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} INFO    \S", re.MULTILINE)
DEBUG_RE = re.compile(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} DEBUG   \S", re.MULTILINE)
WARNING_RE = re.compile(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} WARNING \S", re.MULTILINE)
ERROR_RE = re.compile(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} ERROR   \S", re.MULTILINE)

ENV_KEYS = (
    "OUTPUT_DIRS",
    "YTM_SYNC_READ_ONLY",
    "YTM_SYNC_LOG_LEVEL",
    "YTM_SYNC_STATE_DIR",
    "YTM_SYNC_RETRY_MAX_ATTEMPTS",
    "YTM_SYNC_RETRY_BASE_SECONDS",
    "YTM_SYNC_RETRY_MAX_SECONDS",
    "YTM_SYNC_RETRY_JITTER",
    "YTM_SYNC_REPLAYGAIN_MODE",
    "YTM_SYNC_REPLAYGAIN_DISCOVERY",
    "YTM_SYNC_REPLAYGAIN_AUDIT_HOURS",
    "YTM_SYNC_REPLAYGAIN_BATCH_SIZE",
    "YTDL_NO_MUSICBRAINZ",
    "YTDL_PO_TOKEN",
    "YTDL_COOKIES",
    "NTFY_URL",
    "NTFY_USER",
    "NTFY_PASSWORD",
    "NAVI_URL",
    "NAVI_USER",
    "NAVI_PASS",
    "SALT",
    "NAVI_PATH_MAP",
)


# ---------------------------------------------------------------------------
# Fixtures and helpers
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _reset_console_logging():
    """Undo the CLI's process-global logger configuration after each test."""

    logger = logging.getLogger("ytm_sync")
    saved_handlers = list(logger.handlers)
    saved_level = logger.level
    saved_propagate = logger.propagate
    yield
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        if handler not in saved_handlers:
            try:
                handler.close()
            except Exception:
                pass
    for handler in saved_handlers:
        if handler not in logger.handlers:
            logger.addHandler(handler)
    logger.setLevel(saved_level)
    logger.propagate = saved_propagate


def log_entries(text: str) -> list[tuple[str, str]]:
    entries: list[tuple[str, str]] = []
    for line in text.splitlines():
        match = TS_RE.match(line)
        if match:
            entries.append((match.group(1), match.group(2)))
    return entries


def levels(text: str) -> list[str]:
    return [level for level, _ in log_entries(text)]


def messages(text: str) -> list[str]:
    return [message for _, message in log_entries(text)]


def assert_no_log_lines(text: str) -> None:
    assert log_entries(text) == [], f"unexpected timestamped log lines: {log_entries(text)}"


def assert_last_line(out: str, expected: str) -> None:
    non_empty = [line for line in out.splitlines() if line.strip()]
    assert non_empty, "stdout was empty"
    assert non_empty[-1] == expected, f"last stdout line was {non_empty[-1]!r}"


def reset_cli_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    for name in ENV_KEYS:
        monkeypatch.delenv(name, raising=False)
    # In-process CLI tests must never discover a developer .env file.
    monkeypatch.setenv("YTM_SYNC_ENV_FILE", str(tmp_path / "no-such-env-file.env"))
    monkeypatch.setattr(cli_module, "load_dotenv_file", lambda *args, **kwargs: None)


def run_main(capsys, args: list[str]) -> tuple[int, str, str]:
    rc = cli_module.main(args)
    captured = capsys.readouterr()
    return rc, captured.out, captured.err


def make_sync_fixture(
    tmp_path: Path,
    name: str,
    *,
    videos: list[tuple[str, str]] = (("L1", "Log Song One"),),
    playlist_id: str = "PLlog",
    playlist_title: str = "Console Mix",
    artist: str = "Log Artist",
    album: str = "Log Album",
):
    """Fresh root + URLs + fake YouTube/rsgain/adapters for one in-process sync."""

    root = tmp_path / name
    root.mkdir()
    url = f"https://www.youtube.com/playlist?list={playlist_id}"
    entries = [listed(vid, title) for vid, title in videos]
    listing = playlist_listing(playlist_id, playlist_title, entries, url=url)
    infos = {vid: make_info(vid, title, artist=artist, album=album) for vid, title in videos}
    (root / "urls.txt").write_text(url + "\n", encoding="utf-8")
    yt = FakeYtMusic(sources={url: listing}, infos=infos)
    rsgain = FakeRsgain()
    fx = Fakes(ytmusic=yt, rsgain=rsgain)
    rels = {
        vid: naming.build_relative_path(title, album, (artist,)) for vid, title in videos
    }
    return SimpleNamespace(
        root=root,
        url=url,
        playlist_id=playlist_id,
        playlist_title=playlist_title,
        artist=artist,
        album=album,
        yt=yt,
        rsgain=rsgain,
        fx=fx,
        rels=rels,
        videos=videos,
    )


def make_permanent_failure_fixture(tmp_path: Path, name: str):
    """Fresh root whose only track fails permanently (WARNING, exit 0)."""

    root = tmp_path / name
    root.mkdir()
    url = "https://www.youtube.com/playlist?list=PLgone"
    listing = playlist_listing("PLgone", "Gone Mix", [listed("VGONE", "Gone")], url=url)
    (root / "urls.txt").write_text(url + "\n", encoding="utf-8")
    permanent = TrackDownloadError(
        FailureCategory.PERMANENT, "unavailable_private", "Private video", "private"
    )
    yt = FakeYtMusic(
        sources={url: listing},
        infos={"VGONE": make_info("VGONE", "Gone")},
        downloads={"VGONE": [permanent]},
    )
    fx = Fakes(ytmusic=yt)
    return SimpleNamespace(root=root, url=url, yt=yt, fx=fx)


def make_source_failure_fixture(tmp_path: Path, name: str):
    """Fresh root whose only configured URL fails flat inspection."""

    root = tmp_path / name
    root.mkdir()
    url = "https://www.youtube.com/playlist?list=PLbroken"
    (root / "urls.txt").write_text(url + "\n", encoding="utf-8")
    yt = FakeYtMusic(
        sources={url: SourceInspectionError(FailureCategory.TRANSIENT, "simulated source outage")},
        infos={},
    )
    fx = Fakes(ytmusic=yt)
    return SimpleNamespace(root=root, url=url, yt=yt, fx=fx)


def patch_sync_adapters(monkeypatch: pytest.MonkeyPatch, fx: Fakes) -> None:
    monkeypatch.setattr(sync_module, "default_adapters", lambda settings: fx.adapters())


# ===========================================================================
# 1) Sync default INFO logging on stdout: full pipeline + pure summary
# ===========================================================================


def test_sync_cli_default_info_logs_full_pipeline_on_stdout_with_pure_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    reset_cli_env(monkeypatch, tmp_path)
    state_dir = tmp_path / "host-state"
    monkeypatch.setenv("YTM_SYNC_STATE_DIR", str(state_dir))
    f = make_sync_fixture(tmp_path, "library-info")
    patch_sync_adapters(monkeypatch, f.fx)
    root, url, rel = f.root, f.url, f.rels["L1"]
    key = root_key(root)
    cold = root / ".ytm-sync" / "state.sqlite3"
    relocated_db = state_dir / key / "state.sqlite3"

    rc, out, err = run_main(capsys, ["sync", "--root", str(root)])

    assert rc == EXIT_OK, (out, err)
    assert err == "", f"sync logs must not pollute stderr: {err!r}"
    assert "Traceback" not in out and "Traceback" not in err
    # The summary and Done line are plain (non-timestamped) stdout, printed last.
    assert "Root: " + str(root) in out
    assert (
        "maintenance: replaygain=ok (incremental; tracked=1, candidates=1, new=1, "
        "changed=0, scanned=1, failed=0, pruned=0) integrity=ok"
    ) in out, out
    assert "Done. exit=0 (success)" in out
    assert_last_line(out, "Done. exit=0 (success)")
    last_log_idx = max(i for i, line in enumerate(out.splitlines()) if TS_RE.match(line))
    maintenance_idx = next(i for i, line in enumerate(out.splitlines()) if "maintenance: replaygain=" in line)
    done_idx = next(i for i, line in enumerate(out.splitlines()) if line == "Done. exit=0 (success)")
    assert last_log_idx < maintenance_idx < done_idx, "logs must be interleaved before summaries/Done"
    summary_line = out.splitlines()[maintenance_idx]
    assert not TS_RE.match(summary_line) and not summary_line.startswith("20")

    entries = log_entries(out)
    levels_seen = [level for level, _ in entries]
    assert levels_seen and set(levels_seen) == {"INFO"}, f"clean default run should be INFO-only: {levels_seen}"
    assert all(level != "DEBUG" for level in levels_seen)
    # Timestamp format + level padding: `YYYY-MM-DD HH:MM:SS INFO    message`.
    info_lines = [line for line in out.splitlines() if TS_RE.match(line)]
    assert info_lines and all(INFO_RE.match(line) for line in info_lines), info_lines[:3]

    msgs = messages(out)
    full = "\n".join(msgs)

    def expect(fragment: str) -> None:
        assert fragment in full, f"missing INFO log: {fragment!r}\n--- logs ---\n{full}"

    # Run/root lifecycle
    expect(f"Sync run ")
    expect(f"writable; 1 root(s): {root}")
    expect(f"Processing root {root} ...")
    expect(f"Root {root}: state created ({relocated_db})")
    expect(f"Root {root}: 1 configured URL(s)")
    # Source refresh
    expect(f"Inspecting source {url} ...")
    expect(f"Source ready: playlist 'Console Mix' [PLlog] entries=1")
    # Plan + download pipeline
    expect(f"Plan {root}: 1 download(s) queued (")
    # Plan action value is ``download_new``; the URL logged is the track's watch URL.
    assert re.search(
        r"^Planned download_new: Log Song One \[L1\] from "
        + re.escape("https://www.youtube.com/watch?v=L1")
        + r"$",
        full,
        re.M,
    ), full
    expect("Starting download: Log Song One [L1] (")
    expect("Downloading audio: Log Song One [L1] (attempt 1/2) ...")
    assert re.search(
        r"Downloaded audio for Log Song One \[L1\]: \S+ \(\d+ bytes, \d+\.\d+s\)", full
    ), full
    expect(
        "Resolved metadata for L1 [L1]: artist='Log Artist' title='Log Song One' album='Log Album' date='2021-05-07' genres=Pop"
    )
    expect("Encoding Opus: L1 (")
    expect("Tagging and validating staged Opus: L1")
    expect("Publishing L1 -> " + rel)
    expect("(journaled, no-clobber)")
    assert re.search(
        r"Published Log Song One \[L1\] -> " + re.escape(rel) + r" \(\d+ bytes, artwork=",
        full,
    ), full
    expect(f"Saved Log Song One [L1] -> {rel}")
    # Playlists
    expect(f"Regenerating playlists under {root / 'playlists'} ...")
    assert re.search(
        r"Playlist \S+: playlists/.*\.m3u8 \(included=1, omitted=0", full
    ), full
    # ReplayGain
    expect(f"ReplayGain plan {root}: mode=incremental discovery=fast files=1 new=1 changed=0")
    expect("up_to_date=0 stale=0 [dirs_scanned=")
    expect(
        "ReplayGain scanning 1 new file(s) with rsgain custom (-S: skip files already carrying ReplayGain) ..."
    )
    expect("ReplayGain incremental complete for ")
    expect("scanned 1 file(s) (1 new, 0 changed); 0 already up to date")
    # Notification
    assert (
        "Sending ntfy notification: Downloaded 1 song" in full
        or "Notification disabled (no ntfy configured): Downloaded 1 song" in full
    ), full
    # Cold copy mirror: every blocking stage logs an INFO line, in order, before
    # the existing "cold state copy updated" milestone.
    mirror_prefix = f"Cold mirror for {root}: "
    stage_msgs = [m for m in msgs if m.startswith(mirror_prefix)]
    assert len(stage_msgs) == 5, stage_msgs
    assert re.fullmatch(
        re.escape(mirror_prefix)
        + r"taking local snapshot of active DB "
        + re.escape(str(relocated_db))
        + r" \(\d+ bytes\) for cold copy "
        + re.escape(str(cold))
        + r" \.\.\.",
        stage_msgs[0],
    ), stage_msgs[0]
    assert re.fullmatch(
        re.escape(mirror_prefix)
        + r"local snapshot ready \(\d+ bytes, quick_check ok\); copying to library temp \.\.\.",
        stage_msgs[1],
    ), stage_msgs[1]
    assert re.fullmatch(
        re.escape(mirror_prefix) + r"copy written \(\d+ bytes\); fsyncing library temp \.\.\.",
        stage_msgs[2],
    ), stage_msgs[2]
    assert re.fullmatch(
        re.escape(mirror_prefix) + r"library temp synced; replacing cold copy atomically \.\.\.",
        stage_msgs[3],
    ), stage_msgs[3]
    assert re.fullmatch(
        re.escape(mirror_prefix) + r"cold copy replaced \(\d+ bytes\)", stage_msgs[4]
    ), stage_msgs[4]
    assert msgs.index(stage_msgs[0]) < msgs.index(stage_msgs[1]) < msgs.index(stage_msgs[2]) < msgs.index(stage_msgs[3]) < msgs.index(stage_msgs[4])
    updated_line = next(m for m in msgs if m.startswith(f"Root {root}: cold state copy updated -> {cold} ("))
    assert msgs.index(stage_msgs[4]) < msgs.index(updated_line)
    copied_bytes = int(re.search(r"cold copy replaced \((\d+) bytes\)", stage_msgs[4]).group(1))
    updated_bytes = int(re.search(r"updated -> .* \((\d+) bytes\)$", updated_line).group(1))
    assert copied_bytes == updated_bytes == cold.stat().st_size
    assert stage_msgs[1].count("quick_check ok") == 1
    expect(f"Root {root}: cold state copy updated -> {cold} (")
    expect(f"Root {root}: finished exit=0 (")
    assert re.search(r"Sync run \S+ finished: exit=0 \(root exits: 0\)", full), full

    # console_progress must not double-print plain progress lines alongside logs.
    assert out.count("Processing root ") == 1
    assert out.count("Regenerating playlists under ") == 1
    # Logging created no extra files: only the normal pipeline artifacts.
    root_names = {p.name for p in root.iterdir()}
    assert root_names == {"urls.txt", "current.log", "playlists", "Log Artist", ".ytm-sync"}
    control_names = {p.name for p in (root / ".ytm-sync").iterdir()}
    assert {"runs", "state.sqlite3"} <= control_names
    # A stale staging work dir may remain, but it is empty and nothing else is created.
    assert control_names <= {"runs", "state.sqlite3", "work"}
    work = root / ".ytm-sync" / "work"
    assert not work.exists() or list(work.iterdir()) == []
    assert not list(root.rglob("*.log")) or {p.name for p in root.rglob("*.log")} == {"current.log"}
    # Mirror temps are cleaned on success in BOTH the active state dir and the
    # library root; SQLite only ran against local active-dir paths.
    assert not list(state_dir.rglob("*.tmp")), list(state_dir.rglob("*.tmp"))
    assert not list((root / ".ytm-sync").glob("*.tmp"))
    assert not list((root / ".ytm-sync").glob(".state.sqlite3*"))
    assert not list(relocated_db.parent.glob("*.local.tmp"))
    assert not list(relocated_db.parent.glob(".state.sqlite3*"))
    # No SQLite journal mode file was ever created under the library root.
    assert not any(p.name.endswith(("-wal", "-shm", "-journal")) for p in (root / ".ytm-sync").iterdir())
    # Active + cold state were both written; root locks absent.
    assert relocated_db.is_file() and cold.is_file()
    assert not (root / ".ytm-sync" / "locks").exists()


# ===========================================================================
# 2) -v/--verbose before and after the subcommand adds DEBUG details
# ===========================================================================


def test_sync_verbose_before_and_after_subcommand_adds_debug_details(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    reset_cli_env(monkeypatch, tmp_path)
    state_dir = tmp_path / "host-state"
    monkeypatch.setenv("YTM_SYNC_STATE_DIR", str(state_dir))

    def run_verbose(name: str, *, verbose: bool) -> tuple[int, str, str, SimpleNamespace]:
        f = make_sync_fixture(tmp_path, name)
        patch_sync_adapters(monkeypatch, f.fx)
        args = ["sync", "--root", str(f.root)]
        if verbose:
            if name.endswith("before"):
                args = ["-v", "sync", "--root", str(f.root)]
            else:
                args = ["sync", "--verbose", "--root", str(f.root)]
        rc, out, err = run_main(capsys, args)
        return rc, out, err, f

    # --verbose after the subcommand (long form)
    rc_after, out_after, err_after, f_after = run_verbose("library-verbose-after", verbose=True)
    # -v before the subcommand
    rc_before, out_before, err_before, f_before = run_verbose("library-verbose-before", verbose=True)
    # Default run for comparison: none of the DEBUG details may appear.
    rc_default, out_default, err_default, f_default = run_verbose("library-verbose-default", verbose=False)

    for rc, out, err, f in (
        (rc_after, out_after, err_after, f_after),
        (rc_before, out_before, err_before, f_before),
    ):
        assert rc == EXIT_OK, (out, err)
        assert err == "", err
        entries = log_entries(out)
        debug_lines = [line for line in out.splitlines() if TS_RE.match(line) and " DEBUG " in line or DEBUG_RE.match(line)]
        assert debug_lines, f"no DEBUG lines with -v/--verbose:\n{out[:2000]}"
        assert all(DEBUG_RE.match(line) for line in debug_lines), debug_lines[:3]
        assert all(INFO_RE.match(line) for line in out.splitlines() if TS_RE.match(line) and " INFO " in line)
        debug_msgs = [msg for lvl, msg in entries if lvl == "DEBUG"]
        info_msgs = [msg for lvl, msg in entries if lvl == "INFO"]
        assert info_msgs, "verbose mode must still include INFO lines"
        debug_text = "\n".join(debug_msgs)
        key = root_key(f.root)
        rel = f.rels["L1"]
        expected_debug = [
            f"Root {f.root}: acquired job lock {state_dir / key / 'locks' / 'job.lock'}",
            f"Source PLlog entries: L1",
            f"ReplayGain candidate: {rel} (new)",
            f"ReplayGain batch: {rel}",
            "ReplayGain batch succeeded: 1 file(s)",
            "Opus encode complete: L1 (",
            "Resolving artwork: L1 (",
            "Tag validation passed for L1",
            f"State integrity check passed for {f.root}",
            f"Structured run record written: {f.root / '.ytm-sync' / 'runs'}",
        ]
        for fragment in expected_debug:
            assert fragment in debug_text, f"missing DEBUG log: {fragment!r}\n--- debug ---\n{debug_text}"
        # New cold-mirror DEBUG details: temp paths + timeout, directory ensure,
        # read-only open, local snapshot build/complete.
        active_dir = state_dir / key
        local_tmp_re = re.escape(str(active_dir / ".state.sqlite3.mirror.")) + r"\d+\.[0-9a-f]+\.local\.tmp"
        library_tmp_re = re.escape(str(f.root / ".ytm-sync" / ".state.sqlite3.mirror.")) + r"\d+\.[0-9a-f]+\.tmp"
        assert any(
            re.fullmatch(
                re.escape(f"Cold mirror for {f.root}: ")
                + r"local temp="
                + local_tmp_re
                + r" library temp="
                + library_tmp_re
                + r" timeout=60s",
                m,
            )
            for m in debug_msgs
        ), f"missing mirror temp/timeout DEBUG line:\n{debug_text}"
        for fragment in (
            f"Cold mirror for {f.root}: ensuring {f.root / '.ytm-sync'} exists",
            f"Cold mirror for {f.root}: opening active DB read-only",
            f"Cold mirror for {f.root}: building local snapshot ",
            f"Cold mirror for {f.root}: local snapshot complete (",
        ):
            assert fragment in debug_text, f"missing mirror DEBUG log: {fragment!r}\n--- debug ---\n{debug_text}"
        assert any(
            re.search(
                re.escape(f"Cold mirror for {f.root}: local snapshot complete (")
                + r"\d+ bytes, quick_check ok\)",
                m,
            )
            for m in debug_msgs
        ), debug_text
        assert any(
            re.search(re.escape(f"Cold mirror for {f.root}: building local snapshot ") + local_tmp_re + r"$", m)
            for m in debug_msgs
        ), debug_text
        # INFO milestones still present in verbose mode.
        assert any(f"Sync run " in m and "writable; 1 root(s): " in m for m in info_msgs)
        assert any("Planning" in m or "Plan " in m for m in info_msgs)
        assert any(m.startswith(f"Cold mirror for {f.root}: taking local snapshot of active DB ") for m in info_msgs)
        assert any(m.startswith(f"Cold mirror for {f.root}: cold copy replaced (") for m in info_msgs)
        assert "Done. exit=0 (success)" in out
        assert_last_line(out, "Done. exit=0 (success)")

    # Default run: INFO only, no DEBUG lines or verbose-only details.
    assert rc_default == EXIT_OK, (out_default, err_default)
    assert err_default == ""
    assert set(levels(out_default)) == {"INFO"}
    assert DEBUG_RE.search(out_default) is None
    for fragment in (
        "acquired job lock",
        "Source PLlog entries:",
        "ReplayGain candidate:",
        "Opus encode complete:",
        "Resolving artwork:",
        "Tag validation passed for",
        "State integrity check passed for",
        "Structured run record written:",
        "local temp=",
        "library temp=",
        "ensuring ",
        "opening active DB read-only",
        "building local snapshot",
        "local snapshot complete",
    ):
        assert fragment not in out_default, f"default info run leaked DEBUG detail: {fragment!r}"
    # The verbose runs wrote real run records; the default run did too.
    assert list((f_after.root / ".ytm-sync" / "runs").glob("*.json"))
    assert list((f_before.root / ".ytm-sync" / "runs").glob("*.json"))
    assert list((f_default.root / ".ytm-sync" / "runs").glob("*.json"))


# ===========================================================================
# 3) -q/--quiet: no INFO, but warnings/errors + summary/Done remain
# ===========================================================================


def test_sync_quiet_suppresses_info_but_keeps_warning_summary_and_done(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    reset_cli_env(monkeypatch, tmp_path)

    # ---- default run of a warning scenario: INFO pipeline + WARNING ----------
    f_default = make_permanent_failure_fixture(tmp_path, "library-warn-default")
    patch_sync_adapters(monkeypatch, f_default.fx)
    rc_d, out_d, err_d = run_main(capsys, ["sync", "--root", str(f_default.root)])
    assert rc_d == EXIT_OK, (out_d, err_d)
    assert err_d == ""
    assert set(levels(out_d)) == {"INFO", "WARNING"}
    assert any("Permanent download failure for Gone [VGONE] (private): Private video" in m for m in messages(out_d)), out_d
    assert any("Planned " in m and "VGONE" in m for m in messages(out_d))
    assert any("Downloading audio:" in m for m in messages(out_d))
    assert WARNING_RE.search(out_d) is not None
    assert "Done. exit=0 (success)" in out_d

    # ---- --quiet after the subcommand: only WARNING + plain summary ----------
    f_q = make_permanent_failure_fixture(tmp_path, "library-warn-quiet")
    patch_sync_adapters(monkeypatch, f_q.fx)
    rc_q, out_q, err_q = run_main(capsys, ["sync", "--quiet", "--root", str(f_q.root)])
    assert rc_q == EXIT_OK, (out_q, err_q)
    assert err_q == ""
    entries_q = log_entries(out_q)
    assert [lvl for lvl, _ in entries_q] == ["WARNING", "WARNING"], entries_q
    warning_line = next(line for line in out_q.splitlines() if TS_RE.match(line))
    assert WARNING_RE.match(warning_line), warning_line
    assert "Permanent download failure for Gone [VGONE] (private): Private video" in warning_line
    assert entries_q[1][1] == "Unavailable: Gone [VGONE]: permanently unavailable: Private video"
    # INFO/progress suppressed entirely.
    for suppressed in (
        "Sync run ",
        "Processing root ",
        "Root " + str(f_q.root) + ": 1 configured URL(s)",
        "Inspecting source ",
        "Source ready:",
        "Planned ",
        "Starting download:",
        "Downloading audio:",
        "ReplayGain plan ",
        "cold state copy updated",
        "finished exit=",
    ):
        assert suppressed not in out_q, f"quiet mode leaked INFO text: {suppressed!r}\n{out_q}"
    # The plain summary + Done survive and come after the warning.
    assert "Root: " + str(f_q.root) in out_q
    assert "maintenance: replaygain=" in out_q
    assert "unavailable" in out_q and "VGONE" in out_q
    assert "Done. exit=0 (success)" in out_q
    assert_last_line(out_q, "Done. exit=0 (success)")
    warn_idx = next(i for i, l in enumerate(out_q.splitlines()) if TS_RE.match(l))
    done_idx = next(i for i, l in enumerate(out_q.splitlines()) if l == "Done. exit=0 (success)")
    assert warn_idx < done_idx
    assert "Traceback" not in out_q + err_q

    # ---- -q before the subcommand on a clean run: zero log lines -------------
    f_clean = make_sync_fixture(tmp_path, "library-quiet-clean")
    patch_sync_adapters(monkeypatch, f_clean.fx)
    rc_c, out_c, err_c = run_main(capsys, ["-q", "sync", "--root", str(f_clean.root)])
    assert rc_c == EXIT_OK, (out_c, err_c)
    assert err_c == ""
    assert_no_log_lines(out_c)
    assert "Done. exit=0 (success)" in out_c
    assert "maintenance: replaygain=ok" in out_c
    assert any(kind in out_c for kind in ("Saved ", "- saved:")) or "L1" in out_c
    assert_last_line(out_c, "Done. exit=0 (success)")


def test_sync_source_inspection_failure_logs_warning_and_summary_reports_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    reset_cli_env(monkeypatch, tmp_path)
    f = make_source_failure_fixture(tmp_path, "library-source-fail")
    patch_sync_adapters(monkeypatch, f.fx)

    rc, out, err = run_main(capsys, ["sync", "--root", str(f.root)])

    assert err == "", f"run logs belong on stdout: {err!r}"
    assert "Traceback" not in out + err
    assert rc in {EXIT_OK, EXIT_PARTIAL_FAILURE}, (rc, out)
    entries = log_entries(out)
    warnings = [(lvl, msg) for lvl, msg in entries if lvl == "WARNING"]
    assert any(
        f"Source inspection failed for {f.url}" in msg and "simulated source outage" in msg
        for _, msg in warnings
    ), f"missing source inspection WARNING: {warnings}\n{out}"
    assert any(msg.startswith("Sync run ") for _, msg in entries)
    assert any("configured URL(s)" in msg for _, msg in entries)
    assert "Root: " + str(f.root) in out
    assert "ERROR " + f.url in out or "error:" in out
    assert "Done. exit=" + str(rc) in out
    descriptions = {EXIT_OK: "success", EXIT_PARTIAL_FAILURE: "one or more tracks or sources could not be processed"}
    assert_last_line(out, f"Done. exit={rc} ({descriptions[rc]})")


def test_configured_secrets_never_appear_in_sync_console_logs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    reset_cli_env(monkeypatch, tmp_path)
    f = make_sync_fixture(tmp_path, "library-secrets")
    patch_sync_adapters(monkeypatch, f.fx)
    # Every secret-bearing setting the service can hold: notification password,
    # yt-dlp PO token, cookies file (path + value), and Navidrome credentials.
    po_token = "SUPER-SECRET-PO-TOKEN-4a7f"
    ntfy_pass = "SUPER-SECRET-NTFY-PASS-8b2e"
    cookie_value = "SUPER-SECRET-COOKIE-VALUE-9c1d"
    navi_pass = "SUPER-SECRET-NAVI-PASS-2d6c"
    navi_salt = "SUPER-SECRET-SALT-6e0b"
    cookie_file = tmp_path / "cookies-secret.txt"
    cookie_file.write_text(
        "# Netscape HTTP Cookie File\n"
        f".example.com\tTRUE\t/\tTRUE\t0\tSID\t{cookie_value}\n",
        encoding="utf-8",
    )
    env = {
        "NTFY_URL": "http://ntfy.test.invalid",
        "NTFY_USER": "ntfy-user",
        "NTFY_PASSWORD": ntfy_pass,
        "YTDL_PO_TOKEN": po_token,
        "YTDL_COOKIES": str(cookie_file),
        "NAVI_URL": "http://navi.test.invalid:4533",
        "NAVI_USER": "navi-user",
        "NAVI_PASS": navi_pass,
        "SALT": navi_salt,
        "NAVI_PATH_MAP": f"/music={f.root}",
    }
    for key, value in env.items():
        monkeypatch.setenv(key, value)

    rc, out, err = run_main(capsys, ["sync", "--root", str(f.root)])

    assert rc == EXIT_OK, (out, err)
    assert err == ""
    assert "Traceback" not in out + err
    # Sanity: the run really logged its notification and pipeline milestones.
    assert "Sending ntfy notification: Downloaded 1 song" in out
    assert "ntfy notification sent: Downloaded 1 song" in out
    assert "Saved Log Song One [L1] -> " in out
    for secret in (po_token, ntfy_pass, cookie_value, str(cookie_file), navi_pass, navi_salt):
        assert secret not in out, f"secret leaked to stdout console log: {secret!r}"
        assert secret not in err, f"secret leaked to stderr: {secret!r}"
    # Cookie content/values never appear; neither do the settings' repr forms.
    assert "cookies-secret" not in out
    assert "SUPER-SECRET" not in out + err


# ===========================================================================
# 4) YTM_SYNC_LOG_LEVEL env + flag override matrix
# ===========================================================================


def test_sync_log_level_env_matrix_and_flag_overrides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    reset_cli_env(monkeypatch, tmp_path)

    def run(name: str, *, env_level: str | None = None, args_prefix: list[str] | None = None, permanent: bool = False):
        if permanent:
            f = make_permanent_failure_fixture(tmp_path, name)
        else:
            f = make_sync_fixture(tmp_path, name)
        patch_sync_adapters(monkeypatch, f.fx)
        if env_level is None:
            monkeypatch.delenv("YTM_SYNC_LOG_LEVEL", raising=False)
        else:
            monkeypatch.setenv("YTM_SYNC_LOG_LEVEL", env_level)
        argv = ["sync", "--root", str(f.root)]
        if args_prefix:
            argv = [*args_prefix, *argv]
        rc, out, err = run_main(capsys, argv)
        return rc, out, err, f

    # --- env off (and aliases) -> no log lines at all; summary/Done still there
    for idx, value in enumerate(["off", "OFF", "none", "silent", "disabled"]):
        rc, out, err, f = run("library-env-off-" + str(idx), env_level=value)
        assert rc == EXIT_OK, (value, out, err)
        assert err == "", (value, err)
        assert_no_log_lines(out), f"env {value}: unexpected log lines {log_entries(out)}"
        assert "maintenance: replaygain=ok" in out
        assert "Done. exit=0 (success)" in out
        assert_last_line(out, "Done. exit=0 (success)")
        assert (f.root / f.rels["L1"]).is_file()

    # --- env debug (+ alias verbose) -> DEBUG lines without any flag ----------
    for idx, value in enumerate(["debug", "DEBUG", "verbose"]):
        rc, out, err, f = run("library-env-debug-" + str(idx), env_level=value)
        assert rc == EXIT_OK, (value, out, err)
        assert err == ""
        seen = set(levels(out))
        assert seen == {"DEBUG", "INFO"}, (value, seen)
        msgs = messages(out)
        assert any("Opus encode complete: L1 (" in m for m in msgs)
        assert any(f"Root {f.root}: acquired job lock " in m for m in msgs)
        assert any("Sync run " in m and "writable; 1 root(s): " in m for m in msgs)
        assert "Done. exit=0 (success)" in out

    # --- env warning (+ aliases quiet/warn) on warning scenario: only WARNING -
    for idx, value in enumerate(["warning", "WARNING", "quiet", "warn"]):
        rc, out, err, f = run("library-env-warning-" + str(idx), env_level=value, permanent=True)
        assert rc == EXIT_OK, (value, out, err)
        assert err == ""
        assert set(levels(out)) == {"WARNING"}, (value, levels(out))
        assert any("Permanent download failure for Gone [VGONE]" in m for m in messages(out))
        assert "Sync run " not in out and "Planned " not in out
        assert "Done. exit=0 (success)" in out
        assert "unavailable" in out
        assert_last_line(out, "Done. exit=0 (success)")

    # --- env error on clean run: no info/warning lines (nothing at ERROR) -----
    rc, out, err, f = run("library-env-error-clean", env_level="error")
    assert rc == EXIT_OK, (out, err)
    assert err == ""
    assert_no_log_lines(out)
    assert "Done. exit=0 (success)" in out

    # --- flags override env: env debug + --quiet -> no DEBUG/INFO lines ------
    rc, out, err, f = run("library-env-debug-flag-quiet", env_level="debug", args_prefix=["--quiet"])
    assert rc == EXIT_OK, (out, err)
    assert err == ""
    assert_no_log_lines(out)
    assert "Sync run " not in out and "Opus encode complete" not in out
    assert "maintenance: replaygain=ok" in out and "Done. exit=0 (success)" in out
    assert_last_line(out, "Done. exit=0 (success)")

    # --- env off + --verbose -> full DEBUG + INFO -----------------------------
    rc, out, err, f = run("library-env-off-flag-verbose", env_level="off", args_prefix=["--verbose"])
    assert rc == EXIT_OK, (out, err)
    assert err == ""
    assert set(levels(out)) == {"DEBUG", "INFO"}, levels(out)
    msgs = messages(out)
    assert any("Opus encode complete: L1 (" in m for m in msgs)
    assert any("Sync run " in m and "writable; 1 root(s): " in m for m in msgs)
    assert "Done. exit=0 (success)" in out

    # --- env warning + -v (after subcommand) -> DEBUG/INFO win ----------------
    f = make_sync_fixture(tmp_path, "library-env-warning-flag-verbose")
    patch_sync_adapters(monkeypatch, f.fx)
    monkeypatch.setenv("YTM_SYNC_LOG_LEVEL", "warning")
    rc, out, err = run_main(capsys, ["sync", "-v", "--root", str(f.root)])
    assert rc == EXIT_OK, (out, err)
    assert err == ""
    seen = set(levels(out))
    assert seen == {"DEBUG", "INFO"}, seen
    assert any("ReplayGain batch succeeded" in m for m in messages(out))
    assert "Done. exit=0 (success)" in out


# ===========================================================================
# 5) Invalid env + conflicting flags: clean ConfigError exit 12 on stderr
# ===========================================================================


def test_invalid_env_and_conflicting_flags_are_clean_config_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    reset_cli_env(monkeypatch, tmp_path)
    f = make_sync_fixture(tmp_path, "library-bad-config")
    patch_sync_adapters(monkeypatch, f.fx)

    # ---- invalid YTM_SYNC_LOG_LEVEL (sync) -----------------------------------
    monkeypatch.setenv("YTM_SYNC_LOG_LEVEL", "loud")
    rc, out, err = run_main(capsys, ["sync", "--root", str(f.root)])
    assert rc == EXIT_CONFIG_ERROR, (rc, out, err)
    assert out == "", f"config errors must not print a report/summary on stdout: {out!r}"
    assert err.startswith("ERROR: "), err
    assert "YTM_SYNC_LOG_LEVEL must be one of: debug, info, warning, error, off; got 'loud'" in err
    assert "Traceback" not in err
    assert_no_log_lines(out + err)
    # Fails before doing any work: no audio/logs/state created, download not attempted.
    assert f.yt.download_calls == [] and f.yt.inspect_calls == []
    assert list(f.root.iterdir()) == [f.root / "urls.txt"]

    # ---- invalid env is ALWAYS a config error, even with --verbose/--quiet ---
    # (Flags override a valid env level, but they must not mask an invalid env.)
    for argv in (
        ["--verbose", "sync", "--root", str(f.root)],
        ["sync", "-v", "--root", str(f.root)],
        ["--quiet", "sync", "--root", str(f.root)],
        ["sync", "-q", "--root", str(f.root)],
    ):
        rc, out, err = run_main(capsys, argv)
        assert rc == EXIT_CONFIG_ERROR, (argv, rc, out, err)
        assert out == "", f"{argv}: invalid env must not produce stdout summary: {out!r}"
        assert err.startswith("ERROR: "), (argv, err)
        assert "YTM_SYNC_LOG_LEVEL must be one of: debug, info, warning, error, off; got 'loud'" in err, (argv, err)
        assert "Traceback" not in err
        assert_no_log_lines(out + err)
        assert f.yt.download_calls == [] and f.yt.inspect_calls == []
        assert list(f.root.iterdir()) == [f.root / "urls.txt"]

    # ---- invalid env for inventory: stdout stays empty, stderr is the error ----
    rc, out, err = run_main(
        capsys, ["inventory", "--json", "--root", str(f.root)]
    )
    assert rc == EXIT_CONFIG_ERROR, (rc, out, err)
    assert out == "", f"inventory config error must not emit JSON/report on stdout: {out!r}"
    assert "ERROR: YTM_SYNC_LOG_LEVEL must be one of: debug, info, warning, error, off; got 'loud'" in err
    assert "Traceback" not in err
    assert_no_log_lines(out + err)

    # ---- conflicting --verbose + --quiet in all positions --------------------
    monkeypatch.delenv("YTM_SYNC_LOG_LEVEL", raising=False)
    for argv in (
        ["--verbose", "--quiet", "sync", "--root", str(f.root)],
        ["-q", "sync", "-v", "--root", str(f.root)],
        ["sync", "--verbose", "--quiet", "--root", str(f.root)],
        ["sync", "-v", "-q", "--root", str(f.root)],
    ):
        rc, out, err = run_main(capsys, argv)
        assert rc == EXIT_CONFIG_ERROR, (argv, rc, out, err)
        assert out == "", f"{argv}: config error wrote to stdout: {out!r}"
        assert err.startswith("ERROR: "), (argv, err)
        assert "--verbose and --quiet cannot be combined" in err, (argv, err)
        assert "Traceback" not in err
        assert_no_log_lines(out + err)
        assert f.yt.download_calls == [] and f.yt.inspect_calls == []
    assert list(f.root.iterdir()) == [f.root / "urls.txt"]
    # A clean run immediately afterwards still works (no poisoned logging state).
    rc, out, err = run_main(capsys, ["sync", "--root", str(f.root)])
    assert rc == EXIT_OK, (out, err)
    assert err == ""
    assert any("Sync run " in m for m in messages(out))
    assert f.root.joinpath(f.rels["L1"]).is_file()


# ===========================================================================
# 6) Inventory: logs only on stderr; stdout text and --json stay pure
# ===========================================================================


def test_inventory_cli_logs_to_stderr_only_and_keeps_stdout_text_and_json_pure(
    tmp_path: Path,
) -> None:
    root = tmp_path / "library-inventory"
    seed = seed_playlist(
        root,
        [
            {"video_id": "I1", "title": "Inventory One"},
            {"video_id": "I2", "title": "Inventory Two"},
        ],
        playlist_title="Inventory Mix",
    )
    state_db = root / ".ytm-sync" / "state.sqlite3"
    assert state_db.is_file()

    # ---- default text report: stdout pure, INFO logs on stderr ---------------
    proc_text = run_cli(tmp_path, ["inventory", "--root", str(root)])
    assert proc_text.returncode == EXIT_OK, f"stdout:\n{proc_text.stdout}\nstderr:\n{proc_text.stderr}"
    assert "Traceback" not in proc_text.stderr
    assert_no_log_lines(proc_text.stdout)
    assert "Inventory audit" not in proc_text.stdout
    assert "INFO " not in proc_text.stdout and "DEBUG " not in proc_text.stdout
    assert proc_text.stdout.strip(), "inventory text report was empty"
    assert str(root) in proc_text.stdout
    assert "Inventory One.opus" in proc_text.stdout and "Inventory Two.opus" in proc_text.stdout
    entries = log_entries(proc_text.stderr)
    assert [lvl for lvl, _ in entries] == ["INFO", "INFO"], proc_text.stderr
    assert all(INFO_RE.match(line) for line in proc_text.stderr.splitlines() if TS_RE.match(line))
    assert entries[0][1] == f"Inventory audit (always read-only): 1 root(s): {root}"
    assert entries[1][1] == "Inventory audit complete: roots=1, errors=0"
    # The report is plain stdout, not timestamped log lines.
    assert proc_text.stdout.rstrip().splitlines()[-1] != "" and not TS_RE.match(proc_text.stdout.splitlines()[0])

    # ---- --json: json.loads(stdout) passes, logs still on stderr -------------
    proc_json = run_cli(tmp_path, ["inventory", "--json", "--root", str(root)])
    assert proc_json.returncode == EXIT_OK, proc_json.stderr
    assert_no_log_lines(proc_json.stdout)
    data = json.loads(proc_json.stdout)  # pure JSON on stdout
    assert data["ok"] is True and data["read_only"] is True
    assert data["roots"][0]["state_path"] == str(state_db)
    assert [lvl for lvl, _ in log_entries(proc_json.stderr)] == ["INFO", "INFO"]
    # The text report contains no JSON/timestamp contamination either.
    assert proc_json.stdout.lstrip().startswith("{")

    # ---- verbose before subcommand: DEBUG goes to stderr, not stdout ---------
    proc_v = run_cli(tmp_path, ["-v", "inventory", "--json", "--root", str(root)])
    assert proc_v.returncode == EXIT_OK, proc_v.stderr
    data_v = json.loads(proc_v.stdout)
    assert data_v["ok"] is True
    assert_no_log_lines(proc_v.stdout)
    assert "DEBUG" not in proc_v.stdout and "Inventory root" not in proc_v.stdout
    entries_v = log_entries(proc_v.stderr)
    # INFO start -> DEBUG read-only snapshot -> DEBUG per-root summary -> INFO complete
    assert [lvl for lvl, _ in entries_v] == ["INFO", "DEBUG", "DEBUG", "INFO"], entries_v
    assert entries_v[0][1] == f"Inventory audit (always read-only): 1 root(s): {root}"
    assert entries_v[1][1] == f"State read-only: snapshotting {state_db}"
    assert entries_v[2][1] == f"Inventory root {root}: status=ok entries=2 state_path={state_db}"
    assert entries_v[3][1] == "Inventory audit complete: roots=1, errors=0"
    for line in proc_v.stderr.splitlines():
        if TS_RE.match(line):
            assert INFO_RE.match(line) or DEBUG_RE.match(line), line

    # ---- --quiet after subcommand: stderr completely empty, JSON still pure ---
    proc_q = run_cli(tmp_path, ["inventory", "--quiet", "--json", "--root", str(root)])
    assert proc_q.returncode == EXIT_OK, proc_q.stderr
    assert proc_q.stderr == "", f"quiet inventory must not log to stderr: {proc_q.stderr!r}"
    assert json.loads(proc_q.stdout)["ok"] is True
    assert_no_log_lines(proc_q.stdout)

    # ---- env off: stderr empty; env warning on a clean inventory: no logs ----
    proc_off = run_cli(
        tmp_path,
        ["inventory", "--json", "--root", str(root)],
        extra_env={"YTM_SYNC_LOG_LEVEL": "off"},
    )
    assert proc_off.returncode == EXIT_OK, proc_off.stderr
    assert proc_off.stderr == "", proc_off.stderr
    assert json.loads(proc_off.stdout)["ok"] is True
    proc_warn = run_cli(
        tmp_path,
        ["inventory", "--root", str(root)],
        extra_env={"YTM_SYNC_LOG_LEVEL": "warning"},
    )
    assert proc_warn.returncode == EXIT_OK, proc_warn.stderr
    assert proc_warn.stderr == "", f"clean inventory at warning level should not log: {proc_warn.stderr!r}"
    assert_no_log_lines(proc_warn.stdout)
    assert "Inventory One.opus" in proc_warn.stdout and "Inventory Two.opus" in proc_warn.stdout

    # ---- audit alias behaves like inventory (logs stderr, pure JSON stdout) ---
    proc_audit = run_cli(tmp_path, ["audit", "--json", "--root", str(root)])
    assert proc_audit.returncode == EXIT_OK, proc_audit.stderr
    assert json.loads(proc_audit.stdout)["ok"] is True
    assert_no_log_lines(proc_audit.stdout)
    assert [lvl for lvl, _ in log_entries(proc_audit.stderr)] == ["INFO", "INFO"]


# ===========================================================================
# 7) Requeue CLI: INFO on stdout, quiet suppresses it, not-found WARNING kept
# ===========================================================================


def test_requeue_cli_info_logs_stdout_mirror_log_quiet_and_not_found_warning(
    tmp_path: Path,
) -> None:
    root = tmp_path / "library-requeue-log"
    seed = seed_playlist(
        root,
        [
            {"video_id": "Q1", "title": "Queue One"},
            {"video_id": "Q2", "title": "Queue Two"},
        ],
        playlist_title="Queue Mix",
    )
    rels = seed.paths
    # Tombstones live in the seeded (cold) DB; state_dir starts empty, so the
    # writable requeue bootstraps active from the in-library cold copy.
    with StateStore.open(root, read_only=False) as store:
        store.record_tombstone("Q1", relative_path=rels["Q1"], reason="navidrome_delete")
        store.record_tombstone("Q2", relative_path=rels["Q2"], reason="navidrome_delete")
    state_dir = tmp_path / "host-state-requeue"
    cold = root / ".ytm-sync" / "state.sqlite3"
    env = {"YTM_SYNC_STATE_DIR": str(state_dir)}

    # ---- default: timestamped INFO on stdout, pure summary + Done, stderr empty
    proc = run_cli(tmp_path, ["requeue", "Q1", "--root", str(root)], extra_env=env)
    assert proc.returncode == EXIT_OK, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert proc.stderr == "", f"requeue logs must go to stdout: {proc.stderr!r}"
    assert "Traceback" not in proc.stdout + proc.stderr
    entries = log_entries(proc.stdout)
    assert [lvl for lvl, _ in entries] == ["INFO"] * len(entries) and entries, entries
    assert all(INFO_RE.match(line) for line in proc.stdout.splitlines() if TS_RE.match(line))
    msgs = [m for _, m in entries]
    assert msgs[0] == f"Requeue job: video_ids=Q1; roots={root}"
    assert f"Root {root}: requeue state loaded from {state_db_path(root, state_dir)}" in msgs
    assert f"Requeued Q1 [{root}]: was tombstoned; eligible for download on next sync" in msgs
    assert f"Root {root}: cold state copy updated -> {cold}" in msgs
    # Plain summary after the logs.
    assert "Requeue" in proc.stdout
    assert f"  - requeued: Q1 in {root} [was tombstoned] (eligible for download on next sync)" in proc.stdout
    assert "Done. exit=0 (success)" in proc.stdout
    assert_last_line(proc.stdout, "Done. exit=0 (success)")
    last_log_idx = max(i for i, line in enumerate(proc.stdout.splitlines()) if TS_RE.match(line))
    req_idx = next(i for i, line in enumerate(proc.stdout.splitlines()) if line.startswith("Requeue"))
    assert last_log_idx < req_idx
    # State: active was bootstrapped and cleared; cold re-mirrored and cleared Q1.
    with StateStore.open(root, read_only=True, state_dir=state_dir) as active:
        assert active.integrity_check() == []
        assert active.get_item("Q1") is None and active.get_item("Q2").state is ItemState.TOMBSTONED
    with StateStore.open(root, read_only=True) as cold_store:
        assert cold_store.get_item("Q1") is None
        assert cold_store.get_item("Q2").state is ItemState.TOMBSTONED

    # ---- --quiet after subcommand: no INFO log lines, summary + Done remain ---
    proc_q = run_cli(tmp_path, ["requeue", "Q2", "--quiet", "--root", str(root)], extra_env=env)
    assert proc_q.returncode == EXIT_OK, f"stdout:\n{proc_q.stdout}\nstderr:\n{proc_q.stderr}"
    assert proc_q.stderr == ""
    assert_no_log_lines(proc_q.stdout)
    assert "Requeue job" not in proc_q.stdout and "cold state copy updated" not in proc_q.stdout
    assert f"  - requeued: Q2 in {root} [was tombstoned]" in proc_q.stdout
    assert "Done. exit=0 (success)" in proc_q.stdout
    assert_last_line(proc_q.stdout, "Done. exit=0 (success)")
    with StateStore.open(root, read_only=True, state_dir=state_dir) as active:
        assert active.get_item("Q2") is None
    with StateStore.open(root, read_only=True) as cold_store:
        assert cold_store.get_item("Q2") is None

    # ---- -q before subcommand on a not-found id: WARNING survives, INFO not --
    proc_nf = run_cli(tmp_path, ["-q", "requeue", "NO-SUCH", "--root", str(root)], extra_env=env)
    assert proc_nf.returncode == EXIT_PARTIAL_FAILURE, f"stdout:\n{proc_nf.stdout}\nstderr:\n{proc_nf.stderr}"
    assert proc_nf.stderr == ""
    entries_nf = log_entries(proc_nf.stdout)
    assert [lvl for lvl, _ in entries_nf] == ["WARNING"], entries_nf
    warning_line = next(line for line in proc_nf.stdout.splitlines() if TS_RE.match(line))
    assert WARNING_RE.match(warning_line), warning_line
    assert f"Requeue NO-SUCH [{root}]: not found (no state entry)" in warning_line
    for suppressed in ("Requeue job:", "requeue state loaded from", "cold state copy updated"):
        assert suppressed not in proc_nf.stdout
    assert f"  - not_found: NO-SUCH in {root} (no state entry)" in proc_nf.stdout
    assert "Done. exit=10 (one or more tracks or sources could not be processed)" in proc_nf.stdout
    assert_last_line(proc_nf.stdout, "Done. exit=10 (one or more tracks or sources could not be processed)")


# ===========================================================================
# 8) Control CLI: start/deletion/cleanup/mirror/finish INFO logs, debug names,
#    secrets redacted
# ===========================================================================


def test_control_cli_logs_deletion_flow_on_stdout_debug_and_redacts_secrets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    reset_cli_env(monkeypatch, tmp_path)
    root = tmp_path / "library-control-log"
    seed = seed_playlist(
        root,
        [
            {"video_id": "C1", "title": "Control One"},
            {"video_id": "C2", "title": "Control Two"},
        ],
        playlist_title="Control Mix",
    )
    rels = seed.paths
    missing_rel = rels["C1"]
    state_dir = tmp_path / "host-state-control"
    navi = navidrome_env([root])
    navi_pass = "SUPER-SECRET-NAVI-PASS-9f3a"
    navi_salt = "SUPER-SECRET-SALT-7c2b"
    navi.update({"NAVI_PASS": navi_pass, "SALT": navi_salt})
    for key, value in navi.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setenv("YTM_SYNC_STATE_DIR", str(state_dir))
    subsonic = FakeSubsonic(
        {
            "del1": {
                "name": "del",
                "entries": [navidrome_entry("song-c1", "/music/org/" + missing_rel, title="Control One")],
            }
        }
    )
    monkeypatch.setattr(controls_module, "SubsonicClient", lambda *args, **kwargs: subsonic)
    monkeypatch.setattr(controls_module, "default_adapters", lambda settings: seed.fakes.adapters())

    cold = root / ".ytm-sync" / "state.sqlite3"
    rc, out, err = run_main(capsys, ["control", "--root", str(root)])

    assert rc == EXIT_OK, (out, err)
    assert err == "", f"control logs must go to stdout: {err!r}"
    assert "Traceback" not in out + err
    entries = log_entries(out)
    assert [lvl for lvl, _ in entries] == ["INFO"] * len(entries) and entries, entries
    assert all(INFO_RE.match(line) for line in out.splitlines() if TS_RE.match(line))
    msgs = [m for _, m in entries]
    full = "\n".join(msgs)

    def expect(fragment: str) -> None:
        assert fragment in full, f"missing INFO log: {fragment!r}\n--- logs ---\n{full}"

    assert any(m.startswith("Control job ") and "writable; roots: " + str(root) in m for m in msgs), full
    expect("Fetching Navidrome playlist headers ...")
    expect("Navidrome playlists: total=1 del=1 spoticheck=0")
    expect("Control snapshots: del playlists=1 entries=1; spoticheck playlists=0 entries=0")
    expect("Deletion candidates: 1 valid across 1 root(s); 0 pre-validation failure(s)")
    expect(f"Processing deletions for root {root} ...")
    expect(f"Root {root}: processing deletion candidates=1 (state={state_db_path(root, state_dir)})")
    assert re.search(
        r"Deleting track 'Control One' \[del\] from playlist '[^']+': /music/org/.+ -> .+ \(video=C1\)",
        full,
    ), full
    expect(f"Navidrome playlist entry removed: Control One [C1] from 'del' (index 0)")
    expect(f"Tombstoned Control One [C1] at {missing_rel}")
    assert re.search(
        r"Quarantined Control One \[C1\]: " + re.escape(missing_rel) + r" -> \S+trash",
        full,
    ), full
    expect(f"Root {root}: regenerated 1 playlist(s) after deletion phase")
    expect("Sync trigger check: spoticheck entries=0, force_sync=False, trigger=False")
    expect(f"Root {root}: cold state copy updated -> {cold}")
    assert re.search(
        r"Control job \S+ finished: exit=0 \(deleted=1, failed_deletions=0, "
        r"spoticheck_removed=0, spoticheck_outcomes=0\)",
        full,
    ), full
    # Summary and Done are plain stdout, after all log lines.
    assert f"Navidrome control run " in out
    assert "deleted: /music/org/" in out
    assert "Done. exit=0 (success)" in out
    assert_last_line(out, "Done. exit=0 (success)")
    last_log_idx = max(i for i, line in enumerate(out.splitlines()) if TS_RE.match(line))
    done_idx = next(i for i, line in enumerate(out.splitlines()) if line == "Done. exit=0 (success)")
    assert last_log_idx < done_idx
    # Deletion really happened; cold state is mirrored and consistent.
    assert not (root / missing_rel).exists()
    trash = [p for p in (root / ".ytm-sync" / "trash").iterdir() if p.is_file()]
    assert len(trash) == 1
    assert trash[0].is_file()
    with StateStore.open(root, read_only=True, state_dir=state_dir) as active:
        assert active.get_item("C1").state is ItemState.TOMBSTONED
        assert active.get_item("C2").state is ItemState.READY
    with StateStore.open(root, read_only=True) as cold_store:
        assert cold_store.get_item("C1").state is ItemState.TOMBSTONED
        assert cold_store.get_item("C2").state is ItemState.READY
    # No configured secrets in the console output.
    for secret in (navi_pass, navi_salt, "qa-not-a-real-password"):
        assert secret not in out, f"secret leaked to stdout: {secret!r}"
        assert secret not in err, f"secret leaked to stderr: {secret!r}"
    assert "<redacted>" not in out  # nothing secret-bearing was even printed

    # ---- --verbose after subcommand: DEBUG playlist names + roots inspected ---
    rc_v, out_v, err_v = run_main(capsys, ["control", "--verbose", "--root", str(root)])
    assert rc_v == EXIT_OK, (out_v, err_v)
    assert err_v == ""
    entries_v = log_entries(out_v)
    levels_v = [lvl for lvl, _ in entries_v]
    assert "DEBUG" in levels_v and "INFO" in levels_v, levels_v
    debug_msgs = [m for lvl, m in entries_v if lvl == "DEBUG"]
    info_msgs = [m for lvl, m in entries_v if lvl == "INFO"]
    assert any("Navidrome playlist names: del[del1]" in m for m in debug_msgs), debug_msgs
    assert any(
        f"Control roots to inspect for deletion/cleanup: {root}" in m for m in debug_msgs
    ), debug_msgs
    assert any(m.startswith("Control job ") and "writable; roots: " in m for m in info_msgs)
    assert any("Deletion candidates: 0 valid across 0 root(s)" in m for m in info_msgs), info_msgs
    assert "%(asctime)s" not in out_v
    for secret in (navi_pass, navi_salt, "qa-not-a-real-password"):
        assert secret not in out_v and secret not in err_v
    assert "Done. exit=0 (success)" in out_v
    assert_last_line(out_v, "Done. exit=0 (success)")


# ===========================================================================
# 9) Mirror failures: ERROR line on stdout + summary error + nonzero exit
# ===========================================================================


def test_mirror_failure_logs_error_on_stdout_and_nonzero_exit_for_sync_control_requeue(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    reset_cli_env(monkeypatch, tmp_path)
    state_dir = tmp_path / "host-state-fail"
    monkeypatch.setenv("YTM_SYNC_STATE_DIR", str(state_dir))
    fail_text = "simulated cold mirror failure"

    def failing_mirror(root_arg, state_dir_arg=None, **kwargs):
        raise OSError(fail_text)

    # ---- sync: ACTIVE state committed, mirror raises -> ERROR log + exit 13 ---
    f = make_sync_fixture(tmp_path, "library-mirror-fail-sync")
    patch_sync_adapters(monkeypatch, f.fx)
    monkeypatch.setattr(sync_module, "mirror_cold_state", failing_mirror)

    rc, out, err = run_main(capsys, ["sync", "-q", "--root", str(f.root)])

    assert rc == EXIT_ROOT_FAILURE, (out, err)
    assert err == "", f"run ERROR logs stay on stdout: {err!r}"
    assert "Traceback" not in out + err
    entries = log_entries(out)
    assert [lvl for lvl, _ in entries] == ["ERROR"], entries
    error_line = next(line for line in out.splitlines() if TS_RE.match(line))
    assert ERROR_RE.match(error_line), error_line
    assert f"Root {f.root}: cold state mirror failed: {fail_text}" in error_line
    assert "Sync run " not in out and "Opus encode complete" not in out  # quiet suppresses INFO
    # Summary reports the mirror failure as a root error and the exit code.
    assert f"Root: {f.root}" in out
    assert f"error: cold state backup failed: {fail_text}" in out
    assert "exit code: 13" in out
    assert "Done. exit=13 (one or more library roots could not be processed)" in out
    assert_last_line(out, "Done. exit=13 (one or more library roots could not be processed)")
    # Active remains authoritative and holds the completed work; cold copy absent.
    active = state_db_path(f.root, state_dir)
    assert active.is_file()
    with StateStore.open(f.root, read_only=True, state_dir=state_dir) as store:
        assert store.integrity_check() == []
        assert store.get_item("L1").state is ItemState.READY
        assert store.get_local_file("L1").relative_path == f.rels["L1"]
    assert (f.root / f.rels["L1"]).is_file()
    assert not (f.root / ".ytm-sync" / "state.sqlite3").exists()
    assert not (f.root / ".ytm-sync" / "locks").exists()
    assert len(list((f.root / ".ytm-sync" / "runs").glob("*.json"))) == 1

    # ---- control: deletion completes, mirror raises -> ERROR log + exit 13 ---
    ctrl_root = tmp_path / "library-mirror-fail-control"
    seed = seed_playlist(
        ctrl_root,
        [
            {"video_id": "M1", "title": "Mirror One"},
            {"video_id": "M2", "title": "Mirror Two"},
        ],
        playlist_title="Mirror Mix",
    )
    m1_rel = seed.paths["M1"]
    cold_ctrl = ctrl_root / ".ytm-sync" / "state.sqlite3"
    cold_ctrl_before = cold_ctrl.read_bytes()
    navi = navidrome_env([ctrl_root])
    for key, value in navi.items():
        monkeypatch.setenv(key, value)
    subsonic = FakeSubsonic(
        {
            "del1": {
                "name": "del",
                "entries": [navidrome_entry("song-m1", "/music/org/" + m1_rel, title="Mirror One")],
            }
        }
    )
    monkeypatch.setattr(controls_module, "SubsonicClient", lambda *args, **kwargs: subsonic)
    monkeypatch.setattr(controls_module, "default_adapters", lambda settings: seed.fakes.adapters())
    monkeypatch.setattr(controls_module, "mirror_cold_state", failing_mirror)

    rc_c, out_c, err_c = run_main(capsys, ["control", "--quiet", "--root", str(ctrl_root)])

    assert rc_c == EXIT_ROOT_FAILURE, (out_c, err_c)
    assert err_c == ""
    entries_c = log_entries(out_c)
    assert [lvl for lvl, _ in entries_c] == ["ERROR"], entries_c
    error_line_c = next(line for line in out_c.splitlines() if TS_RE.match(line))
    assert ERROR_RE.match(error_line_c), error_line_c
    assert f"Root {ctrl_root}: cold state mirror failed: {fail_text}" in error_line_c
    assert "Control job " not in out_c and "Fetching Navidrome" not in out_c  # quiet: no INFO
    assert f"error: {ctrl_root}: cold state backup failed: OSError: {fail_text}" in out_c
    assert "Done. exit=13 (one or more library roots could not be processed)" in out_c
    assert_last_line(out_c, "Done. exit=13 (one or more library roots could not be processed)")
    # Deletion committed to ACTIVE (tombstone + quarantine) while cold stayed old.
    assert not (ctrl_root / m1_rel).exists()
    trash = [p for p in (ctrl_root / ".ytm-sync" / "trash").iterdir() if p.is_file()]
    assert len(trash) == 1
    with StateStore.open(ctrl_root, read_only=True, state_dir=state_dir) as active:
        assert active.integrity_check() == []
        assert active.get_item("M1").state is ItemState.TOMBSTONED
        assert active.get_item("M2").state is ItemState.READY
    with StateStore.open(ctrl_root, read_only=True) as cold_store:
        assert cold_store.get_item("M1").state is ItemState.READY
        assert cold_store.get_item("M2").state is ItemState.READY
        assert cold_store.list_tombstones() == []
    assert cold_ctrl.read_bytes() == cold_ctrl_before
    # Control's Navidrome path map points at ctrl_root; drop it before running
    # the requeue CLI on a different root in the same process.
    for key in navi:
        monkeypatch.delenv(key, raising=False)

    # ---- requeue: active tombstone cleared, mirror raises -> ERROR log + 10 ---
    rq_root = tmp_path / "library-mirror-fail-requeue"
    seed_rq = seed_playlist(
        rq_root,
        [
            {"video_id": "R1", "title": "Requeue One"},
            {"video_id": "R2", "title": "Requeue Two"},
        ],
        playlist_title="Requeue Mix",
    )
    r1_rel = seed_rq.paths["R1"]
    with StateStore.open(rq_root, read_only=False) as store:
        store.record_tombstone("R1", relative_path=r1_rel, reason="navidrome_delete")
    cold_rq = rq_root / ".ytm-sync" / "state.sqlite3"
    cold_rq_before = cold_rq.read_bytes()
    monkeypatch.setattr(requeue_module, "mirror_cold_state", failing_mirror)

    rc_r, out_r, err_r = run_main(capsys, ["requeue", "R1", "--quiet", "--root", str(rq_root)])

    assert rc_r == EXIT_PARTIAL_FAILURE, (out_r, err_r)
    assert err_r == ""
    entries_r = log_entries(out_r)
    assert [lvl for lvl, _ in entries_r] == ["ERROR"], entries_r
    error_line_r = next(line for line in out_r.splitlines() if TS_RE.match(line))
    assert ERROR_RE.match(error_line_r), error_line_r
    assert f"Root {rq_root}: cold state mirror failed: {fail_text}" in error_line_r
    assert "Requeue job:" not in out_r and "cold state copy updated" not in out_r  # quiet: no INFO
    assert f"error: {rq_root}: cold state backup failed: OSError: {fail_text}" in out_r
    assert f"  - requeued: R1 in {rq_root} [was tombstoned]" in out_r
    assert "Done. exit=10 (one or more tracks or sources could not be processed)" in out_r
    assert_last_line(out_r, "Done. exit=10 (one or more tracks or sources could not be processed)")
    # Active cleared; cold copy still holds the old tombstone until a later mirror.
    with StateStore.open(rq_root, read_only=True, state_dir=state_dir) as active:
        assert active.get_item("R1") is None
        assert active.list_tombstones() == []
        assert active.get_item("R2").state is ItemState.READY
    with StateStore.open(rq_root, read_only=True) as cold_store:
        assert cold_store.get_item("R1").state is ItemState.TOMBSTONED
        assert cold_store.get_item("R2").state is ItemState.READY
    assert cold_rq.read_bytes() == cold_rq_before


# ===========================================================================
# 10) Read-only sync CLI: INFO logs on stdout, no files changed/created
# ===========================================================================


def test_readonly_sync_cli_emits_info_logs_and_creates_no_files(
    tmp_path: Path,
) -> None:
    root = tmp_path / "library-ro-log"
    seed = seed_playlist(
        root,
        [
            {"video_id": "RO1", "title": "Read Only One"},
            {"video_id": "RO2", "title": "Read Only Two"},
        ],
        playlist_title="Read Only Mix",
    )
    # No URLs -> no network in the real subprocess; the state/ledger are seeded.
    (root / "urls.txt").unlink()
    state_db = root / ".ytm-sync" / "state.sqlite3"
    before = snapshot_tree(root)
    log_before = (root / "current.log").read_bytes(), (root / "current.log").stat().st_mtime_ns

    proc = run_cli(tmp_path, ["sync", "--read-only", "--root", str(root)])

    assert proc.returncode == EXIT_OK, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert proc.stderr == "", f"read-only logs belong on stdout: {proc.stderr!r}"
    assert "Traceback" not in proc.stdout + proc.stderr
    entries = log_entries(proc.stdout)
    assert entries and set(levels(proc.stdout)) == {"INFO"}, levels(proc.stdout)
    assert all(INFO_RE.match(line) for line in proc.stdout.splitlines() if TS_RE.match(line))
    msgs = [m for _, m in entries]
    full = "\n".join(msgs)
    assert any(m.startswith("Sync run ") and "read-only plan (no files will be changed); 1 root(s): " in m for m in msgs), full
    assert f"Processing root {root} ..." in msgs
    assert f"Root {root}: state loaded ({state_db}) [read-only snapshot; nothing written]" in msgs, full
    assert f"Root {root}: no urls.txt; skipping source refresh and downloads" in msgs, full
    assert any(m.startswith(f"ReplayGain plan {root}: mode=incremental discovery=fast files=2") for m in msgs), full
    assert "ReplayGain read-only: planning only; rsgain will not be invoked" in msgs, full
    assert any(m.startswith(f"Root {root}: finished exit=0 (") for m in msgs), full
    assert any(m.startswith("Sync run ") and " finished: exit=0 (root exits: 0)" in m for m in msgs), full
    assert "cold state mirror" not in full and "cold state copy updated" not in full
    # Read-only banner + summary + Done: plain stdout, logs before summaries.
    assert proc.stdout.lstrip().startswith("READ-ONLY MODE: no files will be created, modified or deleted")
    assert "Root: " + str(root) + " (read-only: no files were changed)" in proc.stdout
    assert "maintenance: replaygain=ok (incremental; tracked=2, candidates=0, new=0, changed=0, scanned=0, failed=0, pruned=0) integrity=ok" in proc.stdout
    assert "Done. exit=0 (success) [read-only]" in proc.stdout
    assert_last_line(proc.stdout, "Done. exit=0 (success) [read-only]")
    last_log_idx = max(i for i, line in enumerate(proc.stdout.splitlines()) if TS_RE.match(line))
    assert last_log_idx < proc.stdout.splitlines().index("Done. exit=0 (success) [read-only]")
    # Nothing in the library changed: same tree, same DB/log bytes+mtime, no new files.
    diff = snapshot_diff(before, snapshot_tree(root))
    assert not diff, f"read-only sync CLI changed the library: {diff}"
    assert ((root / "current.log").read_bytes(), (root / "current.log").stat().st_mtime_ns) == log_before
    assert state_db.is_file()
    # Logging creates no files anywhere under the test tmp_path (only CLI temp dir
    # from the isolated subprocess environment is allowed and already existed).
    log_files = [p for p in tmp_path.rglob("*.log")]
    assert all(p.name == "current.log" for p in log_files), log_files
    assert not any(p.name in {"ytm_sync.log", "ytm-sync.log", "console.log"} for p in tmp_path.rglob("*"))
