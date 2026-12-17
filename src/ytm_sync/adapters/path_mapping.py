"""Map Navidrome-reported paths to local library paths and validate targets.

Path mapping is configuration-driven (``NAVI_PATH_MAP``); a POSIX identity
fallback is provided for roots whose configured path is itself POSIX.  Deletion
targets are confined to the mapped root and must be existing, regular,
non-symlink audio files.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

from ..config import PathMapping
from ..models import AUDIO_EXTENSIONS


class PathMappingError(ValueError):
    """The reported path cannot be mapped safely to a configured root."""


@dataclass(frozen=True, slots=True)
class ResolvedLocalPath:
    root: Path
    relative_path: str
    absolute_path: Path


@dataclass(frozen=True, slots=True)
class AudioTargetCheck:
    status: str  # ok | missing | unsafe | non_audio | root_unavailable
    error: str = ""
    path: Path | None = None
    relative_path: str = ""
    root: Path | None = None

    @property
    def ok(self) -> bool:
        return self.status == "ok"


def _norm_remote(path: str) -> str:
    if not path or "\x00" in path:
        raise PathMappingError("empty or NUL-containing reported path")
    if "\\" in path:
        raise PathMappingError("reported path must use forward slashes")
    if not path.startswith("/"):
        raise PathMappingError("reported path must be an absolute POSIX path")
    return path.rstrip("/") if path != "/" else "/"


class PathMapper:
    def __init__(self, roots: Sequence[Path], mappings: Iterable[PathMapping] = ()) -> None:
        self.roots = tuple(Path(r) for r in roots)
        candidates: list[tuple[str, Path, str]] = []
        seen: set[str] = set()
        for mapping in mappings:
            prefix = _norm_remote(mapping.remote_prefix)
            if prefix in seen:
                continue
            seen.add(prefix)
            candidates.append((prefix, Path(mapping.local_root), "configured"))
        # Identity mapping only when the configured root is a POSIX path.
        for root in self.roots:
            posix = root.as_posix().rstrip("/")
            if not posix.startswith("/") or posix == "":
                continue
            if posix in seen:
                continue
            seen.add(posix)
            candidates.append((posix, root, "identity"))
        # Longest remote prefix wins (e.g. /music/org before /music).
        candidates.sort(key=lambda item: (-len(item[0]), item[0]))
        self._candidates = candidates

    def resolve(self, reported_path: str) -> ResolvedLocalPath:
        raw = reported_path.strip()
        if raw != reported_path:
            raise PathMappingError("reported path has leading/trailing whitespace")
        normalized = _norm_remote(raw)
        chosen: tuple[str, Path, str] | None = None
        remainder = ""
        for prefix, root, kind in self._candidates:
            if normalized == prefix:
                # A directory / playlist root is not a deletable track path.
                raise PathMappingError("reported path maps to a library root, not a file")
            if normalized.startswith(prefix + "/"):
                chosen = (prefix, root, kind)
                remainder = normalized[len(prefix) + 1 :]
                break
        if chosen is None:
            raise PathMappingError(
                "reported path does not match any configured root or NAVI_PATH_MAP entry"
            )
        _prefix, root, _kind = chosen
        if not remainder:
            raise PathMappingError("reported path has no file component after its root")
        parts = remainder.split("/")
        for part in parts:
            if part in {"", ".", ".."}:
                raise PathMappingError("reported path contains an unsafe or empty path component")
            if "\x00" in part:
                raise PathMappingError("reported path contains a NUL byte")
            if part.endswith(":"):
                raise PathMappingError("reported path contains an unsafe drive-like component")
        relative = "/".join(parts)
        return ResolvedLocalPath(
            root=root,
            relative_path=relative,
            absolute_path=root.joinpath(*parts),
        )


def _within(root_real: Path, candidate_real: Path) -> bool:
    try:
        root_key = os.path.normcase(str(root_real))
        candidate_key = os.path.normcase(str(candidate_real))
        return os.path.commonpath([root_key, candidate_key]) == root_key
    except ValueError:
        return False


def check_audio_target(root: Path, relative_path: str) -> AudioTargetCheck:
    """Validate a mapped local delete target without changing anything.

    Missing regular files are reported as ``missing`` (never deleted and never
    causing a playlist removal).  Symlinks, traversal, non-audio files, files
    outside the root and non-regular entries are rejected as unsafe/non-audio.
    """

    root = Path(root)
    if not relative_path or "\x00" in relative_path or "\\" in relative_path:
        return AudioTargetCheck(status="unsafe", error="unsafe relative path", relative_path=relative_path, root=root)
    parts = relative_path.split("/")
    if any(part in {"", ".", ".."} for part in parts):
        return AudioTargetCheck(status="unsafe", error="unsafe relative path component", relative_path=relative_path, root=root)
    if parts[-1].startswith("/") or (len(parts[-1]) >= 2 and parts[-1][1] == ":"):
        return AudioTargetCheck(status="unsafe", error="absolute path component", relative_path=relative_path, root=root)
    if any(":" in part for part in parts):
        return AudioTargetCheck(
            status="unsafe",
            error="unsafe drive-like or colon-containing path component",
            relative_path=relative_path,
            root=root,
        )
    if Path(parts[-1]).suffix.lower() not in AUDIO_EXTENSIONS:
        return AudioTargetCheck(
            status="non_audio",
            error=f"not a supported audio file suffix: {Path(parts[-1]).suffix or '(none)'}",
            relative_path=relative_path,
            root=root,
        )
    if not root.exists() or not root.is_dir():
        return AudioTargetCheck(
            status="root_unavailable",
            error=f"library root is unavailable: {root}",
            relative_path=relative_path,
            root=root,
        )
    try:
        root_real = root.resolve(strict=True)
    except OSError as exc:
        return AudioTargetCheck(status="root_unavailable", error=f"cannot resolve library root: {exc}", relative_path=relative_path, root=root)

    current = root_real
    for part in parts[:-1]:
        current = current / part
        try:
            if current.is_symlink():
                return AudioTargetCheck(
                    status="unsafe",
                    error=f"refusing to follow symlinked directory in target path: {part}",
                    relative_path=relative_path,
                    root=root,
                )
            if current.exists() and not current.is_dir():
                return AudioTargetCheck(
                    status="unsafe",
                    error=f"non-directory path component in target path: {part}",
                    relative_path=relative_path,
                    root=root,
                )
        except OSError as exc:
            return AudioTargetCheck(status="unsafe", error=f"cannot inspect target path: {exc}", relative_path=relative_path, root=root)

    final = root_real.joinpath(*parts)
    absolute = root.joinpath(*parts)
    try:
        if final.is_symlink():
            return AudioTargetCheck(
                status="unsafe",
                error="refusing to follow symlinked target file",
                relative_path=relative_path,
                root=root,
                path=absolute,
            )
        if not final.exists():
            # A missing parent or file is a local failure.  Do not follow any
            # symlink that may have appeared in a missing parent chain.
            return AudioTargetCheck(
                status="missing",
                error="local audio file does not exist",
                relative_path=relative_path,
                root=root,
                path=absolute,
            )
        if not final.is_file():
            return AudioTargetCheck(
                status="unsafe",
                error="target is not a regular file",
                relative_path=relative_path,
                root=root,
                path=absolute,
            )
        resolved = final.resolve(strict=True)
        if not _within(root_real, resolved):
            return AudioTargetCheck(
                status="unsafe",
                error="target resolves outside the library root",
                relative_path=relative_path,
                root=root,
                path=absolute,
            )
    except OSError as exc:
        return AudioTargetCheck(
            status="unsafe",
            error=f"cannot inspect target file: {exc}",
            relative_path=relative_path,
            root=root,
            path=absolute,
        )
    return AudioTargetCheck(
        status="ok",
        relative_path=relative_path,
        root=root,
        path=absolute,
    )


__all__ = [
    "AudioTargetCheck",
    "PathMapper",
    "PathMappingError",
    "ResolvedLocalPath",
    "check_audio_target",
]
