"""Pure title-cleaning and library-path naming rules.

No I/O, no environment access, no third-party imports.  The rules here mirror
requirements section 5:

* ``clean_title`` removes YouTube-only noise: featuring / production credits,
  official video/audio/lyric/visualizer labels, quality labels, remaster /
  reissue / anniversary / deluxe / special / limited edition labels, bonus
  track, explicit, clean version, radio edit and single version labels.  Noise
  is recognised either inside ``()`` / ``[]`` / ``{}`` brackets (anywhere in
  the title) or as a trailing ``-`` / ``–`` / ``—`` separated suffix.
  Parenthesised text that is not a listed noise label -- e.g.
  ``(I Can't Get No) Satisfaction`` or ``Song (Live at Wembley)`` -- is
  preserved verbatim.
* ``strip_artist_prefix`` removes one leading credited artist (or the credited
  artists joined with ``", "``) followed by a hyphen, en dash or em dash.
* ``sanitize_component`` produces a safe single path component (NFKC, invalid
  and control characters replaced, whitespace/underscores collapsed, edge
  spaces/dots stripped, Windows reserved device names escaped, UTF-8 byte
  length bounded).
* ``build_relative_path`` produces ``<primary>/<album>/<all artists> - <title>.opus``
  with safe fallbacks and a byte-bounded filename that leaves room for a
  collision suffix; ``with_collision_suffix`` appends `` (n)`` before the final
  extension and truncates safely.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Sequence

from ..models import UNKNOWN_ALBUM, UNKNOWN_ARTIST, UNKNOWN_TITLE

__all__ = [
    "COLLISION_SUFFIX_RESERVE_BYTES",
    "MAX_COMPONENT_BYTES",
    "MAX_FILENAME_BYTES",
    "OUTPUT_EXTENSION",
    "build_relative_path",
    "clean_title",
    "sanitize_component",
    "strip_artist_prefix",
    "with_collision_suffix",
]

#: Maximum UTF-8 bytes for a directory component (artist / album).
MAX_COMPONENT_BYTES = 180
#: Hard maximum UTF-8 bytes for a complete filename (stem + extension),
#: including any collision suffix.  Well below the common 255-byte filesystem
#: limit.
MAX_FILENAME_BYTES = 180
#: Bytes reserved at the end of the filename budget for a deterministic
#: collision suffix.  ``build_relative_path`` bounds the filename to
#: ``MAX_FILENAME_BYTES - COLLISION_SUFFIX_RESERVE_BYTES`` (172 bytes), so
#: `` (2)`` ... `` (9999)`` fit without touching the stem; only a suffix for
#: ``n >= 10000`` (or an over-long path supplied by an outside caller) makes
#: :func:`with_collision_suffix` truncate the stem.
COLLISION_SUFFIX_RESERVE_BYTES = 8
OUTPUT_EXTENSION = ".opus"

# ---------------------------------------------------------------------------
# Title noise removal
# ---------------------------------------------------------------------------

_DASHES = "-\u2013\u2014"  # hyphen-minus, en dash, em dash

_QUALITY_LABELS = r"(?:hd|hq|uhd|4k|8k|1080p|720p|480p|360p)"

# One complete noise label (no surrounding whitespace).  Keep in sync with
# requirements section 5 and the legacy ``clean_text`` list; labels that take
# a free-form argument (feat./prod./dir.) consume the rest of the label.
_NOISE_LABEL = rf"""
    (?:
        feat(?:uring)?\.?\s+[^\n]+?
      | ft\.?\s+[^\n]+?
      | prod(?:uced)?\.?\s+by\s+[^\n]+?
      | dir(?:ected)?\.?\s+by\s+[^\n]+?
      | (?:official\s+)?(?:music\s+|lyric\s+|lyrics\s+|audio\s+|live\s+|performance\s+)?video
      | official\s+(?:audio|visuali[sz]er|clip|performance|stream|lyrics?|music)
      | (?:official\s+)?(?:audio|visuali[sz]er|clip|lyrics?)
      | official
      | {_QUALITY_LABELS}
      | (?:\d{{4}}\s+)?remaster(?:ed)?(?:\s+(?:\d{{4}}|version))?
      | (?:\d{{4}}\s+)?reissue(?:\s+\d{{4}})?
      | (?:\d+(?:st|nd|rd|th)\s+)?anniversary(?:\s+(?:edition|remaster(?:ed)?|version))?
      | (?:super\s+)?deluxe(?:\s+(?:edition|version))?
      | (?:special|limited)\s+(?:edition|version)
      | bonus\s+track
      | explicit(?:\s+(?:version|content))?
      | clean(?:\s+version)?
      | radio\s+(?:edit|version|mix)
      | single\s+(?:version|edit)
    )
""".strip()

# A complete bracketed group whose whole inner text is a noise label.
_BRACKET_NOISE_RE = re.compile(rf"^(?:{_NOISE_LABEL})[.!]?$", re.IGNORECASE | re.VERBOSE)

# A trailing ``- <noise label>`` suffix (hyphen, en dash or em dash).  The
# dash may touch the surrounding words; the label must run to the end.
_TRAILING_NOISE_RE = re.compile(
    rf"\s*[-\u2013\u2014]\s*(?:{_NOISE_LABEL})[.!]?\s*$", re.IGNORECASE | re.VERBOSE
)

_BRACKET_PAIRS = {"(": ")", "[": "]", "{": "}"}
_OPENERS = frozenset(_BRACKET_PAIRS)
_CLOSERS = frozenset(_BRACKET_PAIRS.values())

# Separators left dangling after a noise label was removed, e.g.
# ``Song - (Official Video)`` -> ``Song -`` or ``(Official Video) - Song``.
_LEADING_DANGLING_RE = re.compile(r"^(?:\s*[-\u2013\u2014]\s+)+")
_TRAILING_DANGLING_RE = re.compile(r"(?:\s+[-\u2013\u2014])+\s*$")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([,.;:!?])")
_WHITESPACE_RE = re.compile(r"\s+")


def _matching_close(text: str, start: int) -> int:
    """Return the index of the closer matching ``text[start]`` or -1."""

    opener = text[start]
    closer = _BRACKET_PAIRS[opener]
    depth = 0
    for idx in range(start, len(text)):
        ch = text[idx]
        if ch == opener:
            depth += 1
        elif ch == closer:
            depth -= 1
            if depth == 0:
                return idx
    return -1


def _is_noise_label(inner: str) -> bool:
    candidate = _WHITESPACE_RE.sub(" ", inner).strip()
    if not candidate:
        return False
    return _BRACKET_NOISE_RE.fullmatch(candidate) is not None


def _remove_noise_brackets(text: str) -> str:
    """Drop bracket groups whose whole content is a noise label.

    Other bracket groups are preserved, except that noise sub-groups nested
    inside them are cleaned out.  Unmatched openers are treated literally.
    """

    out: list[str] = []
    i = 0
    length = len(text)
    while i < length:
        ch = text[i]
        if ch in _OPENERS:
            close_idx = _matching_close(text, i)
            if close_idx != -1:
                inner = text[i + 1 : close_idx]
                cleaned_inner = _remove_noise_brackets(inner)
                if cleaned_inner != inner and not cleaned_inner.strip():
                    # Entire group (including nested noise) was noise.
                    i = close_idx + 1
                    continue
                if _is_noise_label(cleaned_inner):
                    i = close_idx + 1
                    continue
                if cleaned_inner != inner:
                    out.append(ch + cleaned_inner.strip() + _BRACKET_PAIRS[ch])
                else:
                    out.append(text[i : close_idx + 1])
                i = close_idx + 1
                continue
        out.append(ch)
        i += 1
    return "".join(out)


def clean_title(text: str) -> str:
    """Remove YouTube-only noise labels from a title/album string.

    Handles ``(...)``, ``[...]`` and ``{...}`` bracket styles (including
    full-width brackets, normalised by NFKC) and trailing ``-`` / ``–`` /
    ``—`` forms.  Non-noise parenthesised text is preserved.  May return
    ``""`` when the input consists only of noise; callers apply their own
    fallback (e.g. ``Unknown Title``).
    """

    if not text:
        return ""
    value = unicodedata.normalize("NFKC", str(text))

    value = _remove_noise_brackets(value)

    # Strip trailing dash labels repeatedly so ``Song - Official Video -
    # Remastered`` collapses fully.
    while True:
        updated = _TRAILING_NOISE_RE.sub("", value)
        if updated == value:
            break
        value = updated

    value = _LEADING_DANGLING_RE.sub("", value)
    value = _TRAILING_DANGLING_RE.sub("", value)
    value = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", value)
    value = _WHITESPACE_RE.sub(" ", value).strip()
    return value


# ---------------------------------------------------------------------------
# Artist prefix stripping
# ---------------------------------------------------------------------------

_ARTIST_PREFIX_RE = re.compile(rf"^\s*{{candidate}}\s*[-\u2013\u2014]\s*", re.IGNORECASE)


def strip_artist_prefix(title: str, artists: Sequence[str]) -> str:
    """Strip one leading ``Artist - `` style prefix when it is a credited artist.

    Candidates are each credited artist individually plus the credited artists
    joined with ``", "`` (e.g. ``"Lady Gaga, Bruno Mars"``).  Matching is
    case-insensitive, allows optional surrounding spaces around the separator,
    and accepts ``-`` (hyphen-minus), ``–`` (en dash) and ``—`` (em dash).
    Only one prefix is removed.  The fallback placeholder ``Unknown Artist``
    is not treated as a real credited artist, so it never strips a prefix.
    """

    if not title:
        return title
    names: list[str] = []
    for raw in artists or ():
        if raw is None:
            continue
        name = str(raw).strip()
        if not name or name.casefold() == UNKNOWN_ARTIST.casefold():
            continue
        if name not in names:
            names.append(name)
    if not names:
        return title

    candidates = list(names)
    if len(names) > 1:
        candidates.append(", ".join(names))
    # Longest first: the comma-joined combination must win over an individual
    # artist that happens to be a string prefix of the combination.
    candidates.sort(key=len, reverse=True)

    for candidate in candidates:
        pattern = re.compile(_ARTIST_PREFIX_RE.pattern.format(candidate=re.escape(candidate)), re.IGNORECASE)
        match = pattern.match(title)
        if match is not None:
            return title[match.end() :].strip()
    return title


# ---------------------------------------------------------------------------
# Path component sanitization
# ---------------------------------------------------------------------------

_INVALID_COMPONENT_CHARS = frozenset('<>:"/\\|?*')
_WINDOWS_RESERVED_NAMES = frozenset(
    {"CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$", "CLOCK$"}
    | {f"COM{i}" for i in range(1, 10)}
    | {f"LPT{i}" for i in range(1, 10)}
)
_UNDERSCORES_AND_SPACE_RE = re.compile(r"[\s_]+")


def _clean_component_chars(text: str) -> str:
    """NFKC, replace invalid/control characters, collapse, strip edges."""

    normalized = unicodedata.normalize("NFKC", text)
    out: list[str] = []
    for ch in normalized:
        category = unicodedata.category(ch)
        if ch in _INVALID_COMPONENT_CHARS or category in {"Cc", "Cf", "Cs"}:
            out.append("_")
        elif category in {"Zl", "Zp"}:
            out.append(" ")
        else:
            out.append(ch)
    collapsed = _UNDERSCORES_AND_SPACE_RE.sub(" ", "".join(out))
    return collapsed.strip(" .")


def _truncate_utf8(text: str, max_bytes: int) -> str:
    """Truncate ``text`` on a character boundary to at most ``max_bytes`` UTF-8 bytes."""

    if max_bytes <= 0 or not text:
        return ""
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text
    used = 0
    kept: list[str] = []
    for ch in text:
        size = len(ch.encode("utf-8"))
        if used + size > max_bytes:
            break
        kept.append(ch)
        used += size
    return "".join(kept)


def _escape_windows_reserved(name: str) -> str:
    """Prefix ``_`` when the base name is a reserved Windows device name.

    Windows treats ``CON``, ``NUL``, ``COM1`` ... as devices even when an
    extension follows (``CON.opus``); trailing spaces/dots have already been
    stripped, so checking the part before the first dot is sufficient.
    """

    stem = name.split(".", 1)[0].rstrip(" ")
    if stem.upper() in _WINDOWS_RESERVED_NAMES:
        return "_" + name
    return name


def sanitize_component(name: str, *, fallback: str = "Unknown", max_bytes: int = 180) -> str:
    """Make ``name`` safe as a single filesystem path component.

    Steps: NFKC normalisation; invalid filename characters (``<>:"/\\|?*``),
    path separators, Unicode control/format/surrogate characters are replaced
    with an underscore, line/paragraph separators with a space; runs of
    whitespace/underscores collapse to a single space; leading/trailing spaces
    and dots are stripped; the result is truncated on a UTF-8 character
    boundary to ``max_bytes``; Windows reserved device names (``CON``,
    ``PRN``, ``AUX``, ``NUL``, ``COM1``-``COM9``, ``LPT1``-``LPT9``, with or
    without an extension) are escaped by prefixing ``_``.  Empty results use
    ``fallback`` (itself sanitised and bounded); if even the fallback cannot
    be represented within ``max_bytes`` a bounded prefix of ``Unknown`` is
    used instead so the returned component is never empty.
    """

    if max_bytes < 1:
        raise ValueError("max_bytes must be >= 1")
    fallback_text = _clean_component_chars("" if fallback is None else str(fallback)) or "Unknown"
    cleaned = _clean_component_chars("" if name is None else str(name))
    if not cleaned:
        cleaned = fallback_text

    cleaned = _truncate_utf8(cleaned, max_bytes).strip(" .")
    if not cleaned:
        # The name did not fit (multibyte first character with a tiny budget).
        cleaned = _truncate_utf8(fallback_text, max_bytes).strip(" .")
    if not cleaned:
        cleaned = _truncate_utf8("Unknown", max_bytes).strip(" .")

    cleaned = _escape_windows_reserved(cleaned)
    if len(cleaned.encode("utf-8")) > max_bytes:
        cleaned = _truncate_utf8(cleaned, max_bytes).strip(" .") or "_"
    return cleaned


# ---------------------------------------------------------------------------
# Relative library path construction
# ---------------------------------------------------------------------------

_FILENAME_SEPARATOR = " - "
_FILENAME_SEPARATOR_BYTES = len(_FILENAME_SEPARATOR.encode("utf-8"))
_EXTENSION_BYTES = len(OUTPUT_EXTENSION.encode("utf-8"))


def _bounded_stem(all_artists: str, title: str) -> str:
    """Combine ``artists - title`` within the filename byte budget.

    The title keeps at least half of the available bytes (or all of them when
    the artists are short); a very long artist list is truncated only as far
    as needed.  Both parts are truncated on UTF-8 character boundaries and
    trailing spaces/dots are removed from a truncated part.
    """

    avail = (
        MAX_FILENAME_BYTES
        - COLLISION_SUFFIX_RESERVE_BYTES
        - _EXTENSION_BYTES
        - _FILENAME_SEPARATOR_BYTES
    )
    artist_len = len(all_artists.encode("utf-8"))
    title_len = len(title.encode("utf-8"))
    if artist_len + title_len <= avail:
        return f"{all_artists}{_FILENAME_SEPARATOR}{title}"

    # Title budget: at least half of the stem budget, more when the artists
    # are short enough to leave it.
    title_budget = min(title_len, max(avail // 2, avail - artist_len))
    artist_budget = avail - title_budget

    artist_part = _truncate_utf8(all_artists, artist_budget).rstrip(" .") if artist_len > artist_budget else all_artists
    title_part = _truncate_utf8(title, title_budget).rstrip(" .") if title_len > title_budget else title
    if not artist_part:
        artist_part = _truncate_utf8(UNKNOWN_ARTIST, artist_budget).rstrip(" .") or "A"
    if not title_part:
        title_part = _truncate_utf8(UNKNOWN_TITLE, title_budget).rstrip(" .") or "T"
    return f"{artist_part}{_FILENAME_SEPARATOR}{title_part}"


def build_relative_path(title: str, album: str, artists: Sequence[str]) -> str:
    """Return the POSIX relative path ``<primary>/<album>/<all artists> - <title>.opus``.

    Inputs are expected to be cleaned already (``clean_title`` /
    ``strip_artist_prefix`` happen in metadata extraction); this function only
    sanitises path components.  Missing values use the fallbacks
    ``Unknown Artist`` (artist list / primary artist), ``Unknown`` (album) and
    ``Unknown Title`` (title).  Every component is bounded: directory
    components to ``MAX_COMPONENT_BYTES`` UTF-8 bytes, and the filename
    (including ``.opus``) to ``MAX_FILENAME_BYTES -
    COLLISION_SUFFIX_RESERVE_BYTES`` (172 bytes) so that a deterministic
    collision suffix from :func:`with_collision_suffix` (`` (2)`` ...
    `` (9999)``) fits without truncating the title, while the final filename
    including the suffix never exceeds ``MAX_FILENAME_BYTES`` (180 bytes).
    Pure.
    """

    raw_artists: list[str] = []
    for raw in artists or ():
        if raw is None:
            continue
        text = str(raw).strip()
        if text:
            raw_artists.append(text)
    if not raw_artists:
        raw_artists = [UNKNOWN_ARTIST]

    sanitized_artists: list[str] = []
    for name in raw_artists:
        # An artist name consisting only of invalid/control/separator
        # characters is unusable: drop it rather than inventing an
        # "Unknown Artist" entry beside real artists.
        if not _clean_component_chars(name):
            continue
        sanitized_artists.append(
            sanitize_component(name, fallback=UNKNOWN_ARTIST, max_bytes=MAX_COMPONENT_BYTES)
        )
    if not sanitized_artists:
        sanitized_artists = [UNKNOWN_ARTIST]
    primary = sanitized_artists[0] or UNKNOWN_ARTIST

    all_artists = sanitize_component(
        ", ".join(sanitized_artists), fallback=UNKNOWN_ARTIST, max_bytes=MAX_COMPONENT_BYTES
    )
    album_component = sanitize_component(album, fallback=UNKNOWN_ALBUM, max_bytes=MAX_COMPONENT_BYTES)
    title_component = sanitize_component(title, fallback=UNKNOWN_TITLE, max_bytes=MAX_COMPONENT_BYTES)
    filename = _bounded_stem(all_artists, title_component) + OUTPUT_EXTENSION
    return f"{primary}/{album_component}/{filename}"


def _split_extension(filename: str) -> tuple[str, str]:
    """Split ``filename`` into ``(stem, extension)`` using the final suffix."""

    index = filename.rfind(".")
    if index > 0 and index < len(filename) - 1:
        return filename[:index], filename[index:]
    return filename, ""


def with_collision_suffix(relative_path: str, n: int) -> str:
    """Return ``relative_path`` with a deterministic `` (n)`` suffix for ``n >= 2``.

    The suffix is inserted before the final extension (``Song.opus`` ->
    ``Song (2).opus``; a name without an extension gets ``Name (2)``).  A
    path produced by :func:`build_relative_path` already reserves room for
    suffixes up to four digits, so its stem is left intact.  Only when the
    suffix would push the filename beyond ``MAX_FILENAME_BYTES`` is the stem
    truncated on a UTF-8 character boundary (with trailing spaces/dots
    removed).  ``n <= 1`` returns the path unchanged (the first occurrence
    never carries a suffix).  Pure and deterministic.
    """

    if n <= 1 or not relative_path:
        return relative_path
    directory, slash, filename = relative_path.rpartition("/")
    if not slash:
        directory, filename = "", relative_path
    stem, extension = _split_extension(filename)
    suffix = f" ({int(n)})"
    overhead = len(suffix.encode("utf-8")) + len(extension.encode("utf-8"))
    budget = MAX_FILENAME_BYTES - overhead
    if budget < 1:
        # Pathological suffix/extension length: bound the whole filename.
        combined = _truncate_utf8(stem + suffix + extension, MAX_FILENAME_BYTES).rstrip(" .")
        if not combined:
            combined = _truncate_utf8("Track" + extension, MAX_FILENAME_BYTES) or "Track"
        return f"{directory}/{combined}" if slash else combined

    base = _truncate_utf8(stem, budget).rstrip(" .")
    if not base:
        base = _truncate_utf8("Track", budget).rstrip(" .") or "T"
    new_filename = f"{base}{suffix}{extension}"
    return f"{directory}/{new_filename}" if slash else new_filename
