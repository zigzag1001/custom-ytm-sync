"""Table-driven tests for ytm_sync.domain.naming (pure, offline)."""

from __future__ import annotations

import pytest

from ytm_sync.domain.naming import (
    COLLISION_SUFFIX_RESERVE_BYTES,
    MAX_COMPONENT_BYTES,
    MAX_FILENAME_BYTES,
    OUTPUT_EXTENSION,
    build_relative_path,
    clean_title,
    sanitize_component,
    strip_artist_prefix,
    with_collision_suffix,
)

# ---------------------------------------------------------------------------
# clean_title: every listed noise label in every bracket style / trailing dash
# ---------------------------------------------------------------------------

NOISE_LABELS = [
    # featuring / production / direction credits
    "feat. Guest Artist",
    "ft. Guest Artist",
    "featuring Guest Artist",
    "prod. by Beat Maker",
    "produced by Beat Maker",
    "dir. by Video Director",
    "directed by Video Director",
    # official video / audio / lyric / visualizer labels
    "Official Video",
    "Official Music Video",
    "Official Lyric Video",
    "Official Audio",
    "Official Visualizer",
    "Official Visualiser",
    "Official Clip",
    "Music Video",
    "Lyric Video",
    "Lyrics",
    "Audio",
    "Visualizer",
    "Official",
    # quality labels
    "HD",
    "HQ",
    "4K",
    "UHD",
    "1080p",
    "720p",
    # remaster / reissue / anniversary labels
    "Remastered",
    "Remaster",
    "2011 Remaster",
    "2011 Remastered",
    "Remastered 2011",
    "Remastered Version",
    "2011 Remastered Version",
    "Reissue",
    "2011 Reissue",
    "Anniversary Edition",
    "Anniversary",
    "25th Anniversary",
    "25th Anniversary Edition",
    "20th Anniversary Remaster",
    # deluxe / special / limited edition labels
    "Deluxe",
    "Deluxe Edition",
    "Deluxe Version",
    "Super Deluxe",
    "Super Deluxe Edition",
    "Special Edition",
    "Limited Edition",
    "Special Version",
    # bonus / explicit / clean / radio / single labels
    "Bonus Track",
    "Explicit",
    "Explicit Version",
    "Explicit Content",
    "Clean",
    "Clean Version",
    "Radio Edit",
    "Radio Version",
    "Radio Mix",
    "Single Version",
    "Single Edit",
]


@pytest.mark.parametrize("label", NOISE_LABELS, ids=NOISE_LABELS)
def test_every_noise_label_is_removed_in_bracket_styles_and_trailing_dash_forms(label: str) -> None:
    base = "Song Title"
    cases = [
        f"{base} ({label})",
        f"{base} [{label}]",
        f"{base} {{{label}}}",
        f"{base} - {label}",
        f"{base} \u2013 {label}",  # en dash
        f"{base} \u2014 {label}",  # em dash
    ]
    for raw in cases:
        assert clean_title(raw) == base, f"raw={raw!r}"


@pytest.mark.parametrize(
    "raw, expected",
    [
        # non-noise parentheses are preserved verbatim
        ("(I Can't Get No) Satisfaction", "(I Can't Get No) Satisfaction"),
        ("(Don't Fear) The Reaper", "(Don't Fear) The Reaper"),
        ("Song (Live at Wembley)", "Song (Live at Wembley)"),
        ("Song (Live)", "Song (Live)"),
        ("Song (Acoustic)", "Song (Acoustic)"),
        ("Song (Demo)", "Song (Demo)"),
        ("Song (Remix)", "Song (Remix)"),
        ("Song (Extended Mix)", "Song (Extended Mix)"),
        ("Song (Part 1)", "Song (Part 1)"),
        ("Song (Reprise)", "Song (Reprise)"),
        ("Song (Interlude)", "Song (Interlude)"),
        ("Song (Official Soundtrack)", "Song (Official Soundtrack)"),
        ("Song (Original Motion Picture Soundtrack)", "Song (Original Motion Picture Soundtrack)"),
        ("Song (From the Motion Picture)", "Song (From the Motion Picture)"),
        ("Song (Video Games)", "Song (Video Games)"),
        ("Song [Live at Red Rocks]", "Song [Live at Red Rocks]"),
        # noise removed while a non-noise bracket is preserved
        ("Song (Live) - Official Video", "Song (Live)"),
        ("Song (Acoustic) [Official Video]", "Song (Acoustic)"),
        ("Song [Live] (Remastered 2011)", "Song [Live]"),
        ("(Official Video) Song (Live)", "Song (Live)"),
    ],
)
def test_non_noise_parentheses_are_preserved(raw: str, expected: str) -> None:
    assert clean_title(raw) == expected
    assert clean_title(clean_title(raw)) == expected  # idempotent


@pytest.mark.parametrize(
    "raw, expected",
    [
        # case-insensitive labels
        ("song title (official video)", "song title"),
        ("SONG TITLE [oFfIcIaL aUdIo]", "SONG TITLE"),
        ("Song Title {rEmAsTeReD 2011}", "Song Title"),
        ("Song Title - eXpLiCiT", "Song Title"),
        # multiple noise groups in one title
        ("Song Title (Official Video) [HD] (Remastered 2011)", "Song Title"),
        ("Song Title (Official Video) [Official Audio]", "Song Title"),
        ("Song Title (Official Video) {Remastered}", "Song Title"),
        ("Song Title [HD] (Audio) (Clean Version)", "Song Title"),
        # repeated trailing dash forms
        ("Song Title - Official Video - Remastered 2011", "Song Title"),
        ("Song Title - Official Video - HD", "Song Title"),
        ("Song Title - Remastered 2011 - Explicit", "Song Title"),
        # mixed bracket + trailing forms
        ("Song Title (feat. Guest) - Official Video", "Song Title"),
        ("Song Title - Official Video (HD)", "Song Title"),
        ("Song Title (Official Video) - Remastered 2011", "Song Title"),
        ("Song Title [Official Audio] \u2013 2011 Remaster", "Song Title"),
        # leading noise labels
        ("(Official Video) Song Title", "Song Title"),
        ("[Official Audio] Song Title", "Song Title"),
        ("{Official Visualizer} Song Title", "Song Title"),
        ("(Official Video) - Song Title", "Song Title"),
        # dangling separators left behind by removed noise
        ("Song Title - (Official Video)", "Song Title"),
        ("Song Title (Official Video) -", "Song Title"),
        ("(Official Video) - Song Title", "Song Title"),
        # whitespace / punctuation tidy-up
        ("  Song   Title  ", "Song Title"),
        ("Song   Title  (Official Video)   [HD]  ", "Song Title"),
        ("Song Title (Official Video), Pt. 2", "Song Title, Pt. 2"),
        ("Song Title [feat. Guest] (Remastered 2011) - Live", "Song Title - Live"),
    ],
)
def test_mixed_and_structural_noise_removal(raw: str, expected: str) -> None:
    assert clean_title(raw) == expected
    assert clean_title(clean_title(raw)) == expected


@pytest.mark.parametrize(
    "raw, expected",
    [
        # full-width brackets / Latin are normalised by NFKC
        ("Song Title\uff08Official Video\uff09", "Song Title"),
        ("Song Title\uff3bOfficial Audio\uff3d", "Song Title"),
        ("\uff33\uff4f\uff4e\uff47\uff08Official Video\uff09", "Song"),
        # NFKC ligatures and compatibility forms in the remaining text
        ("Caf\u00e9 (Official Video)", "Caf\u00e9"),
        ("\ufb01re (Official Video)", "fire"),
        ("Song Title \u2013 Official Audio", "Song Title"),
    ],
)
def test_nfkc_and_unicode_handling(raw: str, expected: str) -> None:
    assert clean_title(raw) == expected


@pytest.mark.parametrize(
    "raw",
    [
        "Official Secrets",
        "Audio Love",
        "Video Games",
        "The Remaster",
        "Remastered",
        "Explicit Love",
        "Clean Slate",
        "Radio Edit",
        "Single Version",
        "Song - Live",
        "Song \u2013 Part 2",
        "Song \u2014 Reprise",
        "Song - Acoustic",
        "Song - Extended Mix",
        "Song - Original Mix",
        "Song - Demo",
        "Song - 2011",
        "Rock - Paper - Scissors",
        "Artist - Song Title",
    ],
)
def test_bare_words_and_non_noise_dash_suffixes_are_not_stripped(raw: str) -> None:
    assert clean_title(raw) == raw


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "   ",
        "(Official Video)",
        "[HD]",
        "{Remastered 2011}",
        "(feat. Guest)",
        "(Official Video) [Official Audio]",
        " - Official Video",
    ],
)
def test_clean_title_may_return_empty_and_callers_apply_the_fallback(raw: str) -> None:
    assert clean_title(raw) == ""


# ---------------------------------------------------------------------------
# strip_artist_prefix
# ---------------------------------------------------------------------------

ARTIST_PREFIX_CASES = [
    # plain hyphen / en dash / em dash, with and without surrounding spaces
    ("Artist - Song", ["Artist"], "Song"),
    ("Artist \u2013 Song", ["Artist"], "Song"),
    ("Artist \u2014 Song", ["Artist"], "Song"),
    ("Artist-Song", ["Artist"], "Song"),
    ("Artist\u2013Song", ["Artist"], "Song"),
    ("Artist\u2014Song", ["Artist"], "Song"),
    ("Artist   -   Song", ["Artist"], "Song"),
    ("  Artist - Song", ["Artist"], "Song"),
    # case-insensitive
    ("ARTIST - Song", ["Artist"], "Song"),
    ("artist - Song", ["Artist"], "Song"),
    ("Bj\u00f6rk - J\u00f3ga", ["BJ\u00d6RK"], "J\u00f3ga"),
    # any credited individual artist
    ("Bruno Mars - Song", ["Lady Gaga", "Bruno Mars"], "Song"),
    ("Artist B - Song", ["Artist A", "Artist B", "Artist C"], "Song"),
    # full comma-joined combination (all dash styles, case-insensitive)
    ("Lady Gaga, Bruno Mars - Die With A Smile", ["Lady Gaga", "Bruno Mars"], "Die With A Smile"),
    ("Lady Gaga, Bruno Mars \u2013 Die With A Smile", ["Lady Gaga", "Bruno Mars"], "Die With A Smile"),
    ("Lady Gaga, Bruno Mars \u2014 Die With A Smile", ["Lady Gaga", "Bruno Mars"], "Die With A Smile"),
    ("lady gaga, bruno mars - Song", ["Lady Gaga", "Bruno Mars"], "Song"),
    # only the full combination, not a subset, is a comma-joined candidate
    ("Lady Gaga, Bruno Mars - Song", ["Lady Gaga", "Bruno Mars", "Adele"], "Lady Gaga, Bruno Mars - Song"),
    ("Artist A, Artist B - Song", ["Artist A"], "Artist A, Artist B - Song"),
    # only one prefix is stripped
    ("Artist - Artist - Song", ["Artist"], "Artist - Song"),
    ("Artist A - Artist B - Song", ["Artist A", "Artist B"], "Artist B - Song"),
    # non-matching text is left untouched
    ("Other Artist - Song", ["Artist"], "Other Artist - Song"),
    ("Artists - Song", ["Artist"], "Artists - Song"),
    ("Artist X - Song", ["Artist"], "Artist X - Song"),
    ("Artist Song", ["Artist"], "Artist Song"),
    ("Artist: Song", ["Artist"], "Artist: Song"),
    ("Artist / Song", ["Artist"], "Artist / Song"),
    ("Artist (Song)", ["Artist"], "Artist (Song)"),
    ("Song - Artist", ["Artist"], "Song - Artist"),
    ("Song by Artist", ["Artist"], "Song by Artist"),
    # regex metacharacters in artist names are treated literally
    ("A.C. - Song", ["A.C."], "Song"),
    ("(Artist) - Song", ["(Artist)"], "Song"),
    ("AC/DC - Song", ["AC/DC"], "Song"),
    # empty / placeholder artists never strip
    ("Artist - Song", [], "Artist - Song"),
    ("Artist - Song", ["", "   "], "Artist - Song"),
    ("Unknown Artist - Song", ["Unknown Artist"], "Unknown Artist - Song"),
    ("Unknown Artist - Song", [], "Unknown Artist - Song"),
    # empty artists are ignored when real credited artists exist
    ("Artist - Song", ["", "Artist", " "], "Song"),
    # stripping can leave nothing; the caller applies the Unknown Title fallback
    ("Artist - ", ["Artist"], ""),
]

# focus each case on *one* leading prefix: a bare trailing "- " is stripped by
# clean_title before this helper runs in the metadata pipeline.
ARTIST_PREFIX_CASES = [case for case in ARTIST_PREFIX_CASES if case[0] != "Artist - "]


@pytest.mark.parametrize("title, artists, expected", ARTIST_PREFIX_CASES)
def test_strip_artist_prefix(title: str, artists: list[str], expected: str) -> None:
    assert strip_artist_prefix(title, artists) == expected


def test_strip_artist_prefix_empty_remainder_returns_empty() -> None:
    # Direct calls may hand over a bare "Artist - "; the helper removes the
    # prefix and returns the empty remainder (metadata then uses Unknown Title).
    assert strip_artist_prefix("Artist - ", ["Artist"]) == ""


def test_strip_artist_prefix_is_idempotent_after_one_strip() -> None:
    once = strip_artist_prefix("Artist - Artist - Song", ["Artist"])
    assert once == "Artist - Song"
    assert strip_artist_prefix(once, ["Artist"]) == "Song"
    # but a single call only strips one prefix
    assert strip_artist_prefix("Artist - Song", ["Artist"]) == "Song"


# ---------------------------------------------------------------------------
# sanitize_component
# ---------------------------------------------------------------------------

SANITIZE_CASES = [
    ("Beyonc\u00e9", {}, "Beyonc\u00e9"),
    ("\uff22\uff45\uff59\uff4f\uff4e\uff43\uff45\u0301", {}, "Beyonc\u00e9"),  # fullwidth + combining accent -> NFKC
    ("\ufb01re", {}, "fire"),
    ("AC/DC: Live?", {}, "AC DC Live"),
    ('a<b>c:d"e/f\\g|h?i*j', {}, "a b c d e f g h i j"),
    ("Line1\nLine2\tTab", {}, "Line1 Line2 Tab"),
    ("A\x00B", {}, "A B"),
    ("A\u200bB", {}, "A B"),  # zero-width space (Cf) -> separator
    ("A\ud800B", {}, "A B"),  # lone surrogate (Cs) -> separator
    ("foo___bar", {}, "foo bar"),
    ("foo _ bar", {}, "foo bar"),
    ("foo_bar", {}, "foo bar"),
    ("  a   b  ", {}, "a b"),
    ("  .hidden.  ", {}, "hidden"),
    ("Song...", {}, "Song"),
    ("...", {}, "Unknown"),
    (" . ", {"fallback": "Untitled"}, "Untitled"),
    ("", {}, "Unknown"),
    ("", {"fallback": "a/b"}, "a b"),
    ("../../etc/passwd", {}, "etc passwd"),
    ("..\\..\\windows\\system32", {}, "windows system32"),
    ("/", {}, "Unknown"),
    ("///", {"fallback": "Untitled"}, "Untitled"),
    ("A\u00a0B", {}, "A B"),  # NBSP normalised to a plain space
    ("Song \U0001f496", {}, "Song \U0001f496"),
    ("Caf\u00e9 \u2615", {}, "Caf\u00e9 \u2615"),
    ("\uff11\uff19\uff18\uff19", {}, "1989"),
    # Windows reserved device names (with or without an extension)
    ("CON", {}, "_CON"),
    ("con", {}, "_con"),
    ("CON.opus", {}, "_CON.opus"),
    ("NUL", {}, "_NUL"),
    ("PRN", {}, "_PRN"),
    ("AUX", {}, "_AUX"),
    ("COM1", {}, "_COM1"),
    ("COM9", {}, "_COM9"),
    ("LPT1", {}, "_LPT1"),
    ("LPT9", {}, "_LPT9"),
    ("COM0", {}, "COM0"),
    ("COM10", {}, "COM10"),
    ("CONSOLE", {}, "CONSOLE"),
    ("CONcert", {}, "CONcert"),
    ("CON ", {}, "_CON"),
    ("CON.", {}, "_CON"),
    ("CON..", {}, "_CON"),
    ("aux.txt", {}, "_aux.txt"),
    ("CLOCK$", {}, "_CLOCK$"),
]


@pytest.mark.parametrize("name, kwargs, expected", SANITIZE_CASES)
def test_sanitize_component(name: str, kwargs: dict, expected: str) -> None:
    result = sanitize_component(name, **kwargs)
    assert result == expected
    # Invariants for every result: non-empty, no path separators, no NUL or
    # control chars, no leading/trailing space or dot.
    assert result
    assert "/" not in result and "\\" not in result
    assert not any(ord(ch) < 32 or ord(ch) == 127 for ch in result)
    assert result == result.strip(" .")


def test_sanitize_component_default_fallback_is_unknown() -> None:
    assert sanitize_component("") == "Unknown"
    assert sanitize_component("....") == "Unknown"
    assert sanitize_component("///") == "Unknown"


@pytest.mark.parametrize("max_bytes", [0, -1, -100])
def test_sanitize_component_rejects_nonpositive_byte_budget(max_bytes: int) -> None:
    with pytest.raises(ValueError):
        sanitize_component("name", max_bytes=max_bytes)


def test_sanitize_component_bounds_utf8_bytes_on_character_boundaries() -> None:
    # 200 x "é" = 400 UTF-8 bytes -> truncated to 90 characters = 180 bytes.
    result = sanitize_component("\u00e9" * 200)
    assert result == "\u00e9" * 90
    assert len(result.encode("utf-8")) == 180 == MAX_COMPONENT_BYTES

    # "a" (1) + "é" (2) = 3 bytes fits in 4; the next "é" would need 5.
    assert sanitize_component("a" + "\u00e9" * 10, max_bytes=4) == "a\u00e9"
    assert len(sanitize_component("a" + "\u00e9" * 10, max_bytes=4).encode("utf-8")) == 3

    # ASCII budget.
    assert sanitize_component("abc", max_bytes=2) == "ab"
    assert sanitize_component("x" * 300, max_bytes=180) == "x" * 180

    # Truncation never leaves trailing spaces/dots behind.
    assert sanitize_component("ab cd", max_bytes=3) == "ab"
    assert sanitize_component("a.b", max_bytes=2) == "a"

    # 4-byte emoji is kept whole or dropped whole.
    assert sanitize_component("\U0001d11e" * 10, max_bytes=5) == "\U0001d11e"
    assert len(sanitize_component("\U0001d11e" * 10, max_bytes=5).encode("utf-8")) == 4
    assert sanitize_component("\U0001d11e" * 10, max_bytes=3) == "Unk"  # fallback bounded

    # Fallback itself is sanitised and bounded when the name cannot fit.
    assert sanitize_component("", fallback="\u00e9" * 100, max_bytes=10) == "\u00e9" * 5
    assert sanitize_component("\u00e9", max_bytes=1) == "U"
    assert sanitize_component("", fallback="CON") == "_CON"


def test_sanitize_component_reserved_escape_stays_within_budget() -> None:
    assert sanitize_component("CON", max_bytes=4) == "_CON"
    assert sanitize_component("CON", max_bytes=3) == "_CO"
    assert len(sanitize_component("CON", max_bytes=5).encode("utf-8")) <= 5


def test_sanitize_component_never_returns_empty_for_tiny_budgets() -> None:
    for name in ("", ".", "/", "é", "CON", "\U0001d11e", "\x00"):
        for max_bytes in (1, 2, 3):
            result = sanitize_component(name, max_bytes=max_bytes)
            assert result, (name, max_bytes)
            assert len(result.encode("utf-8")) <= max_bytes


# ---------------------------------------------------------------------------
# build_relative_path
# ---------------------------------------------------------------------------

PATH_CASES = [
    (
        ("Song Title", "Album Name", ["Artist"]),
        "Artist/Album Name/Artist - Song Title.opus",
    ),
    (
        ("Die With A Smile", "Single", ["Lady Gaga", "Bruno Mars"]),
        "Lady Gaga/Single/Lady Gaga, Bruno Mars - Die With A Smile.opus",
    ),
    (
        ("Song", "Album", ["Artist", "", "Second"]),
        "Artist/Album/Artist, Second - Song.opus",
    ),
    (
        ("  Song  ", "  Album  ", ["  Artist  "]),
        "Artist/Album/Artist - Song.opus",
    ),
    (
        ("", "", []),
        "Unknown Artist/Unknown/Unknown Artist - Unknown Title.opus",
    ),
    (
        ("Title", "Album", ["", "  "]),
        "Unknown Artist/Album/Unknown Artist - Title.opus",
    ),
    (
        ("", "Album", ["Artist"]),
        "Artist/Album/Artist - Unknown Title.opus",
    ),
    (
        ("...", "", ["Artist"]),
        "Artist/Unknown/Artist - Unknown Title.opus",
    ),
    (
        ("Song", "///", ["Artist"]),
        "Artist/Unknown/Artist - Song.opus",
    ),
    (
        ('Song: "Live"/Take?', "Album/One", ["AC/DC"]),
        "AC DC/Album One/AC DC - Song Live Take.opus",
    ),
    (
        ("CON", "AUX", ["NUL"]),
        "_NUL/_AUX/_NUL - _CON.opus",
    ),
    (
        ("Caf\u00e9 \u2615", "\u00c9t\u00e9", ["Bj\u00f6rk"]),
        "Bj\u00f6rk/\u00c9t\u00e9/Bj\u00f6rk - Caf\u00e9 \u2615.opus",
    ),
    (
        ("Song", "Album", ["Unknown Artist"]),
        "Unknown Artist/Album/Unknown Artist - Song.opus",
    ),
    (
        ("A/B", "C\\D", ["E/F", "G\\H"]),
        "E F/C D/E F, G H - A B.opus",
    ),
]


@pytest.mark.parametrize("title, album, artists, expected", [(*args, exp) for args, exp in [(c[0], c[1]) for c in PATH_CASES]])
def test_build_relative_path(title: str, album: str, artists: list[str], expected: str) -> None:
    assert build_relative_path(title, album, artists) == expected
    assert build_relative_path(title, album, artists) == expected  # deterministic


def test_build_relative_path_shape_invariants() -> None:
    samples = [
        ("Song", "Album", ["Artist"]),
        ("", "", []),
        ("Caf\u00e9 \u2615", "\u00c9t\u00e9", ["Bj\u00f6rk"]),
        ("CON", "AUX", ["NUL"]),
        ("A" * 500, "Album", ["Artist"]),
        ("\u00e9" * 300, "Album", ["Artist"]),
    ]
    for title, album, artists in samples:
        rel = build_relative_path(title, album, artists)
        parts = rel.split("/")
        assert len(parts) == 3, rel
        assert all(parts), rel
        assert not rel.startswith("/") and not rel.endswith("/")
        assert "\\" not in rel and ":" not in rel and "\x00" not in rel
        assert parts[2].endswith(OUTPUT_EXTENSION)
        for directory in parts[:2]:
            assert len(directory.encode("utf-8")) <= MAX_COMPONENT_BYTES
        assert len(parts[2].encode("utf-8")) <= MAX_FILENAME_BYTES


def test_build_relative_path_long_ascii_title_is_bounded_and_leaves_room_for_suffix() -> None:
    rel = build_relative_path("A" * 400, "Album", ["Artist"])
    directory, album, filename = rel.split("/")
    assert directory == "Artist"
    assert album == "Album"
    assert len(filename.encode("utf-8")) <= MAX_FILENAME_BYTES
    assert filename.startswith("Artist - A")
    assert filename.endswith(".opus")
    raw = filename.encode("utf-8")
    # build_relative_path reserves room for a collision suffix, so its
    # filename is bounded to MAX_FILENAME_BYTES - COLLISION_SUFFIX_RESERVE_BYTES.
    assert len(raw) == MAX_FILENAME_BYTES - COLLISION_SUFFIX_RESERVE_BYTES
    assert 0 < COLLISION_SUFFIX_RESERVE_BYTES < MAX_FILENAME_BYTES

    suffixed = with_collision_suffix(rel, 2)
    s_dir, s_album, s_name = suffixed.split("/")
    assert (s_dir, s_album) == ("Artist", "Album")
    assert s_name.endswith(" (2).opus")
    # The stem is untouched: the suffix fits entirely in the reserved bytes.
    assert s_name == filename[: -len(".opus")] + " (2).opus"
    assert len(s_name.encode("utf-8")) <= MAX_FILENAME_BYTES
    assert suffixed != rel


def test_build_relative_path_long_multibyte_title_truncates_on_char_boundary() -> None:
    rel = build_relative_path("\u00e9" * 300, "Album", ["Bj\u00f6rk"])
    directory, album, filename = rel.split("/")
    assert directory == "Bj\u00f6rk"
    assert filename.startswith("Bj\u00f6rk - \u00e9")
    assert filename.endswith(".opus")
    assert len(filename.encode("utf-8")) <= MAX_FILENAME_BYTES
    assert "\ufffd" not in filename
    # every character other than the ASCII scaffolding is a complete "é"
    stem = filename[: -len(".opus")]
    assert stem[len("Bj\u00f6rk - ") :] == "\u00e9" * ((len(stem.encode("utf-8")) - len("Bj\u00f6rk - ")) // 2)


def test_build_relative_path_many_long_artists_keeps_primary_and_title() -> None:
    artists = [f"Artist Number {i} With A Long Name" for i in range(12)]
    rel = build_relative_path("Song", "Album", artists)
    primary, album, filename = rel.split("/")
    assert primary == "Artist Number 0 With A Long Name"
    assert album == "Album"
    assert filename.endswith(" - Song.opus")
    assert len(filename.encode("utf-8")) <= MAX_FILENAME_BYTES
    assert len(primary.encode("utf-8")) <= MAX_COMPONENT_BYTES
    suffixed = with_collision_suffix(rel, 2)
    assert suffixed.endswith(" - Song (2).opus")
    assert len(suffixed.rsplit("/", 1)[1].encode("utf-8")) <= MAX_FILENAME_BYTES


def test_build_relative_path_long_album_is_bounded() -> None:
    rel = build_relative_path("Song", ("Very Long Album Name " * 100), ["Artist"])
    album = rel.split("/")[1]
    assert len(album.encode("utf-8")) <= MAX_COMPONENT_BYTES
    assert album == album.strip(" .")


def test_build_relative_path_all_invalid_inputs_use_fallbacks() -> None:
    assert (
        build_relative_path("." * 40, "/" * 40, ["/", "\\", ""])
        == "Unknown Artist/Unknown/Unknown Artist - Unknown Title.opus"
    )


# ---------------------------------------------------------------------------
# with_collision_suffix
# ---------------------------------------------------------------------------

COLLISION_CASES = [
    ("Artist/Album/Artist - Title.opus", 2, "Artist/Album/Artist - Title (2).opus"),
    ("Artist/Album/Artist - Title.opus", 3, "Artist/Album/Artist - Title (3).opus"),
    ("Artist/Album/Artist - Title.opus", 10, "Artist/Album/Artist - Title (10).opus"),
    ("Artist/Album/Artist - Title.opus", 1, "Artist/Album/Artist - Title.opus"),
    ("Artist/Album/Artist - Title.opus", 0, "Artist/Album/Artist - Title.opus"),
    ("Artist/Album/Artist - Title.opus", -7, "Artist/Album/Artist - Title.opus"),
    ("Artist/Album/Name", 2, "Artist/Album/Name (2)"),
    ("Artist/Album/Title, Pt. 1.opus", 2, "Artist/Album/Title, Pt. 1 (2).opus"),
    ("Name.opus", 2, "Name (2).opus"),
    ("Artist/Album/Track.flac", 2, "Artist/Album/Track (2).flac"),
    ("Artist.v2/Album/Track.opus", 2, "Artist.v2/Album/Track (2).opus"),
    ("Artist/Album/.hidden.opus", 2, "Artist/Album/.hidden (2).opus"),
    ("Artist/Album/Trailing.", 2, "Artist/Album/Trailing (2)"),
    ("", 2, ""),
]


@pytest.mark.parametrize("relative_path, n, expected", COLLISION_CASES)
def test_with_collision_suffix(relative_path: str, n: int, expected: str) -> None:
    assert with_collision_suffix(relative_path, n) == expected


@pytest.mark.parametrize("n", [2, 3, 9, 10, 99, 100, 999, 1000, 9999])
def test_collision_suffix_fits_in_the_reserved_bytes_without_truncating(n: int) -> None:
    base = build_relative_path("A" * 400, "Album", ["Artist"])
    base_name = base.split("/")[-1]
    result = with_collision_suffix(base, n)
    assert result == with_collision_suffix(base, n)  # deterministic
    directory, album, filename = result.split("/")
    assert (directory, album) == ("Artist", "Album")
    # build_relative_path bounded the stem so this suffix fits untouched.
    assert filename == base_name[: -len(".opus")] + f" ({n}).opus"
    assert len(filename.encode("utf-8")) <= MAX_FILENAME_BYTES
    assert result != base


def test_collision_suffix_truncates_only_when_the_suffix_exceeds_the_reserve() -> None:
    base = build_relative_path("A" * 400, "Album", ["Artist"])
    # " (10000)" is the first suffix that outgrows the 8 reserved bytes.
    result = with_collision_suffix(base, 10000)
    filename = result.split("/")[-1]
    assert filename.endswith(" (10000).opus")
    assert len(filename.encode("utf-8")) <= MAX_FILENAME_BYTES
    assert filename.startswith("Artist - A")
    assert result != base
    for n in (100000, 10**9):
        result = with_collision_suffix(base, n)
        filename = result.split("/")[-1]
        assert filename.endswith(f" ({n}).opus")
        assert len(filename.encode("utf-8")) <= MAX_FILENAME_BYTES
        assert filename.startswith("Artist - A")


def test_collision_suffixes_for_distinct_attempts_are_distinct() -> None:
    base = build_relative_path("A" * 400, "Album", ["Artist"])
    candidates = [base] + [with_collision_suffix(base, n) for n in range(2, 50)]
    assert len(set(candidates)) == len(candidates)
    for n, path in enumerate(candidates):
        assert len(path.split("/")[-1].encode("utf-8")) <= MAX_FILENAME_BYTES
        assert path.split("/")[-1].endswith(".opus")


def test_collision_suffix_truncates_multibyte_stems_on_character_boundary() -> None:
    base = build_relative_path("\u00e9" * 300, "Album", ["Bj\u00f6rk"])
    results = set()
    for n in (2, 3, 10, 100):
        result = with_collision_suffix(base, n)
        directory, album, filename = result.split("/")
        assert (directory, album) == ("Bj\u00f6rk", "Album")
        assert filename.endswith(f" ({n}).opus")
        assert len(filename.encode("utf-8")) <= MAX_FILENAME_BYTES
        assert "\ufffd" not in filename
        stem = filename[: -len(f".opus")]
        prefix = "Bj\u00f6rk - "
        # everything after the ASCII "Björk - " scaffolding is complete "é" characters
        rest = stem[len(prefix) : -len(f" ({n})")]
        assert rest == "\u00e9" * (len(rest.encode("utf-8")) // 2)
        results.add(result)
    assert len(results) == 4


def test_collision_suffix_truncates_an_unbounded_input_safely() -> None:
    # Even if a caller passes an over-long filename directly, the suffixed
    # result stays within the filename budget and ends with the suffix.
    overlong = "Artist/Album/" + "B" * 400 + ".opus"
    result = with_collision_suffix(overlong, 2)
    directory, album, filename = result.split("/")
    assert (directory, album) == ("Artist", "Album")
    assert filename.endswith(" (2).opus")
    assert len(filename.encode("utf-8")) <= MAX_FILENAME_BYTES
    assert filename.startswith("B" * 10)
