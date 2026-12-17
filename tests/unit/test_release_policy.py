"""Table-driven tests for ytm_sync.domain.release_policy (pure, offline, no network)."""

from __future__ import annotations

import copy
import itertools

import pytest

from ytm_sync.domain.release_policy import (
    ALBUM_ALIGNMENT_THRESHOLD,
    ALBUM_GATE,
    ARTIST_GATE,
    GENRE_LIMIT,
    TITLE_GATE,
    TITLE_ONLY_GATE,
    MatchQuery,
    album_similarity,
    albums_align,
    choose_match,
    extract_recording_genres,
    select_release,
)

_MISSING = object()


# ---------------------------------------------------------------------------
# MusicBrainz-shaped fixtures (search JSON uses "releases"; lookup uses
# "release-list" -- both shapes are covered).
# ---------------------------------------------------------------------------


def artist(name: str, artist_id: str | None = None) -> dict:
    return {"id": artist_id or f"aid-{name}", "name": name, "sort-name": name}


def credits(*names: str) -> list[dict]:
    return [{"name": name, "artist": artist(name)} for name in names]


def release(
    id: str = "rel-1",
    *,
    title: str = "Album",
    status: str | None = "Official",
    country: str | None = None,
    events: list | None = None,
    date: str | None = None,
    rg: str | None = "rg-1",
    labels: list | None = None,
    **extra,
) -> dict:
    rel: dict = {"id": id, "title": title}
    if status is not None:
        rel["status"] = status
    if country is not None:
        rel["country"] = country
    if events is not None:
        rel["release-event-list"] = events
    if date is not None:
        rel["date"] = date
    if rg is not None:
        rel["release-group"] = {"id": rg, "title": title, "primary-type": "Album"}
    if labels is not None:
        rel["label-info-list"] = labels
    rel.update(extra)
    return rel


def recording(
    id: str = "rec-1",
    *,
    title: str = "Song",
    artists: tuple[str, ...] | None = ("Artist",),
    score: object = 100,
    releases: object = _MISSING,
    releases_key: str = "releases",
    tags: list | None = None,
    tag_key: str = "tag-list",
    isrcs: list | None = None,
    **extra,
) -> dict:
    rec: dict = {"id": id, "title": title}
    if artists is not None:
        rec["artist-credit"] = credits(*artists)
    if score is not _MISSING:
        rec["score"] = score
    if releases is not _MISSING:
        rec[releases_key] = list(releases)  # type: ignore[arg-type]
    if tags is not None:
        rec[tag_key] = tags
    if isrcs is not None:
        rec["isrc-list"] = isrcs
    rec.update(extra)
    return rec


def chosen_id(releases, **kwargs) -> str | None:
    selected = select_release(releases, **kwargs)
    return None if selected is None else selected["id"]


# ---------------------------------------------------------------------------
# Documented constants
# ---------------------------------------------------------------------------


def test_policy_constants_are_the_documented_ones() -> None:
    assert (TITLE_GATE, TITLE_ONLY_GATE, ARTIST_GATE, ALBUM_GATE) == (82.0, 92.0, 75.0, 80.0)
    assert ALBUM_ALIGNMENT_THRESHOLD == 90.0
    assert TITLE_ONLY_GATE > TITLE_GATE
    assert GENRE_LIMIT == 5


# ---------------------------------------------------------------------------
# Scoring: confident matches
# ---------------------------------------------------------------------------


def test_exact_match_with_score_100_scores_100() -> None:
    rec = recording(id="rec-1", title="Never Gonna Give You Up", artists=("Rick Astley",), score=100)
    query = MatchQuery("Never Gonna Give You Up", ("Rick Astley",))
    match = choose_match([rec], query)
    assert match is not None
    assert match.recording is rec
    assert match.release is None
    # No query album -> nothing can be misaligned (release-derived fields are
    # still never emitted without a release).
    assert match.release_aligned is True
    assert match.confidence == 100.0
    assert match.title_similarity == 100.0
    assert match.artist_similarity == 100.0
    assert match.album_similarity is None
    assert match.recording_genres == ()
    assert match.release_group_id is None


@pytest.mark.parametrize("recording_id", ["rec-1", "rec-2"])
def test_exact_match_without_mb_score_still_scores_100(recording_id: str) -> None:
    rec = recording(id=recording_id, score=_MISSING)
    match = choose_match([rec], MatchQuery("Song", ("Artist",)))
    assert match is not None
    assert match.confidence == 100.0
    assert match.title_similarity == 100.0
    assert match.artist_similarity == 100.0


@pytest.mark.parametrize("score", ["100", 100.0, " 100 "])
def test_mb_score_accepts_numeric_strings_and_floats(score: object) -> None:
    rec = recording(score=score)
    match = choose_match([rec], MatchQuery("Song", ("Artist",)))
    assert match is not None
    assert match.confidence == 100.0


FUZZY_POSITIVE_CASES = [
    # (query title, query artists, candidate title, candidate artists, score)
    # MB score present: confidence = (.50*rel + .22*title + .10*artist) / .82
    ("Song", ("The Beatles",), "Song", ("Beatles",), 100, 100.0, 77.78, 97.29),
    # MB score absent: confidence = (.22*title + .10*artist) / .32
    ("Song", ("The Beatles",), "Song", ("Beatles",), _MISSING, 100.0, 77.78, 93.06),
    # extra "(Live)" on a long title: title similarity 90.20 still above the gate
    (
        "Never Gonna Give You Up",
        ("Rick Astley",),
        "Never Gonna Give You Up (Live)",
        ("Rick Astley",),
        100,
        90.2,
        100.0,
        None,
    ),
]


@pytest.mark.parametrize(
    "query_title, query_artists, rec_title, rec_artists, score, exp_title, exp_artist, exp_confidence",
    FUZZY_POSITIVE_CASES,
)
def test_fuzzy_matches_use_documented_blend(
    query_title: str,
    query_artists: tuple[str, ...],
    rec_title: str,
    rec_artists: tuple[str, ...],
    score: object,
    exp_title: float,
    exp_artist: float,
    exp_confidence: float | None,
) -> None:
    rec = recording(title=rec_title, artists=rec_artists, score=score)
    match = choose_match([rec], MatchQuery(query_title, query_artists))
    assert match is not None
    assert match.title_similarity == pytest.approx(exp_title, abs=0.011)
    assert match.artist_similarity == pytest.approx(exp_artist, abs=0.011)
    if exp_confidence is None:
        # .50*100 + .22*90.2 + .10*100 = 79.844; / .82 = 97.37
        assert match.confidence == pytest.approx(97.37, abs=0.01)
    else:
        assert match.confidence == pytest.approx(exp_confidence, abs=0.011)


NORMALISATION_CASES = [
    # title, artists, candidate title, candidate artists
    ("D\u00e9j\u00e0 Vu", ("Beyonc\u00e9",), "Deja Vu", ("Beyonce",)),  # diacritics folded
    ("Back in Black", ("AC/DC",), "Back in Black", ("AC DC",)),  # punctuation folded
    ("The Boxer", ("Simon & Garfunkel",), "The Boxer", ("Simon and Garfunkel",)),  # & == and
    ("Don't Stop Me Now", ("Queen",), "Dont Stop Me Now", ("Queen",)),  # apostrophes ignored
    ("SONG TITLE", ("Artist",), "song title", ("artist",)),  # case-insensitive
    ("Song, Pt. 1", ("Artist",), "Song Pt 1", ("Artist",)),  # punctuation ignored
    ("Song (Official Video)", ("Artist",), "Song", ("Artist",)),  # query noise tolerated
    ("Song", ("Artist",), "Song - Remastered 2011", ("Artist",)),  # candidate noise removed
    ("Song", ("Artist",), "Song [HD]", ("Artist",)),
]


@pytest.mark.parametrize("q_title, q_artists, r_title, r_artists", NORMALISATION_CASES)
def test_text_normalisation_yields_perfect_similarity(
    q_title: str, q_artists: tuple[str, ...], r_title: str, r_artists: tuple[str, ...]
) -> None:
    rec = recording(title=r_title, artists=r_artists, score=100)
    match = choose_match([rec], MatchQuery(q_title, q_artists))
    assert match is not None
    assert match.title_similarity == 100.0
    assert match.artist_similarity == 100.0
    assert match.confidence == 100.0


def test_primary_artist_is_compared_with_the_candidates_primary_credit() -> None:
    query = MatchQuery("Die With A Smile", ("Lady Gaga", "Bruno Mars"))
    both = recording(id="both", title="Die With A Smile", artists=("Lady Gaga", "Bruno Mars"), score=100)
    match = choose_match([both], query)
    assert match is not None
    assert match.artist_similarity == 100.0

    # The second credited artist alone is not the primary artist.
    lone_bruno = recording(id="bruno", title="Die With A Smile", artists=("Bruno Mars",), score=100)
    assert choose_match([lone_bruno], query) is None


def test_join_phrases_in_artist_credit_are_ignored() -> None:
    rec = {
        "id": "rec-join",
        "title": "Song",
        "score": 100,
        "artist-credit": [
            {"name": "Artist", "artist": {"id": "a1", "name": "Artist"}},
            " feat. ",
            {"name": "Guest", "artist": {"id": "a2", "name": "Guest"}},
        ],
    }
    match = choose_match([rec], MatchQuery("Song", ("Artist",)))
    assert match is not None
    assert match.artist_similarity == 100.0


# ---------------------------------------------------------------------------
# Scoring: gated / rejected candidates
# ---------------------------------------------------------------------------


def test_unrelated_recording_is_rejected_even_with_score_100() -> None:
    rec = recording(title="Bohemian Rhapsody", artists=("Queen",), score=100)
    assert choose_match([rec], MatchQuery("Never Gonna Give You Up", ("Rick Astley",))) is None


def test_same_title_by_a_different_artist_is_rejected() -> None:
    rec = recording(title="Hello", artists=("Lionel Richie",), score=100)
    assert choose_match([rec], MatchQuery("Hello", ("Adele",))) is None


def test_artist_gate_rejects_dissimilar_primary_artist() -> None:
    rec = recording(title="Song", artists=("Adele Tribute",), score=100)
    assert choose_match([rec], MatchQuery("Song", ("Adele",))) is None


def test_title_gate_rejects_prefix_only_title_match() -> None:
    # token_sort_ratio("hello", "hello goodbye") == 55.56 < 82: no substring credit.
    rec = recording(title="Hello, Goodbye", artists=("Adele",), score=100)
    assert choose_match([rec], MatchQuery("Hello", ("Adele",))) is None


def test_title_gate_is_inclusive_at_82() -> None:
    # "Song Title" vs "Song Title (Live)" -> 80.0, below the 82 gate.
    rec = recording(title="Song Title (Live)", artists=("Artist",), score=100)
    assert choose_match([rec], MatchQuery("Song Title", ("Artist",))) is None
    # "Song, Pt. 1" vs "Song, Part 1" -> exactly 90.0 -> passes.
    rec2 = recording(title="Song, Part 1", artists=("Artist",), score=100)
    match = choose_match([rec2], MatchQuery("Song, Pt. 1", ("Artist",)))
    assert match is not None
    assert match.title_similarity == 90.0


def test_non_noise_parentheticals_make_a_different_title() -> None:
    for title in ("Song (Reprise)", "Song (Acoustic)", "Song (Live at Wembley)", "Song (From Barbie)"):
        rec = recording(title=title, artists=("Artist",), score=100)
        assert choose_match([rec], MatchQuery("Song", ("Artist",))) is None, title


def test_candidate_without_any_artist_credit_is_rejected_for_a_real_artist_query() -> None:
    bare = {"id": "rec-bare", "title": "Song", "score": 100}
    assert choose_match([bare], MatchQuery("Song", ("Artist",))) is None
    no_credit = recording(artists=None)
    assert choose_match([no_credit], MatchQuery("Song", ("Artist",))) is None


@pytest.mark.parametrize("score", [0, 20, 40, 60, 70, "70"])
def test_low_mb_relevance_is_rejected_for_exact_text(score: object) -> None:
    # Exact title/artist, no query album: confidence = (.50*score + .32) / .82.
    # score 70 -> 81.71 < 82; score 72 -> 82.93 >= 82.
    rec = recording(score=score)
    assert choose_match([rec], MatchQuery("Song", ("Artist",))) is None


def test_mb_relevance_blend_boundary() -> None:
    low = recording(id="rec-70", score=70)
    assert choose_match([low], MatchQuery("Song", ("Artist",))) is None
    ok = recording(id="rec-72", score=72)
    match = choose_match([ok], MatchQuery("Song", ("Artist",)))
    assert match is not None
    assert match.confidence == pytest.approx(82.93, abs=0.01)


def test_album_match_reweights_relevance_and_has_an_inclusive_threshold_boundary() -> None:
    query = MatchQuery("Song", ("Artist",), "Album")

    def one(score: object) -> dict:
        return recording(
            title="Song",
            artists=("Artist",),
            score=score,
            releases=[release(id="rel-1", title="Album")],
        )

    # Exact title/artist/album: confidence = .50*score + .50.
    assert choose_match([one(60)], query) is None  # 80.0
    match = choose_match([one(64)], query)  # 82.0 exactly -> passes
    assert match is not None
    assert match.confidence == 82.0
    higher = choose_match([one(65)], query)
    assert higher is not None
    assert higher.confidence == pytest.approx(82.5, abs=0.01)


def test_recording_without_release_info_is_still_relevance_blended_against_threshold() -> None:
    query = MatchQuery("Song", ("Artist",), "Some Album")
    # No releases: album is not a scoring component; .50/.22/.10 renormalise.
    low = recording(score=70)
    assert choose_match([low], query) is None  # (35+32)/.82 = 81.71
    ok = recording(score=72)
    match = choose_match([ok], query)
    assert match is not None
    assert match.album_similarity is None
    assert match.confidence == pytest.approx(82.93, abs=0.01)


def test_threshold_parameter_and_inclusive_boundary() -> None:
    query = MatchQuery("Song", ("The Beatles",))
    rec = recording(artists=("Beatles",), score=_MISSING)  # confidence 93.06
    assert choose_match([rec], query, threshold=93.0) is not None
    assert choose_match([rec], query, threshold=93.06) is not None  # exactly at threshold passes
    assert choose_match([rec], query, threshold=93.07) is None
    assert choose_match([rec], query, threshold=100.0) is None
    assert choose_match([rec], query, threshold=0.0) is not None


def test_no_candidates_returns_none() -> None:
    query = MatchQuery("Song", ("Artist",))
    assert choose_match([], query) is None
    assert choose_match(None, query) is None
    assert choose_match([], query, threshold=0.0) is None
    assert choose_match([recording(title="Other", artists=("Nobody",))], query) is None


def test_every_candidate_below_threshold_returns_none() -> None:
    query = MatchQuery("Song", ("Artist",))
    weak = [
        recording(id="a", title="Song", artists=("Artist",), score=10),
        recording(id="b", title="Different Words Entirely", artists=("Artist",), score=100),
        recording(id="c", title="Song", artists=("Someone Else",), score=100),
    ]
    assert choose_match(weak, query) is None
    for candidate in weak:
        assert choose_match([candidate], query) is None


# ---------------------------------------------------------------------------
# Title-only (no real artist) scoring with the stricter gate
# ---------------------------------------------------------------------------

TITLE_ONLY_QUERIES = [
    (),
    ("",),
    ("   ",),
    ("Unknown Artist",),
    ("unknown artist",),
    ("  UNKNOWN ARTIST  ",),
]


@pytest.mark.parametrize("artists", TITLE_ONLY_QUERIES)
def test_no_real_artist_uses_title_only_scoring(artists: tuple[str, ...]) -> None:
    # The candidate artist is deliberately unrelated: it must not matter.
    rec = recording(title="Song", artists=("Completely Different Artist",), score=100)
    match = choose_match([rec], MatchQuery("Song", artists))
    assert match is not None
    assert match.artist_similarity is None
    assert match.title_similarity == 100.0
    assert match.confidence == 100.0


def test_title_only_ignores_missing_candidate_artist_credit() -> None:
    bare = {"id": "rec-bare", "title": "Song", "score": 100}
    match = choose_match([bare], MatchQuery("Song", ()))
    assert match is not None
    assert match.artist_similarity is None


def test_title_only_relevance_blend_and_low_confidence() -> None:
    # .50*score + .22*100, renormalised over .72.
    low = recording(title="Song", artists=("Anyone",), score=70)  # 79.17 < 82
    assert choose_match([low], MatchQuery("Song", ())) is None
    ok = recording(title="Song", artists=("Anyone",), score=80)  # 86.11
    match = choose_match([ok], MatchQuery("Song", ()))
    assert match is not None
    assert match.artist_similarity is None
    assert match.confidence == pytest.approx(86.11, abs=0.01)


def test_title_only_gate_is_stricter_than_the_artist_present_gate() -> None:
    # title similarity == 90.0 ("Song, Pt. 1" vs "Song, Part 1").
    query_real = MatchQuery("Song, Pt. 1", ("Artist",))
    query_title_only = MatchQuery("Song, Pt. 1", ())
    real = recording(title="Song, Part 1", artists=("Artist",), score=100)
    any_artist = recording(title="Song, Part 1", artists=("Nobody In Particular",), score=100)

    accepted = choose_match([real], query_real)
    assert accepted is not None
    assert accepted.title_similarity == 90.0
    assert accepted.confidence == pytest.approx(97.32, abs=0.01)

    # 90.0 clears the normal 82 gate but not the stricter 92 title-only gate.
    assert TITLE_GATE <= 90.0 < TITLE_ONLY_GATE
    assert choose_match([any_artist], query_title_only) is None


def test_title_only_accepts_titles_above_the_stricter_gate() -> None:
    # "Song Title" vs "Song Titles" -> 95.24 >= 92.
    rec = recording(title="Song Titles", artists=("Nobody",), score=100)
    match = choose_match([rec], MatchQuery("Song Title", ()))
    assert match is not None
    assert match.title_similarity == 95.24
    assert match.artist_similarity is None
    assert match.confidence == pytest.approx(98.55, abs=0.01)


def test_title_only_album_gate_still_applies_when_query_has_an_album() -> None:
    query = MatchQuery("Song", (), "Target Album")
    wrong = recording(title="Song", artists=("Nobody",), score=100, releases=[release(title="Other Album")])
    assert choose_match([wrong], query) is None
    right = recording(title="Song", artists=("Nobody",), score=100, releases=[release(title="Target Album")])
    match = choose_match([right], query)
    assert match is not None
    assert match.artist_similarity is None
    assert match.album_similarity == 100.0
    assert match.confidence == 100.0


# ---------------------------------------------------------------------------
# Album similarity, album gate and release alignment
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "query_album, release_title, expected",
    [
        ("Whenever You Need Somebody", "Whenever You Need Somebody", 100.0),
        ("Whenever You Need Somebody (Deluxe Edition)", "Whenever You Need Somebody", 100.0),
        ("The Dark Side of the Moon", "Dark Side of the Moon", 91.3),
        ("The Dark Side of the Moon", "The Dark Side of the Moon (Remastered 2011)", 100.0),
        ("1989 (Deluxe Edition)", "1989 (Deluxe)", 100.0),
        ("Abbey Road", "Abbey Road (Remastered)", 100.0),
        ("Album A", "Album B", 71.43),
        ("Target Album", "Other Album", 69.57),
        ("Greatest Hits", "Greatest Hits II", 89.66),
        ("Target Album", "", 0.0),
        ("", "Target Album", 0.0),
    ],
)
def test_album_similarity(query_album: str, release_title: str, expected: float) -> None:
    assert album_similarity(query_album, release_title) == pytest.approx(expected, abs=0.011)


@pytest.mark.parametrize(
    "query_album, release_title, aligned",
    [
        # absent or noise-only query album: nothing to misalign
        ("", "Anything", True),
        ("   ", "Anything", True),
        ("(Deluxe Edition)", "Anything", True),
        # aligned (>= 90.0)
        ("Target Album", "Target Album", True),
        ("Target Album", "Target Album (Deluxe Edition)", True),
        ("Target Album (Deluxe Edition)", "Target Album", True),
        ("The Dark Side of the Moon", "Dark Side of the Moon", True),
        ("Song, Pt. 1", "Song, Part 1", True),  # exactly 90.0, inclusive
        # not aligned
        ("Greatest Hits", "Greatest Hits II", False),  # 89.66
        ("Target Album", "Other Album", False),
        ("Album A", "Album B", False),
        ("Target Album", "", False),
    ],
)
def test_albums_align(query_album: str, release_title: str, aligned: bool) -> None:
    assert albums_align(query_album, release_title) is aligned


def test_same_titled_track_on_a_different_album_is_not_selected() -> None:
    query = MatchQuery("Intro", ("Artist",), "Target Album")
    wrong = recording(
        id="rec-wrong",
        title="Intro",
        artists=("Artist",),
        score=100,
        releases=[release(id="rel-wrong", title="Other Album", rg="rg-wrong")],
    )
    right = recording(
        id="rec-right",
        title="Intro",
        artists=("Artist",),
        score=85,
        releases=[release(id="rel-right", title="Target Album", rg="rg-right")],
    )
    for candidates in ([wrong, right], [right, wrong]):
        match = choose_match(candidates, query)
        assert match is not None
        assert match.recording is right
        assert match.release is not None and match.release["id"] == "rel-right"
        assert match.release_group_id == "rg-right"
        assert match.release_aligned is True
    # The wrong-album candidate is rejected by the album gate on its own.
    assert choose_match([wrong], query) is None


def test_album_gate_is_inclusive_at_80_and_unaligned_release_is_not_applied() -> None:
    # album similarity "Song Title" vs "Song Title Live" == 80.0 -> passes the
    # gate, but is below the 90.0 alignment threshold -> release_aligned False.
    query = MatchQuery("Song Title", ("Artist",), "Song Title")
    rec = recording(
        title="Song Title",
        artists=("Artist",),
        score=100,
        releases=[release(id="rel-live", title="Song Title Live", rg="rg-live")],
    )
    assert album_similarity("Song Title", "Song Title Live") == 80.0
    match = choose_match([rec], query)
    assert match is not None
    assert match.album_similarity == 80.0
    assert match.release is not None and match.release["id"] == "rel-live"
    assert match.release_aligned is False
    assert match.release_group_id == "rg-live"
    # .50*100 + .22*100 + .10*100 + .18*80 = 96.4
    assert match.confidence == pytest.approx(96.4, abs=0.01)


def test_gray_band_album_similarity_keeps_recording_fields_but_not_release_fields() -> None:
    query = MatchQuery("Song", ("Artist",), "Greatest Hits")
    rec = recording(
        id="rec-1",
        title="Song",
        artists=("Artist",),
        score=100,
        releases=[release(id="rel-1", title="Greatest Hits II", rg="rg-1")],
    )
    match = choose_match([rec], query)
    assert match is not None
    assert match.album_similarity == 89.66
    assert 80.0 <= match.album_similarity < 90.0
    assert match.album_similarity < ALBUM_ALIGNMENT_THRESHOLD
    assert match.release is not None and match.release["id"] == "rel-1"
    assert match.release_aligned is False
    assert match.release_group_id == "rg-1"  # chosen release's group, for genre fallback
    # .50*100 + .22*100 + .10*100 + .18*89.66 = 98.1388
    assert match.confidence == pytest.approx(98.14, abs=0.01)


def test_album_alignment_is_ranked_before_official_status_and_country() -> None:
    query = MatchQuery("Intro", ("Artist",), "Target Album (Deluxe Edition)")
    other = release(
        id="rel-other", title="Other Album", status="Official", country="XW", date="1999-01-01", rg="rg-other"
    )
    target = release(
        id="rel-target", title="Target Album", status="Bootleg", country="US", date="2020-01-01", rg="rg-target"
    )
    rec = recording(title="Intro", artists=("Artist",), score=100, releases=[other, target])
    match = choose_match([rec], query)
    assert match is not None
    assert match.release is not None and match.release["id"] == "rel-target"
    assert match.release_aligned is True
    assert match.album_similarity == 100.0  # "Target Album (Deluxe Edition)" cleaned -> "Target Album"
    assert match.release_group_id == "rg-target"
    assert match.confidence == 100.0


def test_candidate_with_releases_but_no_release_titles_is_not_album_gated_but_unaligned() -> None:
    query = MatchQuery("Song", ("Artist",), "Target Album")
    rec = recording(
        title="Song",
        artists=("Artist",),
        score=100,
        releases=[{"id": "rel-untitled", "status": "Official"}],
    )
    match = choose_match([rec], query)
    assert match is not None
    assert match.album_similarity is None
    assert match.release is not None and match.release["id"] == "rel-untitled"
    assert match.release_aligned is False
    assert match.confidence == 100.0


def test_no_query_album_marks_selected_release_aligned_and_reports_no_album_similarity() -> None:
    query = MatchQuery("Song", ("Artist",))
    rec = recording(
        title="Song",
        artists=("Artist",),
        score=100,
        releases=[release(id="rel-1", title="Whatever Album", rg="rg-1")],
    )
    match = choose_match([rec], query)
    assert match is not None
    assert match.album_similarity is None
    assert match.release is not None and match.release["id"] == "rel-1"
    assert match.release_aligned is True
    assert match.release_group_id == "rg-1"


@pytest.mark.parametrize("album", ["", "   ", "(Deluxe Edition)", None])
def test_blank_or_noise_only_query_album_is_treated_as_absent(album: object) -> None:
    query = MatchQuery("Song", ("Artist",), album)  # type: ignore[arg-type]
    rec = recording(
        title="Song",
        artists=("Artist",),
        score=100,
        releases=[release(id="rel-1", title="Completely Different Album", rg="rg-1")],
    )
    match = choose_match([rec], query)
    assert match is not None
    assert match.album_similarity is None
    assert match.release_aligned is True
    assert match.release is not None and match.release["id"] == "rel-1"


def test_candidate_without_releases_is_unaligned_when_a_query_album_is_present() -> None:
    query = MatchQuery("Song", ("Artist",), "Target Album")
    rec = recording(title="Song", artists=("Artist",), score=100)
    match = choose_match([rec], query)
    assert match is not None
    assert match.album_similarity is None
    assert match.release is None
    assert match.release_aligned is False
    assert match.release_group_id is None
    assert match.confidence == 100.0


# ---------------------------------------------------------------------------
# release_group_id: chosen release's group only
# ---------------------------------------------------------------------------


def test_release_group_id_comes_from_the_selected_release_not_the_first_listed() -> None:
    query = MatchQuery("Song", ("Artist",))
    other = release(id="rel-other", title="Album", status="Official", country="XW", date="2025-01-01", rg="rg-other")
    target = release(id="rel-target", title="Album", status="Official", country="XW", date="2010-01-01", rg="rg-target")
    rec = recording(title="Song", artists=("Artist",), score=100, releases=[other, target])
    for candidates in ([other, target], [target, other]):
        match = choose_match([recording(releases=candidates)], query)
        assert match is not None
        assert match.release is not None and match.release["id"] == "rel-target"
        assert match.release_group_id == "rg-target"


def test_release_group_id_is_none_when_the_selected_release_has_no_group() -> None:
    # rel-a wins the id tie-break but has no release-group; rel-z's group must
    # never leak into the result.
    rel_a = {"id": "rel-a", "title": "Album", "status": "Official", "date": "2020"}
    rel_z = release(id="rel-z", title="Album", status="Official", date="2020", rg="rg-other")
    rec = recording(title="Song", artists=("Artist",), score=100, releases=[rel_z, rel_a])
    match = choose_match([rec], MatchQuery("Song", ("Artist",)))
    assert match is not None
    assert match.release is not None and match.release["id"] == "rel-a"
    assert match.release_group_id is None


def test_release_group_id_accepts_camel_and_snake_release_group_keys() -> None:
    rec = {
        "id": "rec-x",
        "title": "Song",
        "score": 100,
        "artist-credit": credits("Artist"),
        "releases": [
            {"id": "rel-x", "title": "Album", "status": "Official", "release_group": {"id": "rg-snake"}}
        ],
    }
    match = choose_match([rec], MatchQuery("Song", ("Artist",)))
    assert match is not None
    assert match.release_aligned is True
    assert match.release_group_id == "rg-snake"


# ---------------------------------------------------------------------------
# choose_match: deterministic tie-breaks and input tolerance
# ---------------------------------------------------------------------------


def test_ties_break_by_ascending_recording_id_regardless_of_listing_order() -> None:
    query = MatchQuery("Song", ("Artist",))
    rec_b = recording(id="rec-b", title="Song", artists=("Artist",), score=100)
    rec_a = recording(id="rec-a", title="Song", artists=("Artist",), score=100)
    for candidates in ([rec_b, rec_a], [rec_a, rec_b]):
        match = choose_match(candidates, query)
        assert match is not None
        assert match.recording["id"] == "rec-a"
        assert match.confidence == 100.0


def test_higher_confidence_beats_a_smaller_recording_id() -> None:
    query = MatchQuery("Song", ("The Beatles",))
    fuzzy = recording(id="rec-a", title="Song", artists=("Beatles",), score=100)  # confidence 97.29
    exact = recording(id="rec-z", title="Song", artists=("The Beatles",), score=100)  # 100.0
    for candidates in ([fuzzy, exact], [exact, fuzzy]):
        match = choose_match(candidates, query)
        assert match is not None
        assert match.recording["id"] == "rec-z"
        assert match.confidence == 100.0


def test_three_way_tie_picks_lexicographically_smallest_id() -> None:
    query = MatchQuery("Song", ("Artist",))
    recs = [
        recording(id="rec-c", title="Song", artists=("Artist",), score=100),
        recording(id="rec-a", title="Song", artists=("Artist",), score=100),
        recording(id="rec-b", title="Song", artists=("Artist",), score=100),
    ]
    for order in itertools.permutations(recs):
        match = choose_match(list(order), query)
        assert match is not None
        assert match.recording["id"] == "rec-a"


def test_recordings_may_be_any_iterable_and_non_mappings_are_skipped() -> None:
    query = MatchQuery("Song", ("Artist",))
    rec = recording(id="rec-1", title="Song", artists=("Artist",), score=100)
    generator = (item for item in [None, "junk", 42, rec])
    match = choose_match(generator, query)
    assert match is not None
    assert match.recording is rec
    match2 = choose_match([None, "junk", rec], query)
    assert match2 is not None and match2.recording is rec


@pytest.mark.parametrize("artists", [(None,), ("",), ("   ",)])
def test_only_blank_artist_entries_mean_title_only_scoring(artists: tuple) -> None:
    query = MatchQuery("Song", artists)
    rec = recording(title="Song", artists=("Artist",), score=100)
    match = choose_match([rec], query)
    assert match is not None
    assert match.artist_similarity is None
    assert match.confidence == 100.0


@pytest.mark.parametrize("artists", [(" ", "Artist"), ("", "Artist", "Other")])
def test_blank_leading_artist_entries_are_skipped_when_finding_the_primary(artists: tuple) -> None:
    query = MatchQuery("Song", artists)
    rec = recording(title="Song", artists=("Artist",), score=100)
    match = choose_match([rec], query)
    assert match is not None
    assert match.artist_similarity == 100.0


def test_choose_match_handles_lookup_style_release_list_key() -> None:
    rec = recording(
        title="Song",
        artists=("Artist",),
        score=100,
        releases=[release(id="rel-list", title="Album", rg="rg-list")],
        releases_key="release-list",
    )
    match = choose_match([rec], MatchQuery("Song", ("Artist",), "Album"))
    assert match is not None
    assert match.release is not None and match.release["id"] == "rel-list"
    assert match.release_group_id == "rg-list"
    assert match.release_aligned is True


# ---------------------------------------------------------------------------
# select_release: pure, deterministic ordering
# ---------------------------------------------------------------------------


def test_select_release_empty_inputs() -> None:
    assert select_release([]) is None
    assert select_release(None) is None
    assert select_release(()) is None
    assert select_release(iter([])) is None
    assert select_release([None, "junk"]) is None  # type: ignore[list-item]


def test_select_release_accepts_any_iterable_and_returns_the_original_mapping() -> None:
    r1 = release(id="rel-1", title="Album")
    r2 = release(id="rel-2", title="Album", status="Bootleg")
    chosen = select_release(iter([r2, r1]))
    assert chosen is r1


def test_select_release_does_not_mutate_inputs() -> None:
    releases = [
        release(id="rel-us", country="US", date="1990-01-01", labels=[{"label": {"name": "L"}}]),
        release(id="rel-xw", country="XW", date="2020-01-01", events=[{"area": {"iso-3166-1-code-list": ["US"]}}]),
    ]
    snapshot = copy.deepcopy(releases)
    selected = select_release(releases, preferred_album="Album")
    assert selected is not None
    assert releases == snapshot


def test_official_status_is_preferred_over_unofficial() -> None:
    unofficial = release(id="a-unofficial", status="Bootleg", country="XW", date="1990-01-01")
    official = release(id="z-official", status="Official", country="US", date="2020-01-01")
    for order in ([unofficial, official], [official, unofficial]):
        assert chosen_id(order) == "z-official"


def test_official_status_is_case_insensitive_and_missing_status_is_unofficial() -> None:
    upper = release(id="z-upper", status="OFFICIAL", country="US", date="2020-01-01")
    missing = {"id": "a-missing", "title": "Album", "country": "XW", "date": "1990-01-01"}
    promo = release(id="a-promo", status="Promotion", country="XW", date="1990-01-01")
    for candidates in ([missing, upper], [promo, upper], [upper, missing, promo]):
        assert chosen_id(candidates) == "z-upper"


def test_preferred_country_xw_beats_us_for_official_releases() -> None:
    us = release(id="a-us", country="US", date="1990-01-01")
    xw = release(id="z-xw", country="XW", date="2020-01-01")
    for order in ([us, xw], [xw, us]):
        assert chosen_id(order) == "z-xw"
    # The preference order is a parameter.
    assert chosen_id([us, xw], preferred_countries=("US", "XW")) == "a-us"
    # Country codes are compared case-insensitively.
    lower = release(id="z-lower", country="xw", date="2020-01-01")
    assert chosen_id([us, lower]) == "z-lower"


def test_preferred_country_uses_release_event_iso_codes_too() -> None:
    # US only via release-event ISO code.
    us_event = release(
        id="a-us-event",
        country=None,
        events=[{"date": "1990", "area": {"name": "United States", "iso-3166-1-code-list": ["US"]}}],
        date="1990-01-01",
    )
    xw_top = release(id="z-xw-top", country="XW", date="2020-01-01")
    for order in ([us_event, xw_top], [xw_top, us_event]):
        assert chosen_id(order) == "z-xw-top"

    # XW only via release-event ISO code beats a top-level US / plain US release.
    xw_event = release(
        id="z-xw-event",
        country="US",
        events=[{"area": {"iso-3166-1-code-list": ["xw"]}}],
    )
    us_plain = release(id="a-us", country="US", date="1990-01-01")
    for order in ([us_plain, xw_event], [xw_event, us_plain]):
        assert chosen_id(order) == "z-xw-event"

    # XW in one event and US in another still counts as XW (earliest preferred).
    multi_event = release(
        id="z-multi",
        country=None,
        events=[
            {"area": {"iso-3166-1-code-list": ["US"]}},
            {"area": {"iso-3166-1-code-list": ["XW"]}},
        ],
    )
    assert chosen_id([us_plain, multi_event]) == "z-multi"


def test_releases_matching_no_preferred_country_rank_after_preferred_ones() -> None:
    gb = release(id="a-gb", country="GB", date="1990-01-01")
    us = release(id="z-us", country="US", date="2020-01-01")
    assert chosen_id([gb, us]) == "z-us"
    assert chosen_id([gb, us], preferred_countries=("GB", "JP")) == "a-gb"
    # With no preferred countries at all, country is ignored and the earliest date wins.
    us_old = release(id="b-us-old", country="US", date="1990-01-01")
    xw_new = release(id="a-xw-new", country="XW", date="2020-01-01")
    assert chosen_id([us_old, xw_new], preferred_countries=()) == "b-us-old"
    # Custom preference order is honoured.
    jp = release(id="a-jp", country="JP", date="1990-01-01")
    gb2 = release(id="z-gb", country="GB", date="2020-01-01")
    assert chosen_id([jp, gb2], preferred_countries=("GB", "JP")) == "z-gb"


def test_earliest_date_breaks_country_ties() -> None:
    earlier = release(id="z-earlier", country="XW", date="2019-12-31")
    later = release(id="a-later", country="XW", date="2020-05-01")
    for order in ([earlier, later], [later, earlier]):
        assert chosen_id(order) == "z-earlier"


@pytest.mark.parametrize(
    "date_a, date_b, expected",
    [
        # earliest calendar date wins; ids deliberately oppose the date order
        ("2019-12-31", "2020-05-01", "a"),
        ("2020-05-01", "2019-12-31", "b"),
        # partial dates: missing components sort as earliest within the known prefix
        ("2019", "2019-05-01", "a"),  # year-only is treated as earlier than a full date in that year
        ("2019-05", "2019-05-02", "a"),  # month-only earlier than a day in that month
        ("2018-12-31", "2019", "a"),
        ("2019-05-01", "2020-01-01", "a"),
        # missing / unparseable dates sort after any real date
        (None, "2025-01-01", "b"),
        ("", "2025-01-01", "b"),
        ("TBD", "2025-01-01", "b"),
        (None, "TBD", "a"),  # both missing: tie falls through to release id
        # numeric prefixes with more precision than YYYY-MM-DD are parsed by prefix
        ("2019-05-01", "2019-05-02", "a"),
    ],
)
def test_earliest_date_ordering(date_a: str | None, date_b: str | None, expected: str) -> None:
    a = release(id="a", country="XW", date=date_a)
    b = release(id="b", country="XW", date=date_b)
    for order in ([a, b], [b, a]):
        assert chosen_id(order) == expected


def test_release_id_breaks_remaining_ties() -> None:
    rel_b = release(id="rel-b", country="XW", date="2020-01-01")
    rel_a = release(id="rel-a", country="XW", date="2020-01-01")
    for order in ([rel_b, rel_a], [rel_a, rel_b]):
        assert chosen_id(order) == "rel-a"
    three = [
        release(id="rel-c", country="XW", date="2020-01-01"),
        release(id="rel-a", country="XW", date="2020-01-01"),
        release(id="rel-b", country="XW", date="2020-01-01"),
    ]
    for order in itertools.permutations(three):
        assert chosen_id(list(order)) == "rel-a"


def test_album_alignment_outranks_official_status_country_date_and_id() -> None:
    official_other = release(
        id="a-other", title="Other Album", status="Official", country="XW", date="1990-01-01", rg="rg-other"
    )
    aligned_bootleg = release(
        id="z-target", title="Target Album", status="Bootleg", country="US", date="2020-01-01", rg="rg-target"
    )
    for order in ([official_other, aligned_bootleg], [aligned_bootleg, official_other]):
        assert chosen_id(order, preferred_album="Target Album") == "z-target"


def test_album_alignment_uses_cleaned_and_fuzzy_matching_at_90() -> None:
    official_other = release(id="a-other", title="Other Album", status="Official", country="XW", date="1990")
    target_deluxe = release(id="z-deluxe", title="Target Album (Deluxe Edition)", status="Official", country="US")
    # Query album cleaned -> "Target Album"; release title cleaned -> "Target Album": aligned.
    assert chosen_id([official_other, target_deluxe], preferred_album="Target Album") == "z-deluxe"
    # Fuzzy: "The Dark Side of the Moon" vs "Dark Side of the Moon" == 91.30 >= 90.
    other = release(id="a-other", title="Other Album", status="Official", country="XW", date="1990")
    dsotm = release(id="z-dsotm", title="Dark Side of the Moon", status="Official", country="US")
    assert chosen_id([other, dsotm], preferred_album="The Dark Side of the Moon") == "z-dsotm"


def test_album_alignment_threshold_is_inclusive_at_90() -> None:
    # "Song, Pt. 1" vs "Song, Part 1" == 90.0 -> aligned.
    aligned = release(id="a-aligned", title="Song, Part 1", status="Bootleg", country="XW", date="2020")
    other = release(id="z-other", title="Other Album", status="Official", country="XW", date="1990")
    assert chosen_id([other, aligned], preferred_album="Song, Pt. 1") == "a-aligned"
    # 89.66 ("Greatest Hits" vs "Greatest Hits II") is NOT aligned, so for two
    # otherwise-unofficial releases the ordinary keys (date/id) decide; an
    # official non-aligned release beats an unofficial non-aligned one.
    gh2 = release(id="a-gh2", title="Greatest Hits II", status="Bootleg", country="XW", date="2020")
    gh1_other = release(id="z-gh-other", title="Other Album", status="Official", country="XW", date="2020")
    assert chosen_id([gh2, gh1_other], preferred_album="Greatest Hits") == "z-gh-other"
    # Both non-aligned and otherwise equal: earliest date / id decide (album rank ties at 1).
    gh2_early = release(id="z-gh2-early", title="Greatest Hits II", status="Official", country="XW", date="1990")
    other_late = release(id="a-other-late", title="Other Album", status="Official", country="XW", date="2020")
    assert chosen_id([other_late, gh2_early], preferred_album="Greatest Hits") == "z-gh2-early"


def test_without_preferred_album_titles_do_not_affect_selection() -> None:
    zzz_official = release(id="z-zzz", title="Zzz Album", status="Official", country="US", date="2020")
    aaa_unofficial = release(id="a-aaa", title="Aaa Album", status="Bootleg", country="XW", date="1990")
    for album in (None, "", "   ", "(Deluxe Edition)"):
        assert chosen_id([aaa_unofficial, zzz_official], preferred_album=album) == "z-zzz"


def test_select_release_is_deterministic_across_all_input_permutations() -> None:
    releases = [
        release(id="rel-a", title="Album", status="Official", country="US", date="2010-01-01"),
        release(id="rel-b", title="Album", status="Official", country="XW", date="2015-01-01"),
        release(id="rel-c", title="Album", status="Bootleg", country="XW", date="2000-01-01"),
        release(id="rel-d", title="Other", status="Official", country="XW", date="2001-01-01"),
        release(id="rel-e", title="Album", status="Official", country="XW", date="2015-01-01"),
        release(
            id="rel-f",
            title="Album",
            status="Official",
            country=None,
            events=[{"area": {"iso-3166-1-code-list": ["XW"]}}],
            date="2015-01-01",
        ),
    ]
    assert len(releases) == 6
    for order in itertools.permutations(releases):
        candidates = list(order)
        # With the album: aligned + official + XW + date 2015 tie -> smallest id rel-b.
        assert chosen_id(candidates, preferred_album="Album") == "rel-b"
        # Without the album: rel-d (official, XW, earliest date 2001) wins.
        assert chosen_id(candidates) == "rel-d"
        assert chosen_id(candidates, preferred_album=None) == "rel-d"


# ---------------------------------------------------------------------------
# Genre extraction: selected recording only, deterministic, max 5
# ---------------------------------------------------------------------------


def test_extract_recording_genres_empty_inputs() -> None:
    assert extract_recording_genres({}) == ()
    assert extract_recording_genres({"tags": []}) == ()
    assert extract_recording_genres({"tag-list": [{"name": "   ", "count": 3}]}) == ()
    assert extract_recording_genres({"genre-list": [], "genres": [], "tag-list": [], "tags": []}) == ()


def test_extract_recording_genres_orders_by_count_then_name() -> None:
    rec = {
        "tag-list": [
            {"name": "rock", "count": 5},
            {"name": "pop", "count": 9},
            {"name": "indie", "count": 5},
            {"name": "dance", "count": 1},
        ]
    }
    assert extract_recording_genres(rec) == ("pop", "indie", "rock", "dance")


def test_extract_recording_genres_is_independent_of_api_order() -> None:
    tags = [
        {"name": "zeta", "count": 4},
        {"name": "alpha", "count": 4},
        {"name": "beta", "count": 7},
        {"name": "gamma", "count": 4},
    ]
    expected = ("beta", "alpha", "gamma", "zeta")
    for order in itertools.permutations(tags):
        assert extract_recording_genres({"tag-list": list(order)}) == expected


def test_extract_recording_genres_caps_at_five() -> None:
    tags = [{"name": f"genre-{i}", "count": i} for i in range(1, 9)]  # genre-8 highest
    result = extract_recording_genres({"tag-list": tags})
    assert result == ("genre-8", "genre-7", "genre-6", "genre-5", "genre-4")
    assert len(result) == GENRE_LIMIT == 5


def test_extract_recording_genres_precedence_genre_list_then_genres_then_tags() -> None:
    assert extract_recording_genres(
        {"genre-list": [{"name": "rock", "count": 1}], "tag-list": [{"name": "pop", "count": 99}]}
    ) == ("rock",)
    assert extract_recording_genres(
        {"genres": ["jazz"], "tag-list": [{"name": "rock", "count": 9}]}
    ) == ("jazz",)
    assert extract_recording_genres({"genres": [], "tag-list": [{"name": "rock", "count": 9}]}) == ("rock",)


def test_extract_recording_genres_accepts_plain_strings_nested_and_string_counts() -> None:
    assert extract_recording_genres({"genres": ["Rock", "pop", "rock", "POP"]}) == ("pop", "Rock")
    assert extract_recording_genres({"tags": ["zebra", "alpha"]}) == ("alpha", "zebra")
    assert extract_recording_genres(
        {"tag-list": [{"name": "a", "count": "2"}, {"name": "b", "count": "10"}]}
    ) == ("b", "a")
    assert extract_recording_genres({"genres": [{"genre": {"name": "soul"}, "count": 3}]}) == ("soul",)
    assert extract_recording_genres({"genres": "pop, rock, pop"}) == ("pop", "rock")


def test_match_recording_genres_come_from_the_selected_recording_only() -> None:
    query = MatchQuery("Song", ("Artist",))
    bad = recording(
        id="rec-bad", title="Song", artists=("Other Artist",), score=100, tags=[{"name": "wrong", "count": 99}]
    )
    good = recording(
        id="rec-good", title="Song", artists=("Artist",), score=100, tags=[{"name": "rock", "count": 2}]
    )
    for candidates in ([bad, good], [good, bad]):
        match = choose_match(candidates, query)
        assert match is not None
        assert match.recording is good
        assert match.recording_genres == ("rock",)


def test_match_recording_genres_do_not_leak_from_other_releases() -> None:
    rec = recording(
        title="Song",
        artists=("Artist",),
        score=100,
        tags=[{"name": "rock", "count": 1}],
        releases=[release(id="rel-1", title="Album")],
    )
    match = choose_match([rec], MatchQuery("Song", ("Artist",), "Album"))
    assert match is not None
    assert match.recording_genres == ("rock",)
