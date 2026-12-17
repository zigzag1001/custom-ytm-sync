"""Tests for ytm_sync.domain.metadata: extraction, enrichment gating and precedence."""

from __future__ import annotations

from dataclasses import fields

import pytest

from ytm_sync.domain.metadata import (
    CANONICAL_WATCH_URL,
    MatchQuery,
    MatchResult,
    build_match_query,
    build_source_metadata,
    enrichment_from_match,
    match_query_for_source,
    resolve_metadata,
)
from ytm_sync.domain.release_policy import GENRE_LIMIT, choose_match
from ytm_sync.models import (
    UNKNOWN_ARTIST,
    UNKNOWN_TITLE,
    MusicBrainzEnrichment,
    ResolvedMetadata,
    SourceMetadata,
)

FULL_INFO = {
    "id": "vid123",
    "title": "Rick Astley - Never Gonna Give You Up (Official Video)",
    "artists": ["Rick Astley"],
    "uploader": "Rick Astley - Topic",
    "album": "Whenever You Need Somebody (Deluxe Edition)",
    "release_date": "1987-11-12",
    "release_year": 1987,
    "track_number": 1,
    "disc_number": 1,
    "genres": ["Pop", "Dance-pop"],
    "description": "  Official description  ",
    "webpage_url": "https://www.youtube.com/watch?v=vid123",
    "channel_id": "UC123",
    "playlist_id": "PLorig",
    "view_count": 1000,
    "like_count": 50,
}


# ---------------------------------------------------------------------------
# build_source_metadata
# ---------------------------------------------------------------------------


def test_build_source_metadata_full_info() -> None:
    source = build_source_metadata(FULL_INFO)
    assert source == SourceMetadata(
        title="Never Gonna Give You Up",
        artists=("Rick Astley",),
        album="Whenever You Need Somebody",
        album_artist="Rick Astley",
        date="1987-11-12",
        track_number="1",
        disc_number="1",
        genres=("Pop", "Dance-pop"),
        description="Official description",
        source_url="https://www.youtube.com/watch?v=vid123",
        youtube_id="vid123",
        youtube_channel_id="UC123",
        youtube_playlist_id="PLorig",
        youtube_view_count="1000",
        youtube_like_count="50",
    )


ARTIST_CASES = [
    ({"artists": ["A", "B"]}, ("A", "B")),
    ({"artists": ["A", "A", "B"]}, ("A", "B")),
    ({"artists": ["", " A ", "B"]}, ("A", "B")),
    ({"artists": [], "artist": "A, B"}, ("A", "B")),
    ({"artists": ["A"], "artist": "B"}, ("A",)),  # info.artists wins over info.artist
    ({"artist": "A; B & C"}, ("A", "B", "C")),
    ({"artist": "Solo Artist"}, ("Solo Artist",)),
    ({"artist": "  A ,  B  "}, ("A", "B")),
    ({"artists": "A, B"}, ("A", "B")),  # a string in info.artists is tolerated
    ({"uploader": "Some Channel - Topic"}, ("Some Channel",)),
    ({"uploader": "Plain Uploader"}, ("Plain Uploader",)),
    ({"uploader": "Artist - topic"}, ("Artist",)),  # Topic suffix is case-insensitive
    ({"artist": "", "uploader": "Fallback Channel - Topic"}, ("Fallback Channel",)),
    ({"artist": "   ", "uploader": "Fallback Channel"}, ("Fallback Channel",)),
    ({"artists": [], "artist": "", "uploader": ""}, ("Unknown Artist",)),
    ({"uploader": "- Topic"}, ("Unknown Artist",)),
    ({"uploader": "   "}, ("Unknown Artist",)),
    ({}, ("Unknown Artist",)),
]


@pytest.mark.parametrize("info, expected", ARTIST_CASES)
def test_artist_extraction_precedence(info: dict, expected: tuple[str, ...]) -> None:
    source = build_source_metadata(info)
    assert source.artists == expected
    assert source.album_artist == expected[0]


TITLE_CASES = [
    ({"title": "Rick Astley - Never Gonna Give You Up (Official Video)", "artists": ["Rick Astley"]}, "Never Gonna Give You Up"),
    ({"title": "Artist \u2013 Song Name [HD]", "artists": ["Artist"]}, "Song Name"),
    ({"title": "Artist \u2014 Song", "artist": "Artist"}, "Song"),
    ({"title": "Other - Song", "artists": ["Artist"]}, "Other - Song"),
    ({"title": "(Official Video) Artist - Song", "artists": ["Artist"]}, "Song"),
    ({"title": "Artist - Song (feat. Guest)", "artists": ["Artist", "Guest"]}, "Song"),
    ({"title": "Song (Live at Wembley) [Official Video]"}, "Song (Live at Wembley)"),
    ({"title": "Song (I Can't Get No) Satisfaction [Official Audio]"}, "Song (I Can't Get No) Satisfaction"),
    ({"title": "Song Title"}, "Song Title"),
    ({"title": "Song Title (Official Video)"}, "Song Title"),
    ({"title": "Song Title - Remastered 2011"}, "Song Title"),
    ({"title": "(Official Video)"}, "Unknown Title"),
    ({"title": "(feat. Guest)"}, "Unknown Title"),
    ({"title": ""}, "Unknown Title"),
    ({"title": "   "}, "Unknown Title"),
    ({"title": None}, "Unknown Title"),
    ({}, "Unknown Title"),
    ({"title": "Artist - Song", "artists": ["Artist"], "uploader": "Artist - Topic"}, "Song"),
    ({"title": "Song", "uploader": "Some Uploader - Topic"}, "Song"),
]


@pytest.mark.parametrize("info, expected", TITLE_CASES)
def test_title_cleaning_and_artist_prefix_stripping(info: dict, expected: str) -> None:
    assert build_source_metadata(info).title == expected


ALBUM_CASES = [
    # album wins, cleaned
    ({"album": "Whenever You Need Somebody (Deluxe Edition)"}, "Whenever You Need Somebody"),
    ({"album": "Album [Official Audio]"}, "Album"),
    ({"album": "Album - Remastered 2011"}, "Album"),
    ({"album": "Album", "playlist_title": "Playlist Name"}, "Album"),
    # no usable album: cleaned playlist_title is the legacy-compatible fallback
    ({"playlist_title": "Playlist Name (Official Video)"}, "Playlist Name"),
    ({"playlist_title": "Playlist Name"}, "Playlist Name"),
    ({"album": "", "playlist_title": "Playlist Name"}, "Playlist Name"),
    ({"album": "   ", "playlist_title": "Playlist Name"}, "Playlist Name"),
    ({"album": "(Official Video)", "playlist_title": "Playlist Name"}, "Playlist Name"),
    ({"album": None, "playlist_title": "Playlist Name"}, "Playlist Name"),
    # neither present (or noise-only): stays empty so MusicBrainz can fill it
    ({"album": ""}, ""),
    ({"album": None, "playlist_title": None}, ""),
    ({"playlist_title": "(Official Video)"}, ""),
    ({}, ""),
    # album present beats playlist_title regardless of playlist noise
    ({"album": "Studio Album", "playlist_title": "Other (Deluxe Edition)"}, "Studio Album"),
]


@pytest.mark.parametrize("info, expected", ALBUM_CASES)
def test_album_extraction_precedence(info: dict, expected: str) -> None:
    assert build_source_metadata(info).album == expected


DATE_CASES = [
    ({"release_date": "2020-03-01"}, "2020-03-01"),
    ({"release_date": "20200301"}, "2020-03-01"),
    ({"release_date": "2020-03"}, "2020-03"),
    ({"release_date": "2020"}, "2020"),
    ({"release_date": "2020-03-01", "release_year": 1999, "upload_date": "20191231"}, "2020-03-01"),
    ({"release_year": 2020}, "2020"),
    ({"release_year": "2021"}, "2021"),
    ({"release_year": 2020, "upload_date": "20191231"}, "2020"),  # release year beats upload date
    ({"upload_date": "20191231"}, "2019-12-31"),
    ({"upload_date": "2019"}, "2019"),
    ({"release_date": "", "release_year": None, "upload_date": ""}, ""),
    ({}, ""),
]


@pytest.mark.parametrize("info, expected", DATE_CASES)
def test_date_extraction_precedence(info: dict, expected: str) -> None:
    source = build_source_metadata({"title": "Song", **info})
    assert source.date == expected


@pytest.mark.parametrize(
    "value, expected",
    [(3, "3"), ("03", "03"), (" 7 ", "7"), (0, ""), ("0", ""), (None, ""), ("", ""), ("   ", "")],
)
def test_track_and_disc_numbers(value: object, expected: str) -> None:
    source = build_source_metadata({"title": "Song", "track_number": value, "disc_number": value})
    assert source.track_number == expected
    assert source.disc_number == expected


def test_missing_track_and_disc_numbers_are_empty() -> None:
    source = build_source_metadata({"title": "Song"})
    assert source.track_number == ""
    assert source.disc_number == ""


GENRE_CASES = [
    ({"genres": ["Pop", "Rock", "pop"]}, ("Pop", "Rock")),
    ({"genres": ["Pop"], "genre": "Rock"}, ("Pop",)),  # genres wins over genre
    ({"genre": "Pop"}, ("Pop",)),
    ({"genre": "Pop, Rock"}, ("Pop", "Rock")),
    ({"genre": "Pop;Rock"}, ("Pop", "Rock")),
    ({"genres": [], "genre": "Jazz"}, ("Jazz",)),
    ({"genres": ["", "  "], "genre": "Jazz"}, ("Jazz",)),
    ({"genre": ["Pop", "Rock"]}, ("Pop", "Rock")),
    ({"genre": "Rock & Roll"}, ("Rock & Roll",)),  # & is not a genre separator
    ({"genres": None, "genre": None}, ()),
    ({}, ()),
]


@pytest.mark.parametrize("info, expected", GENRE_CASES)
def test_genre_extraction(info: dict, expected: tuple[str, ...]) -> None:
    assert build_source_metadata({"title": "Song", **info}).genres == expected


def test_source_url_argument_then_webpage_url_then_canonical() -> None:
    info = {"id": "abc", "webpage_url": "https://www.youtube.com/watch?v=abc&list=X"}
    assert build_source_metadata(info).source_url == "https://www.youtube.com/watch?v=abc&list=X"
    assert (
        build_source_metadata(info, source_url="https://example.test/track/1").source_url
        == "https://example.test/track/1"
    )
    # A blank argument does not override the info context.
    assert build_source_metadata(info, source_url="   ").source_url == "https://www.youtube.com/watch?v=abc&list=X"
    assert build_source_metadata({"id": "abc"}).source_url == "https://www.youtube.com/watch?v=abc"
    assert build_source_metadata({"id": "abc"}).source_url == CANONICAL_WATCH_URL.format(video_id="abc")
    assert build_source_metadata({"webpage_url": "https://youtu.be/xyz"}).source_url == "https://youtu.be/xyz"
    assert build_source_metadata({}).source_url == ""


def test_playlist_id_argument_overrides_info_when_provided() -> None:
    info = {"id": "vid", "playlist_id": "PLorig"}
    assert build_source_metadata(info).youtube_playlist_id == "PLorig"
    assert build_source_metadata(info, playlist_id="PLoverride").youtube_playlist_id == "PLoverride"
    assert build_source_metadata(info, playlist_id="").youtube_playlist_id == "PLorig"
    assert build_source_metadata(info, playlist_id="   ").youtube_playlist_id == "PLorig"
    assert build_source_metadata({}, playlist_id="PLonly").youtube_playlist_id == "PLonly"
    assert build_source_metadata({}).youtube_playlist_id == ""


def test_youtube_fields_extraction() -> None:
    source = build_source_metadata(
        {"id": "vid", "channel_id": "UC9", "view_count": 0, "like_count": None, "title": "Song"}
    )
    assert source.youtube_id == "vid"
    assert source.youtube_channel_id == "UC9"
    assert source.youtube_view_count == "0"
    assert source.youtube_like_count == ""

    source2 = build_source_metadata({"id": "vid2", "view_count": 1234567, "like_count": 42})
    assert source2.youtube_id == "vid2"
    assert source2.youtube_view_count == "1234567"
    assert source2.youtube_like_count == "42"
    assert source2.youtube_channel_id == ""

    assert build_source_metadata({}).youtube_id == ""
    assert build_source_metadata({"view_count": 12}) == build_source_metadata({"view_count": 12})


def test_description_is_trimmed_and_kept_verbatim_inside() -> None:
    assert build_source_metadata({"description": "  Hello\nWorld  "}).description == "Hello\nWorld"
    assert build_source_metadata({"description": None}).description == ""
    assert build_source_metadata({}).description == ""


# ---------------------------------------------------------------------------
# build_match_query (MatchQuery for the adapter)
# ---------------------------------------------------------------------------


def test_build_match_query_uses_source_fields_and_album_only_when_nonempty() -> None:
    source = build_source_metadata(FULL_INFO)
    query = build_match_query(source)
    assert isinstance(query, MatchQuery)
    assert query == MatchQuery(title="Never Gonna Give You Up", artists=("Rick Astley",), album="Whenever You Need Somebody")
    assert match_query_for_source(source) == query

    no_album = build_source_metadata({"title": "Song", "artists": ["Artist"]})
    assert no_album.album == ""
    assert build_match_query(no_album) == MatchQuery(title="Song", artists=("Artist",), album="")

    manual = SourceMetadata(title="Song", artists=(), album="  X  ")
    assert build_match_query(manual) == MatchQuery(title="Song", artists=(), album="X")


def test_build_match_query_feeds_choose_match() -> None:
    source = build_source_metadata(
        {"id": "vid", "title": "Artist - Song (Official Video)", "artists": ["Artist"], "album": "Album (Deluxe Edition)"}
    )
    rec = {
        "id": "rec-1",
        "score": 100,
        "title": "Song",
        "artist-credit": [{"name": "Artist", "artist": {"id": "aid-1", "name": "Artist"}}],
        "releases": [{"id": "rel-1", "title": "Album", "status": "Official", "release-group": {"id": "rg-1"}}],
    }
    match = choose_match([rec], build_match_query(source))
    assert match is not None
    assert match.release is not None and match.release["id"] == "rel-1"
    assert match.release_aligned is True


# ---------------------------------------------------------------------------
# enrichment_from_match
# ---------------------------------------------------------------------------


def _match(
    recording: dict,
    *,
    release: dict | None = None,
    release_aligned: bool = True,
    confidence: float = 95.5,
    recording_genres: tuple[str, ...] = (),
) -> MatchResult:
    return MatchResult(
        recording=recording,
        release=release,
        release_aligned=release_aligned,
        confidence=confidence,
        title_similarity=100.0,
        artist_similarity=100.0,
        album_similarity=100.0,
        recording_genres=recording_genres,
        release_group_id=None,
    )


RECORDING = {
    "id": "rec-1",
    "title": "Song",
    "artist-credit": [
        {"name": "Artist", "artist": {"id": "aid-1", "name": "Artist"}},
        " feat. ",
        {"name": "Guest", "artist": {"id": "aid-2", "name": "Guest"}},
    ],
    "isrc-list": ["USRC17607839", "USRC17607840"],
    "tag-list": [{"name": "rock", "count": 5}, {"name": "pop", "count": 9}, {"name": "indie", "count": 5}],
}

RELEASE = {
    "id": "rel-1",
    "title": "Album Title",
    "date": "2011-05-23",
    "release-group": {"id": "rg-1"},
    "label-info-list": [
        {"catalog-number": "CAT-1", "label": {"name": "Label One"}},
        {"catalog-number": "CAT-2", "label": {"name": "Label Two"}},
    ],
    "artist-credit": [{"name": "Release Artist", "artist": {"id": "release-artist-id", "name": "Release Artist"}}],
}


def test_aligned_match_emits_recording_and_release_fields() -> None:
    match = _match(RECORDING, release=RELEASE, release_aligned=True, confidence=95.5, recording_genres=("pop", "indie", "rock"))
    enrichment = enrichment_from_match(match, release_group_tags=("should", "be", "ignored"))
    assert enrichment == MusicBrainzEnrichment(
        recording_id="rec-1",
        release_id="rel-1",
        artist_ids=("aid-1", "aid-2"),  # recording artist credit only, not the release's
        isrc="USRC17607839",
        label="Label One",
        catalog_number="CAT-1",
        album="Album Title",
        date="2011-05-23",
        genres=("pop", "indie", "rock"),  # recording genres win over RG tags
        confidence=95.5,
        release_aligned=True,
    )


def test_unaligned_match_keeps_recording_fields_and_omits_all_release_fields() -> None:
    match = _match(RECORDING, release=RELEASE, release_aligned=False, recording_genres=("rock",))
    enrichment = enrichment_from_match(match, release_group_tags=("fallback",))
    assert enrichment.recording_id == "rec-1"
    assert enrichment.isrc == "USRC17607839"
    assert enrichment.artist_ids == ("aid-1", "aid-2")
    assert enrichment.genres == ("rock",)
    assert enrichment.confidence == 95.5
    assert enrichment.release_aligned is False
    assert enrichment.release_id == ""
    assert enrichment.label == ""
    assert enrichment.catalog_number == ""
    assert enrichment.album == ""
    assert enrichment.date == ""


def test_no_release_means_no_release_fields_even_if_aligned_flag_is_true() -> None:
    match = _match(RECORDING, release=None, release_aligned=True, recording_genres=("rock",))
    enrichment = enrichment_from_match(match, release_group_tags=("fallback",))
    assert enrichment.recording_id == "rec-1"
    assert enrichment.release_id == ""
    assert enrichment.label == ""
    assert enrichment.catalog_number == ""
    assert enrichment.album == ""
    assert enrichment.date == ""
    assert enrichment.release_aligned is False


def test_genre_fallback_comes_from_release_group_tags_only_when_recording_has_no_genres() -> None:
    # recording_genres empty and the recording carries no tags -> RG tags.
    enrichment = enrichment_from_match(_match({"id": "r"}), release_group_tags=("pop", "rock"))
    assert enrichment.genres == ("pop", "rock")

    # Recording tags are extracted from the selected recording when MatchResult.recording_genres is empty.
    with_tags = {"id": "r", "tag-list": [{"name": "jazz", "count": 3}]}
    enrichment = enrichment_from_match(_match(with_tags), release_group_tags=("pop", "rock"))
    assert enrichment.genres == ("jazz",)

    # Non-empty recording genres win entirely over RG tags.
    enrichment = enrichment_from_match(_match({"id": "r"}, recording_genres=("rock",)), release_group_tags=("pop",))
    assert enrichment.genres == ("rock",)

    # Neither source -> empty.
    assert enrichment_from_match(_match({"id": "r"})).genres == ()


def test_release_group_genres_are_deduplicated_stripped_and_capped_at_five() -> None:
    enrichment = enrichment_from_match(
        _match({"id": "r"}),
        release_group_tags=("pop", "rock", "Pop", "indie", "dance", "electronic", "extra", "  ", ""),
    )
    assert enrichment.genres == ("pop", "rock", "indie", "dance", "electronic")
    assert len(enrichment.genres) == GENRE_LIMIT == 5

    stripped = enrichment_from_match(_match({"id": "r"}), release_group_tags=("  pop ", "rock", "rock", "POP", ""))
    assert stripped.genres == ("pop", "rock")

    # Recording genres are also capped at five, in their deterministic order.
    many = _match({"id": "r"}, recording_genres=("g1", "g2", "g3", "g4", "g5", "g6", "g7"))
    assert enrichment_from_match(many, release_group_tags=("fallback",)).genres == ("g1", "g2", "g3", "g4", "g5")


@pytest.mark.parametrize(
    "recording, expected",
    [
        ({"id": "r", "isrc-list": ["US1", "US2"]}, "US1"),
        ({"id": "r", "isrc-list": ["", "US2"]}, "US2"),
        ({"id": "r", "isrc-list": [{"isrc": "US3"}]}, "US3"),
        ({"id": "r", "isrcs": ["US4"]}, "US4"),
        ({"id": "r", "isrc": "US5"}, "US5"),
        ({"id": "r", "isrc-list": []}, ""),
        ({"id": "r"}, ""),
    ],
)
def test_isrc_extraction(recording: dict, expected: str) -> None:
    assert enrichment_from_match(_match(recording)).isrc == expected


@pytest.mark.parametrize(
    "recording, expected",
    [
        (
            {
                "id": "r",
                "artist-credit": [
                    {"artist": {"id": "a1"}},
                    {"artist": {"id": "a2"}},
                    {"artist": {"id": "a1"}},
                ],
            },
            ("a1", "a2"),
        ),
        (
            {"id": "r", "artist-credit": [{"name": "No ID"}, {"artist": {"id": " a3 "}}, " join ", {"artist": {"id": "a4"}}]},
            ("a3", "a4"),
        ),
        ({"id": "r", "artist-credit": []}, ()),
        ({"id": "r"}, ()),
    ],
)
def test_recording_artist_ids_extraction(recording: dict, expected: tuple[str, ...]) -> None:
    assert enrichment_from_match(_match(recording)).artist_ids == expected


LABEL_CASES = [
    ([], "", ""),
    ([{"label": {"name": "L1"}, "catalog-number": "C1"}, {"label": {"name": "L2"}, "catalog-number": "C2"}], "L1", "C1"),
    ([{"catalog-number": "C0"}, {"label": {"name": "L2"}, "catalog-number": "C2"}], "L2", "C0"),
    ([{"label": {"name": "L1"}}, {"label": {"name": "L2"}, "catalog-number": "C9"}], "L1", "C9"),
    ([{"label": "Plain Label", "catalog-number": "C3"}], "Plain Label", "C3"),
    ([{"label": {"name": "  "}, "catalog-number": "C4"}, {"label": {"name": "L4"}}], "L4", "C4"),
]


@pytest.mark.parametrize("labels, expected_label, expected_catalog", LABEL_CASES)
def test_release_label_and_catalog_extraction(labels: list, expected_label: str, expected_catalog: str) -> None:
    release = {"id": "rel", "title": "Album", "label-info-list": labels}
    enrichment = enrichment_from_match(_match({"id": "r"}, release=release, release_aligned=True))
    assert enrichment.label == expected_label
    assert enrichment.catalog_number == expected_catalog
    assert enrichment.release_id == "rel"
    assert enrichment.album == "Album"


def test_release_without_label_info_yields_empty_label_and_catalog() -> None:
    enrichment = enrichment_from_match(_match({"id": "r"}, release={"id": "rel", "title": "Album"}))
    assert enrichment.label == ""
    assert enrichment.catalog_number == ""


@pytest.mark.parametrize(
    "raw_date, expected",
    [
        ("2011-05-23", "2011-05-23"),
        ("2011", "2011"),
        ("20110523", "2011-05-23"),
        ("", ""),
        (None, ""),
    ],
)
def test_release_date_normalisation(raw_date: object, expected: str) -> None:
    release = {"id": "rel", "title": "Album", "date": raw_date}
    enrichment = enrichment_from_match(_match({"id": "r"}, release=release, release_aligned=True))
    assert enrichment.date == expected


def test_end_to_end_choose_match_then_enrichment_real_search_shape() -> None:
    rel_xw = {
        "id": "rel-xw",
        "title": "Target Album",
        "status": "Official",
        "country": "XW",
        "date": "2011-05-23",
        "release-group": {"id": "rg-xw"},
        "label-info-list": [{"catalog-number": "CAT-XW", "label": {"name": "Label XW"}}],
    }
    rel_us = {
        "id": "rel-us",
        "title": "Target Album",
        "status": "Official",
        "country": "US",
        "date": "2011-06-01",
        "release-group": {"id": "rg-us"},
        "label-info-list": [{"catalog-number": "CAT-US", "label": {"name": "Label US"}}],
    }
    rec = {
        "id": "rec-e2e",
        "score": 100,
        "title": "Song",
        "artist-credit": [{"name": "Artist", "artist": {"id": "aid-1", "name": "Artist"}}],
        "isrc-list": ["US123"],
        "releases": [rel_us, rel_xw],
    }
    match = choose_match([rec], MatchQuery("Song", ("Artist",), "Target Album"))
    assert match is not None
    assert match.release is not None and match.release["id"] == "rel-xw"
    assert match.release_aligned is True
    assert match.release_group_id == "rg-xw"

    enrichment = enrichment_from_match(match, release_group_tags=("pop", "dance pop"))
    assert enrichment.recording_id == "rec-e2e"
    assert enrichment.release_id == "rel-xw"
    assert enrichment.album == "Target Album"
    assert enrichment.date == "2011-05-23"
    assert enrichment.label == "Label XW"
    assert enrichment.catalog_number == "CAT-XW"
    assert enrichment.isrc == "US123"
    assert enrichment.artist_ids == ("aid-1",)
    assert enrichment.genres == ("pop", "dance pop")  # recording had no genres -> RG fallback
    assert enrichment.release_aligned is True
    assert enrichment.confidence == 100.0


def test_end_to_end_unaligned_match_omits_release_fields_but_keeps_genre_fallback() -> None:
    # Album similarity 89.66: passes the album gate but is below the 90.0 alignment threshold.
    rel = {
        "id": "rel-gh2",
        "title": "Greatest Hits II",
        "status": "Official",
        "date": "2011-05-23",
        "release-group": {"id": "rg-gh2"},
        "label-info-list": [{"catalog-number": "CAT", "label": {"name": "Label"}}],
    }
    rec = {
        "id": "rec-unaligned",
        "score": 100,
        "title": "Song",
        "artist-credit": [{"name": "Artist", "artist": {"id": "aid-1", "name": "Artist"}}],
        "isrc-list": ["US999"],
        "releases": [rel],
    }
    match = choose_match([rec], MatchQuery("Song", ("Artist",), "Greatest Hits"))
    assert match is not None
    assert match.release_aligned is False
    assert match.release_group_id == "rg-gh2"

    enrichment = enrichment_from_match(match, release_group_tags=("pop",))
    assert enrichment.recording_id == "rec-unaligned"
    assert enrichment.isrc == "US999"
    assert enrichment.artist_ids == ("aid-1",)
    assert enrichment.genres == ("pop",)  # chosen release group's tags
    assert enrichment.release_aligned is False
    assert enrichment.release_id == ""
    assert enrichment.label == ""
    assert enrichment.catalog_number == ""
    assert enrichment.album == ""
    assert enrichment.date == ""


# ---------------------------------------------------------------------------
# resolve_metadata: precedence, provenance, never overwrite valid source
# ---------------------------------------------------------------------------

RESOLVED_FIELDS = {field.name for field in fields(ResolvedMetadata)} - {"provenance"}
PROVENANCE_VALUES = {"youtube", "musicbrainz", "fallback", "missing"}


def _assert_provenance_invariants(resolved: ResolvedMetadata) -> None:
    assert set(resolved.provenance) == RESOLVED_FIELDS
    assert set(resolved.provenance.values()) <= PROVENANCE_VALUES
    for name in RESOLVED_FIELDS:
        value = getattr(resolved, name)
        source = resolved.provenance[name]
        if source in {"youtube", "musicbrainz"}:
            assert value not in ("", (), None), (name, source, value)
        elif source == "fallback":
            assert value in (UNKNOWN_TITLE, UNKNOWN_ARTIST, (UNKNOWN_ARTIST,)), (name, value)
        else:  # missing
            assert value in ("", (), None), (name, value)


def test_resolve_full_source_without_enrichment_records_youtube_provenance() -> None:
    source = build_source_metadata(FULL_INFO)
    resolved = resolve_metadata(source)
    assert resolved.title == "Never Gonna Give You Up"
    assert resolved.artists == ("Rick Astley",)
    assert resolved.album == "Whenever You Need Somebody"
    assert resolved.album_artist == "Rick Astley"
    assert resolved.date == "1987-11-12"
    assert resolved.track_number == "1"
    assert resolved.disc_number == "1"
    assert resolved.genres == ("Pop", "Dance-pop")
    assert resolved.description == "Official description"
    assert resolved.comment == "https://www.youtube.com/watch?v=vid123"
    assert resolved.youtube_id == "vid123"
    assert resolved.youtube_channel_id == "UC123"
    assert resolved.youtube_playlist_id == "PLorig"
    assert resolved.youtube_view_count == "1000"
    assert resolved.youtube_like_count == "50"
    assert resolved.mb_recording_id == ""
    assert resolved.mb_release_id == ""
    assert resolved.mb_artist_ids == ()
    assert resolved.isrc == ""
    assert resolved.label == ""
    assert resolved.catalog_number == ""
    assert resolved.primary_artist == "Rick Astley"
    assert resolved.artists_display == "Rick Astley"

    expected = {
        "title": "youtube",
        "artists": "youtube",
        "album": "youtube",
        "album_artist": "youtube",
        "date": "youtube",
        "track_number": "youtube",
        "disc_number": "youtube",
        "genres": "youtube",
        "description": "youtube",
        "comment": "youtube",
        "youtube_id": "youtube",
        "youtube_channel_id": "youtube",
        "youtube_playlist_id": "youtube",
        "youtube_view_count": "youtube",
        "youtube_like_count": "youtube",
        "mb_recording_id": "missing",
        "mb_release_id": "missing",
        "mb_artist_ids": "missing",
        "isrc": "missing",
        "label": "missing",
        "catalog_number": "missing",
    }
    assert dict(resolved.provenance) == expected
    _assert_provenance_invariants(resolved)


def test_resolve_minimal_source_uses_fallbacks_and_missing_provenance() -> None:
    source = build_source_metadata({})
    resolved = resolve_metadata(source)
    assert resolved.title == UNKNOWN_TITLE
    assert resolved.artists == (UNKNOWN_ARTIST,)
    assert resolved.album == ""
    assert resolved.album_artist == UNKNOWN_ARTIST
    assert resolved.date == ""
    assert resolved.track_number == ""
    assert resolved.disc_number == ""
    assert resolved.genres == ()
    assert resolved.description == ""
    assert resolved.comment == ""
    assert resolved.youtube_id == ""
    assert resolved.youtube_channel_id == ""
    assert resolved.youtube_playlist_id == ""
    assert resolved.youtube_view_count == ""
    assert resolved.youtube_like_count == ""
    assert resolved.mb_recording_id == ""
    assert resolved.mb_release_id == ""
    assert resolved.mb_artist_ids == ()
    assert resolved.isrc == ""
    assert resolved.label == ""
    assert resolved.catalog_number == ""
    assert resolved.primary_artist == UNKNOWN_ARTIST
    assert resolved.artists_display == UNKNOWN_ARTIST

    expected = {
        "title": "fallback",
        "artists": "fallback",
        "album": "missing",
        "album_artist": "fallback",
        "date": "missing",
        "track_number": "missing",
        "disc_number": "missing",
        "genres": "missing",
        "description": "missing",
        "comment": "missing",
        "youtube_id": "missing",
        "youtube_channel_id": "missing",
        "youtube_playlist_id": "missing",
        "youtube_view_count": "missing",
        "youtube_like_count": "missing",
        "mb_recording_id": "missing",
        "mb_release_id": "missing",
        "mb_artist_ids": "missing",
        "isrc": "missing",
        "label": "missing",
        "catalog_number": "missing",
    }
    assert dict(resolved.provenance) == expected
    _assert_provenance_invariants(resolved)


def test_musicbrainz_fills_only_missing_fields_and_all_mb_ids() -> None:
    source = SourceMetadata(
        title="Source Song",
        artists=("Source Artist",),
        album="",
        album_artist="",
        date="",
        genres=(),
        description="desc",
        source_url="https://youtu.be/x",
        youtube_id="x",
    )
    enrichment = MusicBrainzEnrichment(
        recording_id="rec-1",
        release_id="rel-1",
        artist_ids=("aid-1", "aid-2"),
        isrc="US123",
        label="Label",
        catalog_number="CAT",
        album="MB Album",
        date="2011-05-23",
        genres=("rock", "pop"),
        confidence=95.0,
        release_aligned=True,
    )
    resolved = resolve_metadata(source, enrichment)
    assert resolved.title == "Source Song"
    assert resolved.artists == ("Source Artist",)
    assert resolved.album == "MB Album"
    assert resolved.album_artist == "Source Artist"  # primary artist fallback
    assert resolved.date == "2011-05-23"
    assert resolved.genres == ("rock", "pop")
    assert resolved.description == "desc"
    assert resolved.comment == "https://youtu.be/x"
    assert resolved.youtube_id == "x"
    assert resolved.mb_recording_id == "rec-1"
    assert resolved.mb_release_id == "rel-1"
    assert resolved.mb_artist_ids == ("aid-1", "aid-2")
    assert resolved.isrc == "US123"
    assert resolved.label == "Label"
    assert resolved.catalog_number == "CAT"

    assert resolved.provenance["title"] == "youtube"
    assert resolved.provenance["artists"] == "youtube"
    assert resolved.provenance["album"] == "musicbrainz"
    assert resolved.provenance["album_artist"] == "youtube"
    assert resolved.provenance["date"] == "musicbrainz"
    assert resolved.provenance["genres"] == "musicbrainz"
    assert resolved.provenance["description"] == "youtube"
    assert resolved.provenance["comment"] == "youtube"
    assert resolved.provenance["track_number"] == "missing"
    assert resolved.provenance["disc_number"] == "missing"
    assert resolved.provenance["youtube_id"] == "youtube"
    assert resolved.provenance["youtube_channel_id"] == "missing"
    assert resolved.provenance["mb_recording_id"] == "musicbrainz"
    assert resolved.provenance["mb_release_id"] == "musicbrainz"
    assert resolved.provenance["mb_artist_ids"] == "musicbrainz"
    assert resolved.provenance["isrc"] == "musicbrainz"
    assert resolved.provenance["label"] == "musicbrainz"
    assert resolved.provenance["catalog_number"] == "musicbrainz"
    _assert_provenance_invariants(resolved)


def test_valid_source_fields_are_never_overwritten_by_musicbrainz() -> None:
    source = build_source_metadata(
        {
            "id": "vid",
            "title": "Source Title",
            "artists": ["Source Artist"],
            "album": "Source Album",
            "album_artist": "Source Album Artist",
            "release_year": 2020,
            "genres": ["Pop"],
            "description": "Source description",
            "webpage_url": "https://www.youtube.com/watch?v=vid",
            "track_number": 4,
            "disc_number": 2,
            "channel_id": "UC",
            "view_count": 5,
            "like_count": 1,
        }
    )
    enrichment = MusicBrainzEnrichment(
        recording_id="rec",
        release_id="rel",
        artist_ids=("aid",),
        isrc="ISRC",
        label="MB Label",
        catalog_number="MB CAT",
        album="MB Album",
        date="1999-01-01",
        genres=("rock", "jazz"),
        confidence=100.0,
        release_aligned=True,
    )
    resolved = resolve_metadata(source, enrichment)
    # Source fields win.
    assert resolved.title == "Source Title"
    assert resolved.artists == ("Source Artist",)
    assert resolved.album == "Source Album"
    assert resolved.album_artist == "Source Album Artist"
    assert resolved.date == "2020"
    assert resolved.genres == ("Pop",)
    assert resolved.description == "Source description"
    assert resolved.comment == "https://www.youtube.com/watch?v=vid"
    assert resolved.track_number == "4"
    assert resolved.disc_number == "2"
    assert resolved.youtube_id == "vid"
    assert resolved.youtube_channel_id == "UC"
    assert resolved.youtube_view_count == "5"
    assert resolved.youtube_like_count == "1"
    # MusicBrainz-only fields (no source counterpart) are supplied by enrichment.
    assert resolved.mb_recording_id == "rec"
    assert resolved.mb_release_id == "rel"
    assert resolved.mb_artist_ids == ("aid",)
    assert resolved.isrc == "ISRC"
    assert resolved.label == "MB Label"
    assert resolved.catalog_number == "MB CAT"

    for name in ("title", "artists", "album", "album_artist", "date", "genres", "description", "comment",
                 "track_number", "disc_number", "youtube_id", "youtube_channel_id", "youtube_view_count", "youtube_like_count"):
        assert resolved.provenance[name] == "youtube", name
    for name in ("mb_recording_id", "mb_release_id", "mb_artist_ids", "isrc", "label", "catalog_number"):
        assert resolved.provenance[name] == "musicbrainz", name
    _assert_provenance_invariants(resolved)


ALBUM_ARTIST_CASES = [
    # (source.album_artist, source.artists, expected album_artist, expected provenance)
    ("", ("A", "B"), "A", "youtube"),
    ("   ", ("A", "B"), "A", "youtube"),
    ("Various Artists", ("A",), "Various Artists", "youtube"),
    ("", (), UNKNOWN_ARTIST, "fallback"),
    ("", ("Unknown Artist",), UNKNOWN_ARTIST, "fallback"),
    ("", ("", "  "), UNKNOWN_ARTIST, "fallback"),
    ("Unknown Artist", ("A",), UNKNOWN_ARTIST, "youtube"),  # explicit source value preserved
]


@pytest.mark.parametrize("album_artist, artists, expected, expected_prov", ALBUM_ARTIST_CASES)
def test_album_artist_is_source_value_or_primary_artist(
    album_artist: str, artists: tuple[str, ...], expected: str, expected_prov: str
) -> None:
    source = SourceMetadata(title="Song", artists=artists, album_artist=album_artist)
    resolved = resolve_metadata(source)
    assert resolved.album_artist == expected
    assert resolved.provenance["album_artist"] == expected_prov
    _assert_provenance_invariants(resolved)


def test_whitespace_only_source_album_date_genres_are_missing_and_filled_by_mb() -> None:
    source = SourceMetadata(
        title="Song",
        artists=("A",),
        album="  ",
        album_artist="   ",
        date="  ",
        genres=(" ", ""),
        track_number="  ",
        disc_number="  ",
    )
    enrichment = MusicBrainzEnrichment(album="MB Album", date="2011", genres=("rock",), release_aligned=True)
    resolved = resolve_metadata(source, enrichment)
    assert resolved.album == "MB Album"
    assert resolved.album_artist == "A"
    assert resolved.date == "2011"
    assert resolved.genres == ("rock",)
    assert resolved.track_number == ""
    assert resolved.disc_number == ""
    assert resolved.provenance["album"] == "musicbrainz"
    assert resolved.provenance["date"] == "musicbrainz"
    assert resolved.provenance["genres"] == "musicbrainz"
    assert resolved.provenance["album_artist"] == "youtube"
    assert resolved.provenance["track_number"] == "missing"
    _assert_provenance_invariants(resolved)


def test_genres_from_enrichment_are_capped_at_five_and_source_genres_are_kept() -> None:
    seven = ("g1", "g2", "g3", "g4", "g5", "g6", "g7")
    source = SourceMetadata(title="Song", artists=("A",))
    resolved = resolve_metadata(source, MusicBrainzEnrichment(genres=seven, release_aligned=True))
    assert resolved.genres == ("g1", "g2", "g3", "g4", "g5")
    assert resolved.provenance["genres"] == "musicbrainz"

    # Source genres are authoritative and are not truncated/replaced by MB.
    source_with_genres = SourceMetadata(title="Song", artists=("A",), genres=seven)
    resolved = resolve_metadata(source_with_genres, MusicBrainzEnrichment(genres=("rock",), release_aligned=True))
    assert resolved.genres == seven
    assert resolved.provenance["genres"] == "youtube"
    _assert_provenance_invariants(resolved)


def test_enrichment_values_are_normalised_and_deduplicated() -> None:
    source = SourceMetadata(title="Song", artists=("A",), album="", date="", genres=())
    enrichment = MusicBrainzEnrichment(
        recording_id=" rec-1 ",
        release_id=" rel-1 ",
        artist_ids=("a", "a", " b ", "", "  "),
        isrc=" US123 ",
        label=" Label ",
        catalog_number=" CAT ",
        album="  MB Album  ",
        date="  2011-05-23  ",
        genres=(" rock ", "rock", "ROCK", "pop", "  "),
        release_aligned=True,
    )
    resolved = resolve_metadata(source, enrichment)
    assert resolved.mb_recording_id == "rec-1"
    assert resolved.mb_release_id == "rel-1"
    assert resolved.mb_artist_ids == ("a", "b")
    assert resolved.isrc == "US123"
    assert resolved.label == "Label"
    assert resolved.catalog_number == "CAT"
    assert resolved.album == "MB Album"
    assert resolved.date == "2011-05-23"
    assert resolved.genres == ("rock", "pop")
    _assert_provenance_invariants(resolved)


def test_empty_enrichment_is_equivalent_to_no_enrichment() -> None:
    for source in (build_source_metadata(FULL_INFO), build_source_metadata({}), SourceMetadata(title="T", artists=("A",))):
        assert resolve_metadata(source, MusicBrainzEnrichment()) == resolve_metadata(source)


def test_fallback_title_and_artists_are_never_replaced_by_enrichment() -> None:
    source = build_source_metadata({})
    enrichment = MusicBrainzEnrichment(
        recording_id="rec-1",
        release_id="rel-1",
        album="MB Album",
        date="2011",
        genres=("rock",),
        release_aligned=True,
    )
    resolved = resolve_metadata(source, enrichment)
    assert resolved.title == UNKNOWN_TITLE
    assert resolved.artists == (UNKNOWN_ARTIST,)
    assert resolved.album_artist == UNKNOWN_ARTIST
    assert resolved.provenance["title"] == "fallback"
    assert resolved.provenance["artists"] == "fallback"
    assert resolved.provenance["album_artist"] == "fallback"
    # Missing album/date/genres are filled; MB ids come through.
    assert resolved.album == "MB Album"
    assert resolved.date == "2011"
    assert resolved.genres == ("rock",)
    assert resolved.mb_recording_id == "rec-1"
    assert resolved.mb_release_id == "rel-1"
    assert resolved.provenance["album"] == "musicbrainz"
    _assert_provenance_invariants(resolved)


def test_resolver_trusts_enrichment_as_already_release_policy_filtered() -> None:
    # Release-derived gating happens in enrichment_from_match; a manually built
    # enrichment is treated as already filtered, so its non-empty values are
    # applied to missing source fields.
    source = SourceMetadata(title="Song", artists=("A",), album="", date="", genres=())
    enrichment = MusicBrainzEnrichment(
        recording_id="rec",
        release_id="rel",
        album="MB Album",
        date="2011",
        label="L",
        catalog_number="C",
        genres=("rock",),
        release_aligned=False,
    )
    resolved = resolve_metadata(source, enrichment)
    assert resolved.album == "MB Album"
    assert resolved.date == "2011"
    assert resolved.genres == ("rock",)
    assert resolved.mb_release_id == "rel"
    assert resolved.label == "L"
    assert resolved.catalog_number == "C"


def test_resolve_metadata_is_deterministic_and_leaves_inputs_untouched() -> None:
    source = build_source_metadata(FULL_INFO)
    enrichment = MusicBrainzEnrichment(recording_id="rec", album="MB", date="2000", genres=("rock",), release_aligned=True)
    first = resolve_metadata(source, enrichment)
    second = resolve_metadata(source, enrichment)
    assert first == second
    assert source == build_source_metadata(FULL_INFO)
    assert enrichment.album == "MB"


def test_provenance_invariants_hold_across_resolution_modes() -> None:
    full = build_source_metadata(FULL_INFO)
    minimal = build_source_metadata({})
    partial = SourceMetadata(title="Song", artists=("A", "B"), album="", date="", genres=())
    cases = [
        resolve_metadata(full),
        resolve_metadata(minimal),
        resolve_metadata(full, MusicBrainzEnrichment(album="MB", date="2011", genres=("rock",), release_aligned=True)),
        resolve_metadata(partial, MusicBrainzEnrichment(recording_id="rec", album="MB", date="2011", genres=("rock",), release_aligned=True)),
        resolve_metadata(partial, MusicBrainzEnrichment()),
    ]
    for resolved in cases:
        _assert_provenance_invariants(resolved)
    # Multi-artist display helpers.
    resolved = resolve_metadata(partial)
    assert resolved.primary_artist == "A"
    assert resolved.artists_display == "A, B"
