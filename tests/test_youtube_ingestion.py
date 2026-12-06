"""
Unit Tests for YouTube Data API v3 Comment Ingestion Module (Mocked API Responses).
"""

import io
import json
import urllib.error
from unittest.mock import patch

import pytest

from src.sentiment import (
    ingest_text_event,
    init_sentiment_db,
    load_sentiment_events,
)
from src.youtube_ingestion import (
    YouTubeAPIError,
    extract_video_id,
    fetch_youtube_comments,
    get_existing_youtube_comment_ids,
    ingest_youtube_comments,
    load_youtube_api_key,
)


class _MockHTTPResponse:
    def __init__(self, payload: dict):
        self._buf = io.BytesIO(json.dumps(payload).encode("utf-8"))

    def read(self):
        return self._buf.read()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def test_load_youtube_api_key_from_env_file(tmp_path, monkeypatch):
    """Verify YOUTUBE_API_KEY loads from .env and rejects empty/placeholder values."""
    monkeypatch.delenv("YOUTUBE_API_KEY", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text("YOUTUBE_API_KEY=\n", encoding="utf-8")
    assert load_youtube_api_key(str(env_file)) is None

    env_file.write_text("YOUTUBE_API_KEY=your_youtube_key_here\n", encoding="utf-8")
    assert load_youtube_api_key(str(env_file)) is None

    env_file.write_text("YOUTUBE_API_KEY=mock_yt_secret_999\n", encoding="utf-8")
    assert load_youtube_api_key(str(env_file)) == "mock_yt_secret_999"


def test_extract_video_id_formats():
    """Verify extraction across watch, short, shorts, live, embed URLs, and raw IDs."""
    vid = "dQw4w9WgXcQ"
    assert extract_video_id(vid) == vid
    assert extract_video_id(f"https://www.youtube.com/watch?v={vid}&t=12s") == vid
    assert extract_video_id(f"https://youtu.be/{vid}?si=abc") == vid
    assert extract_video_id(f"https://www.youtube.com/shorts/{vid}") == vid
    assert extract_video_id(f"https://www.youtube.com/embed/{vid}") == vid
    assert extract_video_id(f"https://www.youtube.com/live/{vid}") == vid

    with pytest.raises(ValueError):
        extract_video_id("")
    with pytest.raises(ValueError):
        extract_video_id("https://example.com/not-youtube")


def test_fetch_youtube_comments_pagination_and_duplicate_prevention(tmp_path):
    """Verify multi-page nextPageToken pagination, sentiment persistence, and deduplication."""
    db_file = str(tmp_path / "sentiment_yt.db")
    init_sentiment_db(db_file)

    # Pre-existing manual record in SQLite that must NOT be deleted
    ingest_text_event("Existing manual note", source="Manual Entry", db_path=db_file)

    page1 = {
        "nextPageToken": "TOKEN_PAGE_2",
        "items": [
            {
                "id": "c1",
                "snippet": {
                    "topLevelComment": {
                        "id": "c1",
                        "snippet": {
                            "authorDisplayName": "Alice",
                            "textDisplay": "Love this budget tracker, super helpful!",
                            "publishedAt": "2026-12-06T10:00:00Z",
                            "likeCount": 4,
                        },
                    }
                },
            }
        ],
    }
    page2 = {
        "items": [
            {
                "id": "c2",
                "snippet": {
                    "topLevelComment": {
                        "id": "c2",
                        "snippet": {
                            "authorDisplayName": "Bob",
                            "textDisplay": "CSV upload failed with broken error",
                            "publishedAt": "2026-12-06T10:05:00Z",
                            "likeCount": 1,
                        },
                    }
                },
            }
        ],
    }

    with patch("urllib.request.urlopen", side_effect=[_MockHTTPResponse(page1), _MockHTTPResponse(page2)]) as mock_open:
        res1 = ingest_youtube_comments(
            "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
            api_key="dummy_key_not_printed",
            max_comments=10,
            max_pages=3,
            db_path=db_file,
        )
        assert mock_open.call_count == 2
        assert res1["pages_fetched"] == 2
        assert res1["fetched_count"] == 2
        assert res1["inserted_count"] == 2
        assert res1["duplicate_count"] == 0

    stored = load_sentiment_events(db_path=db_file)
    assert len(stored) == 3  # 1 existing manual + 2 YouTube comments
    sentiments = dict(zip(stored["event_id"], stored["sentiment"]))
    assert sentiments["yt_c1"] == "Positive"
    assert sentiments["yt_c2"] == "Negative"

    # Re-ingest same comments -> early stop skips page 2 and counts known duplicate
    with patch("urllib.request.urlopen", side_effect=[_MockHTTPResponse(page1), _MockHTTPResponse(page2)]) as mock_open2:
        res2 = ingest_youtube_comments(
            "dQw4w9WgXcQ",
            api_key="dummy_key_not_printed",
            max_comments=10,
            max_pages=3,
            db_path=db_file,
        )
        assert mock_open2.call_count == 1
        assert res2["inserted_count"] == 0
        assert res2["duplicate_count"] == 1
        assert res2["stopped_early"] is True

    # Re-ingest with order='relevance' -> fetches all pages, SQLite INSERT OR IGNORE skips both
    with patch("urllib.request.urlopen", side_effect=[_MockHTTPResponse(page1), _MockHTTPResponse(page2)]):
        res3 = ingest_youtube_comments(
            "dQw4w9WgXcQ",
            api_key="dummy_key_not_printed",
            max_comments=10,
            max_pages=3,
            order="relevance",
            db_path=db_file,
        )
        assert res3["inserted_count"] == 0
        assert res3["duplicate_count"] == 2

    assert len(load_sentiment_events(db_path=db_file)) == 3


def test_youtube_api_error_and_quota_handling_never_leaks_key():
    """Verify quota/disabled/404/network errors are handled cleanly without leaking API keys."""
    secret = "SUPER_SECRET_YT_KEY_12345"

    def _make_http_err(code: int, reason: str, msg: str):
        body = json.dumps({"error": {"message": msg, "errors": [{"reason": reason}]}}).encode("utf-8")
        return urllib.error.HTTPError(
            url=f"https://www.googleapis.com/youtube/v3/commentThreads?key={secret}",
            code=code,
            msg="Error",
            hdrs=None,
            fp=io.BytesIO(body),
        )

    # Missing key
    with pytest.raises(ValueError, match="YOUTUBE_API_KEY is missing"):
        fetch_youtube_comments("dQw4w9WgXcQ", api_key="")

    # Quota exceeded (403)
    with patch("urllib.request.urlopen", side_effect=_make_http_err(403, "quotaExceeded", "Quota exceeded")):
        with pytest.raises(YouTubeAPIError, match="quota") as exc_info:
            fetch_youtube_comments("dQw4w9WgXcQ", api_key=secret)
        assert secret not in str(exc_info.value)

    # Comments disabled (403)
    with patch("urllib.request.urlopen", side_effect=_make_http_err(403, "commentsDisabled", "Comments disabled")):
        with pytest.raises(YouTubeAPIError, match="disabled") as exc_info:
            fetch_youtube_comments("dQw4w9WgXcQ", api_key=secret)
        assert secret not in str(exc_info.value)

    # Video not found (404)
    with patch("urllib.request.urlopen", side_effect=_make_http_err(404, "videoNotFound", "Not found")):
        with pytest.raises(YouTubeAPIError, match="not found") as exc_info:
            fetch_youtube_comments("dQw4w9WgXcQ", api_key=secret)
        assert secret not in str(exc_info.value)

    # Network error
    with patch("urllib.request.urlopen", side_effect=urllib.error.URLError("timed out")):
        with pytest.raises(YouTubeAPIError, match="Network or response error") as exc_info:
            fetch_youtube_comments("dQw4w9WgXcQ", api_key=secret)
        assert secret not in str(exc_info.value)


def test_early_stop_pagination_and_malformed_items_skipped(tmp_path):
    """Verify polling stops early when hitting stored IDs and skips empty/malformed items."""
    db_file = str(tmp_path / "sentiment_early.db")
    init_sentiment_db(db_file)
    # Pre-store comment c_old in SQLite
    ingest_text_event(
        "Old comment already stored",
        source="YouTube (dQw4w9WgXcQ)",
        db_path=db_file,
        event_id="yt_c_old",
        skip_duplicates=True,
    )

    known_ids = get_existing_youtube_comment_ids(video_id="dQw4w9WgXcQ", db_path=db_file)
    assert "c_old" in known_ids

    page1 = {
        "nextPageToken": "SHOULD_NOT_BE_FETCHED",
        "items": [
            {"id": "bad_item", "snippet": None},  # Malformed item
            {
                "id": "c_empty",
                "snippet": {"topLevelComment": {"id": "c_empty", "snippet": {"textDisplay": "   "}}},
            },
            {
                "id": "c_new",
                "snippet": {
                    "topLevelComment": {
                        "id": "c_new",
                        "snippet": {"textDisplay": "Awesome update!", "publishedAt": "2026-12-06T12:00:00Z"},
                    }
                },
            },
            {
                "id": "c_old",
                "snippet": {
                    "topLevelComment": {
                        "id": "c_old",
                        "snippet": {"textDisplay": "Old comment already stored", "publishedAt": "2026-12-06T11:00:00Z"},
                    }
                },
            },
        ],
    }

    with patch("urllib.request.urlopen", return_value=_MockHTTPResponse(page1)) as mock_open:
        res = ingest_youtube_comments(
            "dQw4w9WgXcQ",
            api_key="dummy_key",
            max_comments=50,
            max_pages=5,
            db_path=db_file,
        )
        # Stopped early on page 1 without fetching page 2
        assert mock_open.call_count == 1
        assert res["pages_fetched"] == 1
        assert res["stopped_early"] is True
        assert res["inserted_count"] == 1
        assert res["fetched_count"] == 1
