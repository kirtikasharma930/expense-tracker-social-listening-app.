"""
YouTube Data API v3 Comment Ingestion Module for Expense Tracker App.

Securely reads YOUTUBE_API_KEY from .env / environment variables, fetches
public video comments with pagination, handles API & quota errors without
exposing the API key, prevents duplicate comment ingestion by comment ID,
and routes comments into the existing sentiment pipeline and SQLite database.
"""

from __future__ import annotations

import datetime
import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Optional, Set

from src.sentiment import (
    DEFAULT_SENTIMENT_DB_PATH,
    _get_sentiment_conn,
    ingest_text_event,
    load_env_key,
)

YOUTUBE_COMMENT_THREADS_URL = "https://www.googleapis.com/youtube/v3/commentThreads"
VIDEO_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{11}$")


class YouTubeAPIError(Exception):
    """Raised when the YouTube Data API returns an HTTP, quota, or network error."""

    def __init__(self, message: str, status_code: Optional[int] = None, reason: Optional[str] = None):
        super().__init__(message)
        self.status_code = status_code
        self.reason = reason


def load_youtube_api_key(env_path: str = ".env") -> Optional[str]:
    """Load YOUTUBE_API_KEY securely from environment variables or .env."""
    return load_env_key("YOUTUBE_API_KEY", env_path=env_path)


def extract_video_id(video_url_or_id: str) -> str:
    """
    Extract an 11-character YouTube video ID from standard watch, short, embed,
    live, or youtu.be URLs, or validate a raw 11-character video ID.
    """
    raw = "" if video_url_or_id is None else str(video_url_or_id).strip()
    if not raw:
        raise ValueError("Please provide a valid YouTube video URL or 11-character video ID.")

    if VIDEO_ID_PATTERN.match(raw):
        return raw

    parsed = urllib.parse.urlparse(raw)
    host = parsed.netloc.lower()
    if host.startswith("www."):
        host = host[4:]

    candidate = ""
    if host == "youtu.be":
        candidate = parsed.path.lstrip("/").split("/")[0]
    elif host in {"youtube.com", "m.youtube.com", "music.youtube.com"}:
        if parsed.path == "/watch":
            qs = urllib.parse.parse_qs(parsed.query)
            candidate = qs.get("v", [""])[0]
        else:
            parts = [p for p in parsed.path.split("/") if p]
            if len(parts) >= 2 and parts[0] in {"shorts", "embed", "live", "v"}:
                candidate = parts[1]

    if VIDEO_ID_PATTERN.match(candidate):
        return candidate

    raise ValueError("Could not extract a valid YouTube video ID from the provided input.")


def _parse_http_error(err: urllib.error.HTTPError) -> YouTubeAPIError:
    """Translate YouTube HTTP errors into safe, key-free user messages."""
    status = getattr(err, "code", None)
    reason = None
    api_msg = ""

    try:
        raw_body = err.read().decode("utf-8", errors="ignore")
        payload = json.loads(raw_body)
        err_obj = payload.get("error", {})
        api_msg = str(err_obj.get("message", ""))
        errors_list = err_obj.get("errors", [])
        if errors_list and isinstance(errors_list, list):
            reason = errors_list[0].get("reason")
    except Exception:
        pass

    # Scrub any accidental key substring just in case
    if "key=" in api_msg:
        api_msg = re.sub(r"key=[^&\s]+", "key=***", api_msg)

    if reason in {"quotaExceeded", "dailyLimitExceeded", "userRateLimitExceeded"} or status == 429:
        return YouTubeAPIError(
            "YouTube API quota or rate limit exceeded. Please wait before fetching more comments.",
            status_code=status,
            reason=reason or "quotaExceeded",
        )
    if reason == "commentsDisabled":
        return YouTubeAPIError(
            "Comments are disabled on this YouTube video.",
            status_code=status,
            reason=reason,
        )
    if status in {400, 403} and (reason in {"keyInvalid", "forbidden", "accessNotConfigured"} or "API key" in api_msg):
        return YouTubeAPIError(
            "YouTube API request rejected (invalid key or YouTube Data API v3 not enabled in Google Cloud).",
            status_code=status,
            reason=reason or "keyInvalid",
        )
    if status == 404 or reason == "videoNotFound":
        return YouTubeAPIError(
            "YouTube video not found or unavailable.",
            status_code=status,
            reason=reason or "videoNotFound",
        )

    detail = f": {api_msg}" if api_msg else ""
    return YouTubeAPIError(
        f"YouTube API request failed (HTTP {status}){detail}",
        status_code=status,
        reason=reason,
    )


def _format_published_at(published_at: Optional[str]) -> str:
    """Convert YouTube RFC3339 timestamp to standard YYYY-MM-DD HH:MM:SS UTC."""
    if not published_at:
        return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    try:
        dt = datetime.datetime.fromisoformat(published_at.replace("Z", "+00:00"))
        return dt.astimezone(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    except ValueError:
        return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def get_existing_youtube_comment_ids(
    video_id: Optional[str] = None,
    db_path: str = DEFAULT_SENTIMENT_DB_PATH,
) -> Set[str]:
    """
    Return already-persisted raw YouTube comment IDs (stripping 'yt_' prefix)
    so polling can skip unnecessary pagination requests.
    """
    if not db_path or not os.path.exists(db_path):
        return set()

    conn = _get_sentiment_conn(db_path)
    try:
        if video_id:
            rows = conn.execute(
                "SELECT event_id FROM sentiment_events WHERE source = ? AND event_id LIKE 'yt_%'",
                (f"YouTube ({video_id})",),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT event_id FROM sentiment_events WHERE event_id LIKE 'yt_%'"
            ).fetchall()
        return {row[0][3:] for row in rows if row and row[0]}
    except Exception:
        return set()
    finally:
        conn.close()


def fetch_youtube_comments(
    video_url_or_id: str,
    api_key: Optional[str] = None,
    max_comments: int = 50,
    max_pages: int = 3,
    order: str = "time",
    timeout: float = 8.0,
    env_path: str = ".env",
    known_comment_ids: Optional[Set[str]] = None,
) -> Dict[str, Any]:
    """
    Fetch public top-level YouTube comments via YouTube Data API v3 with pagination.
    When `known_comment_ids` is supplied and `order == 'time'`, stops fetching
    additional pages as soon as an already-seen comment ID is encountered to
    conserve API quota.

    Returns
    -------
    Dict[str, Any]
        {'video_id': str, 'comments': List[Dict], 'pages_fetched': int, 'has_more': bool, 'stopped_early': bool}
    """
    key = api_key if api_key is not None else load_youtube_api_key(env_path=env_path)
    if not key:
        raise ValueError(
            "YOUTUBE_API_KEY is missing. Add your key to the .env file before fetching YouTube comments."
        )

    video_id = extract_video_id(video_url_or_id)
    max_comments = max(1, int(max_comments))
    max_pages = max(1, int(max_pages))
    valid_order = order if order in {"time", "relevance"} else "time"
    known_ids = known_comment_ids or set()

    collected: List[Dict[str, Any]] = []
    seen_ids = set()
    page_token: Optional[str] = None
    pages_fetched = 0
    stopped_early = False
    skipped_known_count = 0

    while pages_fetched < max_pages and len(collected) < max_comments:
        page_size = min(100, max_comments - len(collected))
        params = {
            "part": "snippet",
            "videoId": video_id,
            "maxResults": str(page_size),
            "order": valid_order,
            "textFormat": "plainText",
            "key": key,
        }
        if page_token:
            params["pageToken"] = page_token

        url = f"{YOUTUBE_COMMENT_THREADS_URL}?{urllib.parse.urlencode(params)}"
        req = urllib.request.Request(url, headers={"Accept": "application/json"}, method="GET")

        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            raise _parse_http_error(err) from None
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as err:
            raise YouTubeAPIError(f"Network or response error while contacting YouTube API: {type(err).__name__}") from None

        pages_fetched += 1
        hit_known = False
        for item in data.get("items", []):
            if not isinstance(item, dict):
                continue
            item_snippet = item.get("snippet")
            if not isinstance(item_snippet, dict):
                continue
            top_comment = item_snippet.get("topLevelComment")
            if not isinstance(top_comment, dict):
                continue
            comment_id = str(top_comment.get("id") or item.get("id") or "").strip()
            c_snippet = top_comment.get("snippet")
            if not isinstance(c_snippet, dict):
                continue
            text = str(c_snippet.get("textDisplay") or c_snippet.get("textOriginal") or "").strip()

            if not comment_id or not text or comment_id in seen_ids:
                continue

            if comment_id in known_ids and valid_order == "time":
                hit_known = True
                skipped_known_count += 1
                continue

            seen_ids.add(comment_id)
            collected.append({
                "comment_id": comment_id,
                "video_id": video_id,
                "author": str(c_snippet.get("authorDisplayName") or "YouTube User"),
                "text": text,
                "published_at": _format_published_at(c_snippet.get("publishedAt")),
                "like_count": int(c_snippet.get("likeCount") or 0),
            })
            if len(collected) >= max_comments:
                break

        page_token = data.get("nextPageToken")
        if hit_known:
            stopped_early = True
            break
        if not page_token:
            break

    return {
        "video_id": video_id,
        "comments": collected,
        "pages_fetched": pages_fetched,
        "has_more": bool(page_token) and not stopped_early,
        "stopped_early": stopped_early,
        "skipped_known_count": skipped_known_count,
    }


def ingest_youtube_comments(
    video_url_or_id: str,
    api_key: Optional[str] = None,
    max_comments: int = 50,
    max_pages: int = 3,
    order: str = "time",
    db_path: Optional[str] = DEFAULT_SENTIMENT_DB_PATH,
    use_gemini: bool = False,
    env_path: str = ".env",
) -> Dict[str, Any]:
    """
    Fetch public YouTube comments, classify sentiment via sentiment.py, and
    persist new comments into SQLite without deleting or duplicating old records.
    """
    vid = extract_video_id(video_url_or_id)
    known_ids = get_existing_youtube_comment_ids(video_id=vid, db_path=db_path) if db_path else set()

    fetch_res = fetch_youtube_comments(
        video_url_or_id=vid,
        api_key=api_key,
        max_comments=max_comments,
        max_pages=max_pages,
        order=order,
        env_path=env_path,
        known_comment_ids=known_ids,
    )

    inserted_count = 0
    duplicate_count = int(fetch_res.get("skipped_known_count", 0))
    ingested_records: List[Dict[str, Any]] = []

    for c in fetch_res["comments"]:
        ev = ingest_text_event(
            text=c["text"],
            source=f"YouTube ({fetch_res['video_id']})",
            created_at=c["published_at"],
            db_path=db_path,
            use_gemini=use_gemini,
            event_id=f"yt_{c['comment_id']}",
            skip_duplicates=True,
        )
        ingested_records.append(ev)
        if ev.get("inserted", True):
            inserted_count += 1
        else:
            duplicate_count += 1

    return {
        "video_id": fetch_res["video_id"],
        "fetched_count": len(fetch_res["comments"]),
        "inserted_count": inserted_count,
        "duplicate_count": duplicate_count,
        "pages_fetched": fetch_res["pages_fetched"],
        "has_more": fetch_res["has_more"],
        "stopped_early": fetch_res.get("stopped_early", False),
        "records": ingested_records,
    }
