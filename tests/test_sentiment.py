"""
Unit Tests for Real-Time Sentiment Analysis Module.
"""

import io
import json
from unittest.mock import patch

import pandas as pd
import pytest

from src.sentiment import (
    classify_sentiment,
    classify_sentiment_gemini,
    clear_sentiment_events,
    compute_sentiment_distribution,
    compute_sentiment_trends,
    extract_top_keywords,
    find_recurring_negative_feedback,
    generate_stream_batch,
    generate_sentiment_insights,
    ingest_text_event,
    init_sentiment_db,
    list_sentiment_sources,
    load_gemini_api_key,
    load_sentiment_events,
)


def test_classify_sentiment_polarity_and_negations():
    """Verify Positive, Negative, Neutral labels and negation handling."""
    pos = classify_sentiment("Great clean interface and very easy budget tracking!")
    assert pos["label"] == "Positive"
    assert pos["score"] > 0.05

    neg = classify_sentiment("App crash and slow CSV upload error!")
    assert neg["label"] == "Negative"
    assert neg["score"] < -0.05

    negated = classify_sentiment("This upload is not good and not reliable.")
    assert negated["label"] == "Negative"

    neu = classify_sentiment("Submitted a transaction note today.")
    assert neu["label"] == "Neutral"

    empty = classify_sentiment("   ")
    assert empty["label"] == "Neutral"
    assert empty["score"] == 0.0


def test_sqlite_stream_ingestion_and_persistence(tmp_path):
    """Verify continuous event ingestion, loading, empty validation, and clearing."""
    db_file = str(tmp_path / "test_sentiment.db")
    init_sentiment_db(db_file)

    with pytest.raises(ValueError):
        ingest_text_event("   ", db_path=db_file)

    ev = ingest_text_event("Awesome budget summary!", source="Web", db_path=db_file)
    assert ev["sentiment"] == "Positive"

    batch = generate_stream_batch(n_events=4, seed=42, db_path=db_file)
    assert len(batch) == 4

    loaded = load_sentiment_events(db_path=db_file)
    assert len(loaded) == 5

    clear_sentiment_events(db_path=db_file)
    assert load_sentiment_events(db_path=db_file).empty


def test_sentiment_distribution_trends_and_empty_handling():
    """Verify live distribution, chronological trends, and empty input safety."""
    empty_dist = compute_sentiment_distribution(pd.DataFrame())
    assert empty_dist["total_events"] == 0
    assert empty_dist["percentages"]["Negative"] == 0.0
    assert compute_sentiment_trends(pd.DataFrame()).empty

    df = pd.DataFrame([
        {"created_at": "2026-12-06 10:00:10", "sentiment": "Positive", "score": 0.6},
        {"created_at": "2026-12-06 10:00:45", "sentiment": "Negative", "score": -0.7},
        {"created_at": "2026-12-06 10:01:15", "sentiment": "Neutral", "score": 0.0},
        {"created_at": "2026-12-06 10:01:30", "sentiment": "Negative", "score": -0.5},
    ])
    dist = compute_sentiment_distribution(df)
    assert dist["total_events"] == 4
    assert dist["counts"] == {"Positive": 1, "Negative": 2, "Neutral": 1}
    assert dist["percentages"]["Negative"] == 50.0

    trends = compute_sentiment_trends(df, freq="min")
    assert len(trends) == 2
    assert list(trends["time_bucket"]) == ["2026-12-06 10:00", "2026-12-06 10:01"]
    assert trends.iloc[0]["Positive"] == 1
    assert trends.iloc[1]["Negative"] == 1


def test_recurring_negative_feedback_and_recommendations():
    """Verify recurring negative phrase detection and deterministic insight generation."""
    df = pd.DataFrame([
        {"created_at": "2026-12-06 10:00:00", "source": "Mobile", "raw_text": "App crash during CSV export", "sentiment": "Negative", "score": -0.7},
        {"created_at": "2026-12-06 10:01:00", "source": "Support", "raw_text": "Another app crash on upload", "sentiment": "Negative", "score": -0.8},
        {"created_at": "2026-12-06 10:02:00", "source": "Web", "raw_text": "Great smooth dashboard!", "sentiment": "Positive", "score": 0.75},
    ])
    rec = find_recurring_negative_feedback(df, min_count=2)
    assert not rec.empty
    assert "crash" in rec["theme"].tolist()

    insights = generate_sentiment_insights(df)
    assert len(insights) >= 2
    assert any("Negative" in item["observation"] for item in insights)
    assert any("crash" in item["observation"].lower() for item in insights)

    empty_insights = generate_sentiment_insights(pd.DataFrame())
    assert len(empty_insights) == 1


def test_load_gemini_api_key_and_fallback(tmp_path, monkeypatch):
    """Verify .env key loading, placeholder rejection, and offline fallback."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text("GEMINI_API_KEY=your_gemini_api_key_here\n", encoding="utf-8")
    assert load_gemini_api_key(str(env_file)) is None

    env_file.write_text("GEMINI_API_KEY=test_fake_key_value_123\n", encoding="utf-8")
    assert load_gemini_api_key(str(env_file)) == "test_fake_key_value_123"

    # Without API key, classify_sentiment_gemini falls back to offline scorer
    res_offline = classify_sentiment_gemini("Great smooth charts!", api_key=None)
    assert res_offline["label"] == "Positive"
    assert res_offline["engine"] == "offline"

    # Mocked Gemini API response parsing
    fake_payload = json.dumps({
        "candidates": [{
            "content": {
                "parts": [{"text": '{"label": "Negative", "score": -0.82, "confidence": 0.94}'}]
            }
        }]
    }).encode("utf-8")

    class _FakeResp:
        def __enter__(self):
            return io.BytesIO(fake_payload)
        def __exit__(self, *args):
            return False

    with patch("urllib.request.urlopen", return_value=_FakeResp()):
        res_ai = classify_sentiment_gemini("Unexpected charge on statement", api_key="mock_key")
        assert res_ai["label"] == "Negative"
        assert res_ai["score"] == -0.82
        assert res_ai["engine"] == "gemini"

    # Network error gracefully falls back to offline scorer
    with patch("urllib.request.urlopen", side_effect=OSError("network down")):
        res_err = classify_sentiment_gemini("Love this fast app", api_key="mock_key")
        assert res_err["label"] == "Positive"
        assert res_err["engine"] == "offline-fallback"


def test_top_keywords_and_increasing_negative_trend_with_examples():
    """Verify top keywords extraction, increasing negative trend alert, and supporting examples."""
    assert extract_top_keywords(pd.DataFrame()).empty

    df = pd.DataFrame([
        {"created_at": "2026-12-06 10:00:00", "source": "YouTube (vid1)", "raw_text": "Love the clean budget charts!", "sentiment": "Positive", "score": 0.7},
        {"created_at": "2026-12-06 10:01:00", "source": "YouTube (vid1)", "raw_text": "Great helpful dashboard tracking!", "sentiment": "Positive", "score": 0.8},
        {"created_at": "2026-12-06 10:02:00", "source": "YouTube (vid1)", "raw_text": "Export crash error on large CSV", "sentiment": "Negative", "score": -0.8},
        {"created_at": "2026-12-06 10:03:00", "source": "YouTube (vid1)", "raw_text": "Another crash error while filtering", "sentiment": "Negative", "score": -0.85},
    ])

    kw_df = extract_top_keywords(df, top_n=10, min_count=1)
    assert not kw_df.empty
    assert "crash" in kw_df["keyword"].tolist()
    crash_row = kw_df[kw_df["keyword"] == "crash"].iloc[0]
    assert crash_row["mentions"] == 2
    assert crash_row["dominant_sentiment"] == "Negative"

    insights = generate_sentiment_insights(df)
    assert any("Increasing negative sentiment" in item["observation"] for item in insights)
    trend_item = next(item for item in insights if "Increasing negative sentiment" in item["observation"])
    assert len(trend_item["examples"]) >= 1
    assert any("crash" in ex.lower() for ex in trend_item["examples"])


def test_source_isolation_and_emoji_sentiment(tmp_path):
    """Verify source-isolated loading keeps synthetic data separate and emoji cues classify."""
    assert classify_sentiment("GIVE ME A CHANCE PLEASE ❤️❤️")["label"] == "Positive"
    assert classify_sentiment("I cant sign up cause im in romania :(")["label"] == "Negative"

    db_file = str(tmp_path / "isolated_sentiment.db")
    ingest_text_event("CSV upload failed error", source="Support Chat", db_path=db_file)
    ingest_text_event("Awesome challenge!", source="YouTube (vidABC12345)", db_path=db_file, event_id="yt_1", skip_duplicates=True)

    sources = list_sentiment_sources(db_file)
    assert "Support Chat" in sources
    assert "YouTube (vidABC12345)" in sources

    yt_only = load_sentiment_events(db_file, source="YouTube (vidABC12345)")
    assert len(yt_only) == 1
    assert yt_only.iloc[0]["raw_text"] == "Awesome challenge!"

    all_events = load_sentiment_events(db_file)
    assert len(all_events) == 2
