"""
Real-Time Sentiment Analysis Module for Expense Tracker App.

Provides:
- Pure-Python negation- and intensifier-aware sentiment classification
- SQLite (WAL mode) persistence for continuous incoming text streams
- Reproducible incoming feedback stream generator for live testing/demos
- Live sentiment distribution, time-bucketed trends, recurring negative
  feedback detection, and deterministic actionable recommendations
"""

from __future__ import annotations

import datetime
import json
import os
import re
import sqlite3
import urllib.error
import urllib.request
import uuid
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

DEFAULT_SENTIMENT_DB_PATH = os.path.join("data", "sentiment.db")

POSITIVE_WORDS: Dict[str, float] = {
    "accurate": 1.6, "amazing": 2.2, "awesome": 2.2, "best": 2.0, "clean": 1.4,
    "clear": 1.3, "convenient": 1.6, "easy": 1.5, "effective": 1.5, "efficient": 1.6,
    "excellent": 2.3, "fast": 1.5, "friendly": 1.5, "good": 1.4, "great": 2.0,
    "happy": 1.8, "helpful": 1.7, "intuitive": 1.7, "love": 2.3, "loved": 2.3,
    "nice": 1.3, "organized": 1.4, "quick": 1.4, "reliable": 1.7, "responsive": 1.5,
    "saved": 1.6, "seamless": 1.9, "simple": 1.3, "smooth": 1.6, "solid": 1.4,
    "super": 1.8, "thanks": 1.3, "useful": 1.6, "well": 1.2, "wonderful": 2.2,
}

NEGATIVE_WORDS: Dict[str, float] = {
    "annoying": -1.7, "awful": -2.3, "bad": -1.6, "broken": -2.2, "bug": -1.8,
    "bugs": -1.9, "confusing": -1.6, "crash": -2.3, "crashed": -2.3, "crashes": -2.3,
    "delay": -1.5, "delayed": -1.6, "difficult": -1.5, "disappointed": -1.9,
    "duplicate": -1.5, "error": -1.8, "errors": -1.9, "expensive": -1.5,
    "fail": -2.0, "failed": -2.1, "failing": -2.0, "fee": -1.3, "fees": -1.4,
    "freeze": -1.9, "frustrating": -2.0, "glitch": -1.7, "hard": -1.2,
    "hate": -2.3, "hidden": -1.4, "incorrect": -1.8, "issue": -1.5, "issues": -1.6,
    "lag": -1.7, "laggy": -1.8, "missing": -1.6, "overcharge": -2.2, "overcharged": -2.3,
    "poor": -1.8, "problem": -1.6, "problems": -1.7, "slow": -1.7, "stuck": -1.7,
    "terrible": -2.4, "unable": -1.6, "unfair": -1.8, "unusable": -2.4, "worst": -2.5,
    "wrong": -1.8,
}

NEGATIONS = {"not", "no", "never", "neither", "nor", "hardly", "barely", "dont", "don't", "didnt", "didn't", "cant", "can't", "isnt", "isn't", "wasnt", "wasn't", "wont", "won't"}
INTENSIFIERS = {"very": 1.35, "really": 1.3, "extremely": 1.5, "super": 1.3, "too": 1.25, "quite": 1.15, "totally": 1.35, "completely": 1.4}

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "but", "by", "for", "from",
    "had", "has", "have", "i", "in", "is", "it", "its", "me", "my", "of", "on",
    "or", "our", "so", "that", "the", "their", "them", "they", "this", "to", "was",
    "we", "were", "when", "with", "you", "your", "app", "expense", "tracker",
}

SAMPLE_FEEDBACK_POOL: List[Tuple[str, str]] = [
    ("App Store", "Love how easy and fast the budget tracking charts are!"),
    ("Support Chat", "CSV upload failed with a date format error on my bank file."),
    ("Web Feedback", "Categorization is accurate and saved me time this month."),
    ("Mobile App", "Dashboard is slow and laggy when filtering large transactions."),
    ("Support Chat", "CSV upload failed again and showed duplicate transaction errors."),
    ("App Store", "Great clean interface, very intuitive for monthly spending."),
    ("Mobile App", "App crash right after clicking export CSV on mobile."),
    ("Billing Support", "Hidden fee alert did not catch an unexpected overcharge."),
    ("Web Feedback", "Checked my monthly totals today, works as expected."),
    ("Support Chat", "Sync is slow and missing recent card transactions."),
    ("App Store", "Best personal finance tracker, super helpful insights!"),
    ("Mobile App", "App crash when uploading bank statement with missing category."),
    ("Web Feedback", "Submitted a transaction note for grocery shopping."),
    ("Billing Support", "Unexpected overcharge fee appeared twice, duplicate billing issue."),
]

THEME_RECOMMENDATIONS: Dict[str, str] = {
    "csv": "Improve CSV upload validation with clearer column/date error messages and sample templates.",
    "upload": "Improve CSV upload validation with clearer column/date error messages and sample templates.",
    "crash": "Prioritize stability debugging around export/upload flows and capture stack traces for crashes.",
    "slow": "Optimize DataFrame caching (`@st.cache_data`) and pagination for large transaction tables.",
    "laggy": "Optimize DataFrame caching (`@st.cache_data`) and pagination for large transaction tables.",
    "duplicate": "Surface deduplication previews before persisting records so users see skipped duplicates clearly.",
    "fee": "Add keyword-based fee alerts and highlight recurring bank/service fees in the insights banner.",
    "overcharge": "Highlight sudden amount spikes per merchant in anomaly review and verify alert thresholds.",
    "missing": "Review ingestion mapping for optional fields and notify users when rows are dropped during cleaning.",
    "error": "Audit recent validation exceptions and provide inline corrective hints in the UI.",
}


EMOJI_SENTIMENT_CUES: Dict[str, float] = {
    "❤️": 1.6, "❤": 1.6, "💕": 1.5, "😍": 1.8, "🔥": 1.4, "🎉": 1.5,
    "👍": 1.5, "👏": 1.5, "😊": 1.4, "😁": 1.4, "💯": 1.6, "🥳": 1.6,
    ":)": 1.3, ":-)": 1.3, ":d": 1.4,
    ":(": -1.5, ":-(": -1.5, "😭": -1.6, "😡": -1.9, "🤬": -2.1,
    "👎": -1.6, "💔": -1.7, "😢": -1.5, "😞": -1.5, "😒": -1.4, "🤮": -2.0,
}


def normalize_text(text: str) -> str:
    """Normalize text for tokenization while stripping punctuation."""
    if not isinstance(text, str):
        return ""
    cleaned = re.sub(r"[^a-z0-9\s']", " ", text.lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def classify_sentiment(text: str) -> Dict[str, Any]:
    """
    Classify text as 'Positive', 'Negative', or 'Neutral' with a bounded score.

    Uses a lightweight negation- and intensifier-aware lexicon scorer plus
    common emoji/emoticon cues so it runs deterministically offline in <1ms.
    """
    raw = "" if text is None else str(text).strip()
    if not raw:
        return {"label": "Neutral", "score": 0.0, "confidence": 0.0, "clean_text": ""}

    clean = normalize_text(raw)
    tokens = clean.split()
    total_score = 0.0
    hits = 0

    for idx, tok in enumerate(tokens):
        weight = POSITIVE_WORDS.get(tok, NEGATIVE_WORDS.get(tok, 0.0))
        if weight == 0.0:
            continue

        hits += 1
        # Check up to 2 preceding tokens for negation or intensification
        window = tokens[max(0, idx - 2):idx]
        if any(w in NEGATIONS for w in window):
            weight = -0.8 * weight
        for w in window:
            if w in INTENSIFIERS:
                weight *= INTENSIFIERS[w]

        total_score += weight

    raw_lower = raw.lower()
    for cue, cue_weight in EMOJI_SENTIMENT_CUES.items():
        if cue in raw_lower:
            total_score += cue_weight
            hits += 1

    # Squash raw score smoothly into [-1.0, 1.0]
    norm_score = float(total_score / (abs(total_score) + 2.0)) if total_score != 0.0 else 0.0
    norm_score = round(max(-1.0, min(1.0, norm_score)), 4)

    if norm_score >= 0.05:
        label = "Positive"
    elif norm_score <= -0.05:
        label = "Negative"
    else:
        label = "Neutral"

    confidence = round(min(1.0, abs(norm_score) + (0.15 if hits > 0 else 0.0)), 3)
    return {"label": label, "score": norm_score, "confidence": confidence, "clean_text": clean}


def load_env_key(key_name: str, env_path: str = ".env") -> Optional[str]:
    """
    Load an API key from environment variables or a local .env file.
    Returns None if missing, empty, or still set to a placeholder value.
    """
    env_val = os.getenv(key_name, "").strip()
    if env_val and not env_val.startswith("your_"):
        return env_val

    if os.path.exists(env_path):
        try:
            with open(env_path, "r", encoding="utf-8") as fh:
                for line in fh:
                    stripped = line.strip()
                    if not stripped or stripped.startswith("#") or "=" not in stripped:
                        continue
                    k, v = stripped.split("=", 1)
                    if k.strip() == key_name:
                        cleaned_val = v.strip().strip('"').strip("'")
                        if cleaned_val and not cleaned_val.startswith("your_"):
                            return cleaned_val
        except OSError:
            return None
    return None


def load_gemini_api_key(env_path: str = ".env") -> Optional[str]:
    """Load GEMINI_API_KEY from environment variables or a local .env file."""
    return load_env_key("GEMINI_API_KEY", env_path=env_path)


def classify_sentiment_gemini(
    text: str,
    api_key: Optional[str] = None,
    model: str = "gemini-2.5-flash",
    timeout: float = 6.0,
) -> Dict[str, Any]:
    """
    Classify text sentiment via Gemini REST API, falling back cleanly to the
    offline lexicon scorer if no key is configured or the request fails.
    """
    raw = "" if text is None else str(text).strip()
    if not raw:
        return {"label": "Neutral", "score": 0.0, "confidence": 0.0, "clean_text": "", "engine": "offline"}

    key = api_key or load_gemini_api_key()
    if not key:
        res = classify_sentiment(raw)
        res["engine"] = "offline"
        return res

    endpoint = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}"
    prompt = (
        "Classify the sentiment of this personal-finance / app feedback text as "
        'Positive, Negative, or Neutral. Reply ONLY with compact JSON: '
        '{"label":"Positive|Negative|Neutral","score":<float -1 to 1>,"confidence":<float 0 to 1>}.\n'
        f"Text: {raw}"
    )
    payload = json.dumps({
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.0, "maxOutputTokens": 80},
    }).encode("utf-8")

    req = urllib.request.Request(
        endpoint,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        text_out = body["candidates"][0]["content"]["parts"][0]["text"].strip()
        json_match = re.search(r"\{.*\}", text_out, re.DOTALL)
        parsed = json.loads(json_match.group(0) if json_match else text_out)

        label = str(parsed.get("label", "Neutral")).capitalize()
        if label not in {"Positive", "Negative", "Neutral"}:
            label = "Neutral"
        score = round(max(-1.0, min(1.0, float(parsed.get("score", 0.0)))), 4)
        conf = round(max(0.0, min(1.0, float(parsed.get("confidence", 0.75)))), 3)
        return {
            "label": label,
            "score": score,
            "confidence": conf,
            "clean_text": normalize_text(raw),
            "engine": "gemini",
        }
    except Exception:
        res = classify_sentiment(raw)
        res["engine"] = "offline-fallback"
        return res


def _get_sentiment_conn(db_path: str = DEFAULT_SENTIMENT_DB_PATH) -> sqlite3.Connection:
    """Open SQLite connection with WAL mode enabled for concurrent stream reads/writes."""
    os.makedirs(os.path.dirname(os.path.abspath(db_path)), exist_ok=True)
    conn = sqlite3.connect(db_path, timeout=10.0)
    conn.execute("PRAGMA journal_mode=WAL;")
    return conn


def init_sentiment_db(db_path: str = DEFAULT_SENTIMENT_DB_PATH) -> None:
    """Create sentiment_events table if it does not already exist."""
    sql = """
    CREATE TABLE IF NOT EXISTS sentiment_events (
        event_id TEXT PRIMARY KEY,
        created_at TEXT NOT NULL,
        source TEXT NOT NULL,
        raw_text TEXT NOT NULL,
        clean_text TEXT NOT NULL,
        sentiment TEXT NOT NULL,
        score REAL NOT NULL,
        confidence REAL NOT NULL
    );
    """
    conn = _get_sentiment_conn(db_path)
    try:
        with conn:
            conn.execute(sql)
    finally:
        conn.close()


def ingest_text_event(
    text: str,
    source: str = "Manual Entry",
    created_at: Optional[str] = None,
    db_path: Optional[str] = DEFAULT_SENTIMENT_DB_PATH,
    use_gemini: bool = False,
    event_id: Optional[str] = None,
    skip_duplicates: bool = False,
) -> Dict[str, Any]:
    """
    Clean, classify, and optionally persist a single incoming text event.
    When skip_duplicates=True and event_id already exists in SQLite, preserves
    the existing record and sets returned 'inserted' to False.
    Raises ValueError if text is empty after stripping.
    """
    raw = "" if text is None else str(text).strip()
    if not raw:
        raise ValueError("Incoming feedback text cannot be empty.")

    ts = created_at or datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    cls_res = classify_sentiment_gemini(raw) if use_gemini else classify_sentiment(raw)
    engine = cls_res.get("engine", "offline")
    eid = str(event_id).strip() if event_id else f"evt_{uuid.uuid4().hex[:12]}"
    record = {
        "event_id": eid,
        "created_at": ts,
        "source": str(source).strip() or "Unknown",
        "raw_text": raw,
        "clean_text": cls_res["clean_text"],
        "sentiment": cls_res["label"],
        "score": cls_res["score"],
        "confidence": cls_res["confidence"],
    }

    inserted = True
    if db_path:
        init_sentiment_db(db_path)
        conn = _get_sentiment_conn(db_path)
        try:
            with conn:
                if skip_duplicates:
                    cur = conn.execute(
                        """
                        INSERT OR IGNORE INTO sentiment_events
                        (event_id, created_at, source, raw_text, clean_text, sentiment, score, confidence)
                        VALUES (:event_id, :created_at, :source, :raw_text, :clean_text, :sentiment, :score, :confidence)
                        """,
                        record,
                    )
                    inserted = cur.rowcount == 1
                else:
                    conn.execute(
                        """
                        INSERT INTO sentiment_events
                        (event_id, created_at, source, raw_text, clean_text, sentiment, score, confidence)
                        VALUES (:event_id, :created_at, :source, :raw_text, :clean_text, :sentiment, :score, :confidence)
                        """,
                        record,
                    )
        finally:
            conn.close()

    record["engine"] = engine
    record["inserted"] = inserted
    return record


def generate_stream_batch(
    n_events: int = 1,
    seed: Optional[int] = None,
    db_path: Optional[str] = DEFAULT_SENTIMENT_DB_PATH,
    base_time: Optional[datetime.datetime] = None,
) -> pd.DataFrame:
    """Generate and optionally persist a small batch of simulated incoming text events."""
    rng = np.random.default_rng(seed)
    now = base_time or datetime.datetime.now(datetime.timezone.utc)
    rows: List[Dict[str, Any]] = []

    for i in range(max(0, n_events)):
        source, text = SAMPLE_FEEDBACK_POOL[int(rng.integers(0, len(SAMPLE_FEEDBACK_POOL)))]
        ts = (now + datetime.timedelta(seconds=i)).strftime("%Y-%m-%d %H:%M:%S")
        rows.append(ingest_text_event(text=text, source=source, created_at=ts, db_path=db_path))

    return pd.DataFrame(rows)


def load_sentiment_events(
    db_path: str = DEFAULT_SENTIMENT_DB_PATH,
    limit: int = 5000,
    source: Optional[str] = None,
) -> pd.DataFrame:
    """
    Load persisted sentiment events ordered chronologically descending.
    When `source` is provided (e.g. 'YouTube (YJ6MBae2ODE)'), returns only rows
    for that exact source so analysis is isolated from synthetic or other data.
    """
    cols = ["event_id", "created_at", "source", "raw_text", "clean_text", "sentiment", "score", "confidence"]
    if not os.path.exists(db_path):
        return pd.DataFrame(columns=cols)

    conn = _get_sentiment_conn(db_path)
    try:
        if source:
            query = "SELECT * FROM sentiment_events WHERE source = ? ORDER BY created_at DESC LIMIT ?"
            return pd.read_sql_query(query, conn, params=(str(source), int(limit)))
        query = "SELECT * FROM sentiment_events ORDER BY created_at DESC LIMIT ?"
        return pd.read_sql_query(query, conn, params=(int(limit),))
    except Exception:
        return pd.DataFrame(columns=cols)
    finally:
        conn.close()


def list_sentiment_sources(db_path: str = DEFAULT_SENTIMENT_DB_PATH) -> List[str]:
    """Return distinct persisted event sources sorted alphabetically."""
    if not os.path.exists(db_path):
        return []
    conn = _get_sentiment_conn(db_path)
    try:
        rows = conn.execute("SELECT DISTINCT source FROM sentiment_events ORDER BY source ASC").fetchall()
        return [str(r[0]) for r in rows if r and r[0]]
    except Exception:
        return []
    finally:
        conn.close()


def clear_sentiment_events(db_path: str = DEFAULT_SENTIMENT_DB_PATH) -> None:
    """Delete all stored sentiment events from SQLite."""
    if os.path.exists(db_path):
        conn = _get_sentiment_conn(db_path)
        try:
            with conn:
                conn.execute("DELETE FROM sentiment_events;")
        finally:
            conn.close()


def compute_sentiment_distribution(df: pd.DataFrame) -> Dict[str, Any]:
    """Compute live counts and percentage breakdown across Positive, Negative, Neutral."""
    labels = ["Positive", "Negative", "Neutral"]
    if df.empty or "sentiment" not in df.columns:
        return {
            "total_events": 0,
            "counts": {k: 0 for k in labels},
            "percentages": {k: 0.0 for k in labels},
            "avg_score": 0.0,
        }

    total = int(len(df))
    vc = df["sentiment"].value_counts().to_dict()
    counts = {k: int(vc.get(k, 0)) for k in labels}
    percentages = {k: round((counts[k] / total) * 100.0, 2) if total > 0 else 0.0 for k in labels}
    avg_score = round(float(pd.to_numeric(df["score"], errors="coerce").mean()), 4) if "score" in df.columns else 0.0

    return {
        "total_events": total,
        "counts": counts,
        "percentages": percentages,
        "avg_score": 0.0 if np.isnan(avg_score) else avg_score,
    }


def compute_sentiment_trends(df: pd.DataFrame, freq: str = "min") -> pd.DataFrame:
    """
    Aggregate sentiment counts and average score over chronological time buckets.

    Parameters
    ----------
    df : pd.DataFrame
        Sentiment events DataFrame with 'created_at' and 'sentiment'.
    freq : str, default='min'
        Pandas offset alias ('min' for minute, 'h' for hour, 'D' for day).
    """
    cols = ["time_bucket", "Positive", "Negative", "Neutral", "total", "avg_score"]
    if df.empty or "created_at" not in df.columns or "sentiment" not in df.columns:
        return pd.DataFrame(columns=cols)

    work = df.copy()
    work["_dt"] = pd.to_datetime(work["created_at"], errors="coerce")
    work = work.dropna(subset=["_dt"])
    if work.empty:
        return pd.DataFrame(columns=cols)

    work["time_bucket"] = work["_dt"].dt.floor(freq).dt.strftime("%Y-%m-%d %H:%M")
    pivot = work.groupby(["time_bucket", "sentiment"]).size().unstack(fill_value=0)
    for lbl in ["Positive", "Negative", "Neutral"]:
        if lbl not in pivot.columns:
            pivot[lbl] = 0

    pivot = pivot[["Positive", "Negative", "Neutral"]]
    pivot["total"] = pivot.sum(axis=1)

    if "score" in work.columns:
        work["score"] = pd.to_numeric(work["score"], errors="coerce").fillna(0.0)
        pivot["avg_score"] = work.groupby("time_bucket")["score"].mean().round(3)
    else:
        pivot["avg_score"] = 0.0

    return pivot.reset_index().sort_values("time_bucket").reset_index(drop=True)


def find_recurring_negative_feedback(
    df: pd.DataFrame,
    min_count: int = 2,
    top_n: int = 10,
) -> pd.DataFrame:
    """
    Identify recurring keywords/bigrams and themes in negative feedback entries.
    """
    cols = ["theme", "occurrences", "sources", "sample_feedback"]
    if df.empty or "sentiment" not in df.columns:
        return pd.DataFrame(columns=cols)

    neg = df[df["sentiment"] == "Negative"].copy()
    if neg.empty:
        return pd.DataFrame(columns=cols)

    phrase_counts: Counter[str] = Counter()
    phrase_sources: Dict[str, set] = {}
    phrase_sample: Dict[str, str] = {}

    for _, row in neg.iterrows():
        raw_text = str(row.get("raw_text", ""))
        clean = str(row.get("clean_text", "")) or normalize_text(raw_text)
        source = str(row.get("source", "Unknown"))
        tokens = [t for t in clean.split() if len(t) > 2 and t not in STOPWORDS]

        # Collect unique unigrams and bigrams per message to avoid double counting within one entry
        unigrams = set(tokens)
        bigrams = {f"{tokens[i]} {tokens[i + 1]}" for i in range(len(tokens) - 1)}
        candidates = unigrams | bigrams

        for phrase in candidates:
            phrase_counts[phrase] += 1
            phrase_sources.setdefault(phrase, set()).add(source)
            phrase_sample.setdefault(phrase, raw_text)

    records = [
        {
            "theme": phrase,
            "occurrences": int(cnt),
            "sources": ", ".join(sorted(phrase_sources[phrase])),
            "sample_feedback": phrase_sample[phrase],
        }
        for phrase, cnt in phrase_counts.most_common()
        if cnt >= min_count
    ]

    if not records:
        return pd.DataFrame(columns=cols)
    return pd.DataFrame(records[:top_n])


def extract_top_keywords(
    df: pd.DataFrame,
    top_n: int = 12,
    min_count: int = 1,
) -> pd.DataFrame:
    """
    Extract frequently mentioned keywords across all analyzed comments/events
    along with their share (%) and dominant sentiment polarity.
    """
    cols = ["keyword", "mentions", "share_pct", "dominant_sentiment"]
    if df.empty or "raw_text" not in df.columns:
        return pd.DataFrame(columns=cols)

    kw_counts: Counter[str] = Counter()
    kw_sentiments: Dict[str, Counter[str]] = {}
    total_docs = len(df)

    for _, row in df.iterrows():
        raw_text = str(row.get("raw_text", ""))
        clean = str(row.get("clean_text", "")) or normalize_text(raw_text)
        sentiment = str(row.get("sentiment", "Neutral"))
        tokens = {t for t in clean.split() if len(t) > 2 and t not in STOPWORDS and not t.isdigit()}
        for tok in tokens:
            kw_counts[tok] += 1
            kw_sentiments.setdefault(tok, Counter())[sentiment] += 1

    records = [
        {
            "keyword": kw,
            "mentions": int(cnt),
            "share_pct": round((cnt / total_docs) * 100.0, 1) if total_docs > 0 else 0.0,
            "dominant_sentiment": kw_sentiments[kw].most_common(1)[0][0],
        }
        for kw, cnt in kw_counts.most_common()
        if cnt >= min_count
    ]

    if not records:
        return pd.DataFrame(columns=cols)
    return pd.DataFrame(records[:top_n])


def _matching_comment_examples(
    df: pd.DataFrame,
    keyword: Optional[str] = None,
    sentiment: Optional[str] = None,
    limit: int = 2,
) -> List[str]:
    """Return up to `limit` short unique supporting comment snippets."""
    if df.empty or "raw_text" not in df.columns:
        return []
    sub = df
    if sentiment and "sentiment" in sub.columns:
        sub = sub[sub["sentiment"] == sentiment]
    if keyword:
        kw_lower = keyword.lower()
        sub = sub[sub["raw_text"].astype(str).str.lower().str.contains(re.escape(kw_lower), na=False)]
    examples: List[str] = []
    for txt in sub["raw_text"].dropna().astype(str):
        snippet = txt.strip()
        if snippet and snippet not in examples:
            examples.append(snippet[:180] + ("..." if len(snippet) > 180 else ""))
        if len(examples) >= limit:
            break
    return examples


def generate_sentiment_insights(
    df: pd.DataFrame,
    distribution: Dict[str, Any] | None = None,
    recurring_df: pd.DataFrame | None = None,
) -> List[Dict[str, Any]]:
    """
    Generate deterministic, data-backed observations, actionable recommendations,
    and supporting comment examples.
    Returns a list of dicts:
      {'severity': ..., 'observation': ..., 'recommendation': ..., 'examples': List[str]}.
    """
    if df.empty:
        return [{
            "severity": "info",
            "observation": "No comments or feedback events collected yet.",
            "recommendation": "Fetch YouTube comments, submit manual feedback, or run the simulated demo stream to begin analysis.",
            "examples": [],
        }]

    dist = distribution if distribution is not None else compute_sentiment_distribution(df)
    rec_df = recurring_df if recurring_df is not None else find_recurring_negative_feedback(df)
    total = dist["total_events"]
    neg_pct = dist["percentages"]["Negative"]
    pos_pct = dist["percentages"]["Positive"]

    insights: List[Dict[str, Any]] = []

    if neg_pct >= 40.0:
        insights.append({
            "severity": "warning",
            "observation": f"Elevated negative sentiment: {dist['counts']['Negative']}/{total} entries ({neg_pct:.1f}%) are Negative.",
            "recommendation": "Review the top recurring negative themes below and triage the highest-frequency user pain points first.",
            "examples": _matching_comment_examples(df, sentiment="Negative", limit=2),
        })
    else:
        insights.append({
            "severity": "success",
            "observation": f"Overall sentiment across {total} entries is {pos_pct:.1f}% Positive vs. {neg_pct:.1f}% Negative (avg score {dist['avg_score']:+.2f}).",
            "recommendation": "Continue monitoring incoming feedback trends for sudden shifts in negative volume.",
            "examples": _matching_comment_examples(df, sentiment="Positive", limit=2),
        })

    # Detect increasing negative sentiment trend chronologically (first half vs second half)
    if total >= 4 and "created_at" in df.columns and "sentiment" in df.columns:
        ordered = df.copy()
        ordered["_dt"] = pd.to_datetime(ordered["created_at"], errors="coerce")
        ordered = ordered.dropna(subset=["_dt"]).sort_values("_dt")
        if len(ordered) >= 4:
            mid = len(ordered) // 2
            earlier = ordered.iloc[:mid]
            recent = ordered.iloc[mid:]
            earlier_neg = (earlier["sentiment"] == "Negative").mean() * 100.0
            recent_neg = (recent["sentiment"] == "Negative").mean() * 100.0
            if recent_neg - earlier_neg >= 15.0 and (recent["sentiment"] == "Negative").sum() >= 2:
                insights.append({
                    "severity": "warning",
                    "observation": (
                        f"Increasing negative sentiment detected: negative share rose from "
                        f"{earlier_neg:.1f}% in earlier entries to {recent_neg:.1f}% in the most recent {len(recent)} entries."
                    ),
                    "recommendation": "Inspect the most recent negative comments immediately to identify newly introduced regressions or emerging complaints.",
                    "examples": _matching_comment_examples(recent, sentiment="Negative", limit=2),
                })

    if not rec_df.empty:
        top = rec_df.iloc[0]
        theme = str(top["theme"])
        occ = int(top["occurrences"])
        sources = str(top["sources"])

        matched_rec = None
        for kw, action in THEME_RECOMMENDATIONS.items():
            if kw in theme:
                matched_rec = action
                break
        if matched_rec is None:
            matched_rec = f"Investigate recent negative entries mentioning '{theme}' from [{sources}] to isolate root causes."

        insights.append({
            "severity": "warning",
            "observation": f"Frequently reported problem '{theme}' appeared in {occ} negative entries (sources: {sources}).",
            "recommendation": matched_rec,
            "examples": _matching_comment_examples(df, keyword=theme, sentiment="Negative", limit=2),
        })

    if "source" in df.columns and dist["counts"]["Negative"] > 0:
        neg_by_src = df[df["sentiment"] == "Negative"]["source"].value_counts()
        if not neg_by_src.empty:
            top_src = neg_by_src.index[0]
            top_src_cnt = int(neg_by_src.iloc[0])
            src_df = df[df["source"] == top_src]
            insights.append({
                "severity": "info",
                "observation": f"Channel concentration: '{top_src}' accounts for {top_src_cnt} negative entries.",
                "recommendation": f"Focus QA checks and community/user follow-up on '{top_src}'.",
                "examples": _matching_comment_examples(src_df, sentiment="Negative", limit=2),
            })

    return insights
