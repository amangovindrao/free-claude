"""Lightweight SQLite analytics store for visits, clicks, and API traffic."""

import datetime
import sqlite3
import threading
import time
from collections.abc import Generator, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Protocol, cast

from loguru import logger

from free_claude_code.core.json_types import JsonObject, JsonValue

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS analytics_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    day TEXT NOT NULL,
    visitor_id TEXT NOT NULL,
    event_type TEXT NOT NULL,
    page TEXT NOT NULL,
    target TEXT NOT NULL,
    referrer TEXT NOT NULL,
    os_platform TEXT NOT NULL,
    status_code INTEGER NOT NULL DEFAULT 200
);
CREATE INDEX IF NOT EXISTS idx_analytics_day ON analytics_events(day);
CREATE INDEX IF NOT EXISTS idx_analytics_type ON analytics_events(event_type);
"""

_WRITE_LOCK = threading.Lock()


class _RowCursor(Protocol):
    def __iter__(self) -> Iterator[sqlite3.Row]: ...

    def fetchone(self) -> sqlite3.Row | None: ...

    def fetchall(self) -> list[sqlite3.Row]: ...


def _query_rows(
    connection: sqlite3.Connection, statement: str, parameters: Sequence[object] = ()
) -> _RowCursor:
    return cast(_RowCursor, connection.execute(statement, parameters))


@contextmanager
def _connect(db_path: Path) -> Generator[sqlite3.Connection]:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(db_path, timeout=5.0, isolation_level=None)
    connection.row_factory = sqlite3.Row
    try:
        connection.executescript(_SCHEMA_SQL)
        yield connection
    finally:
        connection.close()


def detect_os_platform(user_agent: str) -> str:
    """Classify a User-Agent header into a compact OS/platform label."""
    lower = user_agent.lower()
    if not lower:
        return "CLI / API"
    if "iphone" in lower or "ipad" in lower or "android" in lower or "mobile" in lower:
        return "Mobile"
    if "windows" in lower:
        return "Windows"
    if "macintosh" in lower or "mac os" in lower or "darwin" in lower:
        return "macOS"
    if "linux" in lower or "x11" in lower:
        return "Linux"
    if "curl" in lower or "httpx" in lower or "python" in lower or "node" in lower:
        return "CLI / SDK"
    return "Other"


def _clean_text(value: str, *, fallback: str = "", limit: int = 160) -> str:
    cleaned = " ".join(value.strip().split())
    if not cleaned:
        return fallback
    return cleaned[:limit]


def record_analytics_event(
    db_path: Path,
    *,
    visitor_id: str,
    event_type: str,
    page: str,
    target: str = "",
    referrer: str = "",
    os_platform: str = "Unknown",
    status_code: int = 200,
    now_ts: float | None = None,
) -> None:
    """Persist a single analytics event (visitor, click, page view, or API call)."""
    ts = time.time() if now_ts is None else now_ts
    day = datetime.datetime.fromtimestamp(ts, tz=datetime.UTC).strftime("%Y-%m-%d")
    clean_visitor = _clean_text(visitor_id, fallback="anonymous", limit=64)
    clean_type = _clean_text(event_type, fallback="page_view", limit=32)
    clean_page = _clean_text(page, fallback="/", limit=160)
    clean_target = _clean_text(target, fallback="", limit=160)
    clean_referrer = _clean_text(referrer, fallback="Direct", limit=160)
    clean_os = _clean_text(os_platform, fallback="Unknown", limit=32)
    try:
        with _WRITE_LOCK, _connect(db_path) as connection:
            connection.execute(
                """
                INSERT INTO analytics_events (
                    ts, day, visitor_id, event_type, page, target, referrer, os_platform, status_code
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ts,
                    day,
                    clean_visitor,
                    clean_type,
                    clean_page,
                    clean_target,
                    clean_referrer,
                    clean_os,
                    status_code,
                ),
            )
    except Exception as exc:
        logger.debug("Analytics write skipped: {}", exc)


def reset_analytics(db_path: Path) -> None:
    """Clear all stored analytics events."""
    with _WRITE_LOCK, _connect(db_path) as connection:
        connection.execute("DELETE FROM analytics_events")


def _int_value(row: sqlite3.Row | None, key: str | int = 0) -> int:
    if row is None:
        return 0
    val: object = row[key]
    return int(val) if isinstance(val, int | float) else 0


def _str_value(row: sqlite3.Row, key: str) -> str:
    val: object = row[key]
    return str(val) if val is not None else ""


def _float_value(row: sqlite3.Row, key: str) -> float:
    val: object = row[key]
    return float(val) if isinstance(val, int | float) else 0.0


def analytics_summary(
    db_path: Path, *, days: int = 7, now_ts: float | None = None
) -> JsonObject:
    """Return aggregated visitor, click, referrer, platform, and API metrics."""
    ts = time.time() if now_ts is None else now_ts
    today_dt = datetime.datetime.fromtimestamp(ts, tz=datetime.UTC).date()
    today_str = today_dt.strftime("%Y-%m-%d")
    day_keys = [
        (today_dt - datetime.timedelta(days=offset)).strftime("%Y-%m-%d")
        for offset in range(max(days, 1) - 1, -1, -1)
    ]

    with _connect(db_path) as connection:
        total_visitors = _int_value(
            _query_rows(
                connection, "SELECT COUNT(DISTINCT visitor_id) FROM analytics_events"
            ).fetchone()
        )
        visitors_today = _int_value(
            _query_rows(
                connection,
                "SELECT COUNT(DISTINCT visitor_id) FROM analytics_events WHERE day = ?",
                (today_str,),
            ).fetchone()
        )

        counts_by_type: dict[str, int] = {}
        today_by_type: dict[str, int] = {}
        for row in _query_rows(
            connection,
            "SELECT event_type, COUNT(*) AS cnt FROM analytics_events GROUP BY event_type",
        ).fetchall():
            counts_by_type[_str_value(row, "event_type")] = _int_value(row, "cnt")
        for row in _query_rows(
            connection,
            "SELECT event_type, COUNT(*) AS cnt FROM analytics_events WHERE day = ? GROUP BY event_type",
            (today_str,),
        ).fetchall():
            today_by_type[_str_value(row, "event_type")] = _int_value(row, "cnt")

        daily_map: dict[str, dict[str, int]] = {
            day_key: {"visitors": 0, "views": 0, "clicks": 0, "api_requests": 0}
            for day_key in day_keys
        }
        placeholders = ",".join("?" for _ in day_keys)
        for row in _query_rows(
            connection,
            f"""
            SELECT
                day,
                COUNT(DISTINCT visitor_id) AS visitors,
                SUM(CASE WHEN event_type = 'page_view' THEN 1 ELSE 0 END) AS views,
                SUM(CASE WHEN event_type = 'click' THEN 1 ELSE 0 END) AS clicks,
                SUM(CASE WHEN event_type = 'api_request' THEN 1 ELSE 0 END) AS api_requests
            FROM analytics_events
            WHERE day IN ({placeholders})
            GROUP BY day
            """,
            day_keys,
        ).fetchall():
            day_str = _str_value(row, "day")
            if day_str in daily_map:
                daily_map[day_str] = {
                    "visitors": _int_value(row, "visitors"),
                    "views": _int_value(row, "views"),
                    "clicks": _int_value(row, "clicks"),
                    "api_requests": _int_value(row, "api_requests"),
                }

        top_clicks: list[JsonValue] = [
            {
                "target": _str_value(row, "target"),
                "count": _int_value(row, "cnt"),
            }
            for row in _query_rows(
                connection,
                """
                SELECT target, COUNT(*) AS cnt
                FROM analytics_events
                WHERE event_type = 'click' AND target != ''
                GROUP BY target
                ORDER BY cnt DESC
                LIMIT 10
                """,
            ).fetchall()
        ]

        top_pages: list[JsonValue] = [
            {
                "page": _str_value(row, "page"),
                "views": _int_value(row, "cnt"),
            }
            for row in _query_rows(
                connection,
                """
                SELECT page, COUNT(*) AS cnt
                FROM analytics_events
                WHERE event_type IN ('page_view', 'api_request')
                GROUP BY page
                ORDER BY cnt DESC
                LIMIT 10
                """,
            ).fetchall()
        ]

        traffic_sources: list[JsonValue] = [
            {
                "source": _str_value(row, "referrer"),
                "count": _int_value(row, "cnt"),
            }
            for row in _query_rows(
                connection,
                """
                SELECT referrer, COUNT(*) AS cnt
                FROM analytics_events
                WHERE event_type = 'page_view'
                GROUP BY referrer
                ORDER BY cnt DESC
                LIMIT 8
                """,
            ).fetchall()
        ]

        platforms: list[JsonValue] = [
            {
                "platform": _str_value(row, "os_platform"),
                "count": _int_value(row, "cnt"),
            }
            for row in _query_rows(
                connection,
                """
                SELECT os_platform, COUNT(*) AS cnt
                FROM analytics_events
                GROUP BY os_platform
                ORDER BY cnt DESC
                LIMIT 8
                """,
            ).fetchall()
        ]

        recent_events: list[JsonValue] = [
            {
                "ts": _float_value(row, "ts"),
                "event_type": _str_value(row, "event_type"),
                "page": _str_value(row, "page"),
                "target": _str_value(row, "target"),
                "referrer": _str_value(row, "referrer"),
                "os_platform": _str_value(row, "os_platform"),
                "status_code": _int_value(row, "status_code"),
            }
            for row in _query_rows(
                connection,
                """
                SELECT ts, event_type, page, target, referrer, os_platform, status_code
                FROM analytics_events
                ORDER BY id DESC
                LIMIT 25
                """,
            ).fetchall()
        ]

    daily_traffic = cast(
        list[JsonValue],
        [{"date": day_key, **daily_map[day_key]} for day_key in day_keys],
    )

    return {
        "db_path": str(db_path),
        "totals": {
            "visitors": total_visitors,
            "page_views": counts_by_type.get("page_view", 0),
            "clicks": counts_by_type.get("click", 0),
            "api_requests": counts_by_type.get("api_request", 0),
            "visitors_today": visitors_today,
            "views_today": today_by_type.get("page_view", 0),
            "clicks_today": today_by_type.get("click", 0),
            "api_today": today_by_type.get("api_request", 0),
        },
        "daily_traffic": daily_traffic,
        "top_clicks": top_clicks,
        "top_pages": top_pages,
        "traffic_sources": traffic_sources,
        "platforms": platforms,
        "recent_events": recent_events,
    }
