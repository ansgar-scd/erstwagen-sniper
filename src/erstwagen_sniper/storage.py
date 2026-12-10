"""SQLite persistence for seen mobile.de listing deduplication."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path


class SnipeStorage:
    """Lightweight local SQLite store for seen car listing IDs."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS seen_listings (
                    listing_id TEXT PRIMARY KEY,
                    first_seen_at TEXT NOT NULL,
                    decision TEXT NOT NULL,
                    title TEXT,
                    price_eur INTEGER,
                    url TEXT
                )
                """
            )

    def is_seen(self, listing_id: str) -> bool:
        row = self._conn.execute(
            "SELECT 1 FROM seen_listings WHERE listing_id = ?",
            (str(listing_id),),
        ).fetchone()
        return row is not None

    def mark_seen(
        self,
        listing_id: str,
        decision: str,
        title: str = "",
        price_eur: int | None = None,
        url: str = "",
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._conn:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO seen_listings
                    (listing_id, first_seen_at, decision, title, price_eur, url)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (str(listing_id), now, decision, title, price_eur, url),
            )

    def count_seen(self) -> int:
        row = self._conn.execute("SELECT COUNT(*) AS cnt FROM seen_listings").fetchone()
        return int(row["cnt"]) if row else 0

    def close(self) -> None:
        self._conn.close()
