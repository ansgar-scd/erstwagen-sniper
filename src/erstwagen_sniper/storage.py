"""JSON-backed persistence for seen mobile.de listing IDs (works in GitHub Actions & locally)."""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


class SnipeStorage:
    """Lightweight JSON store for seen car listing IDs."""

    def __init__(self, seen_path: str | Path) -> None:
        self.seen_path = Path(seen_path)
        self._data: dict[str, dict[str, Any]] = self._load()

    def _load(self) -> dict[str, dict[str, Any]]:
        if not self.seen_path.exists():
            return {}
        try:
            raw = json.loads(self.seen_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                return raw
            if isinstance(raw, list):
                return {str(lid): {"decision": "migrated"} for lid in raw}
        except Exception as exc:
            logger.warning("Could not read %s (%s) — starting fresh.", self.seen_path, exc)
        return {}

    def _save(self) -> None:
        self.seen_path.parent.mkdir(parents=True, exist_ok=True)
        self.seen_path.write_text(
            json.dumps(self._data, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    def is_seen(self, listing_id: str) -> bool:
        return str(listing_id) in self._data

    def mark_seen(
        self,
        listing_id: str,
        decision: str,
        title: str = "",
        price_eur: int | None = None,
        score: int | None = None,
        url: str = "",
    ) -> None:
        self._data[str(listing_id)] = {
            "first_seen_at": datetime.now(timezone.utc).isoformat(),
            "decision": decision,
            "title": title,
            "price_eur": price_eur,
            "score": score,
            "url": url,
        }
        self._save()

    def count_seen(self) -> int:
        return len(self._data)

    def close(self) -> None:
        return None


class SubscriberStore:
    """Thread-safe JSON store for Telegram chat_ids subscribed via /start."""

    def __init__(self, subscribers_path: str | Path) -> None:
        self.subscribers_path = Path(subscribers_path)
        self._lock = threading.Lock()
        self._data: dict[str, dict[str, Any]] = self._load()

    def _load(self) -> dict[str, dict[str, Any]]:
        if not self.subscribers_path.exists():
            return {}
        try:
            raw = json.loads(self.subscribers_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                return {str(k): v if isinstance(v, dict) else {} for k, v in raw.items()}
            if isinstance(raw, list):
                return {str(cid): {} for cid in raw}
        except Exception as exc:
            logger.warning("Could not read %s (%s) — starting empty.", self.subscribers_path, exc)
        return {}

    def _save(self) -> None:
        self.subscribers_path.parent.mkdir(parents=True, exist_ok=True)
        self.subscribers_path.write_text(
            json.dumps(self._data, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    def add_subscriber(self, chat_id: str | int, name: str = "") -> bool:
        """Register chat_id for automatic alerts. Returns True if newly added."""
        key = str(chat_id).strip()
        if not key:
            return False
        with self._lock:
            is_new = key not in self._data
            if is_new:
                self._data[key] = {
                    "subscribed_at": datetime.now(timezone.utc).isoformat(),
                    "name": name.strip(),
                }
                self._save()
            elif name.strip() and not self._data[key].get("name"):
                self._data[key]["name"] = name.strip()
                self._save()
            return is_new

    def remove_subscriber(self, chat_id: str | int) -> bool:
        """Unsubscribe chat_id. Returns True if it was subscribed."""
        key = str(chat_id).strip()
        with self._lock:
            if key in self._data:
                del self._data[key]
                self._save()
                return True
            return False

    def list_subscribers(self, default_chat_id: str = "") -> list[str]:
        """Return all subscribed chat_ids, always including default_chat_id if configured."""
        with self._lock:
            ids = list(self._data.keys())
        default = default_chat_id.strip()
        if default and default not in ids:
            ids.insert(0, default)
        return ids

    def count(self) -> int:
        with self._lock:
            return len(self._data)


class ChatHistoryStore:
    """Append-only, per-user SQLite database storing every user prompt and bot output."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS chat_messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    chat_id TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    user_prompt TEXT NOT NULL,
                    assistant_output TEXT NOT NULL,
                    has_photo INTEGER NOT NULL DEFAULT 0,
                    is_voice INTEGER NOT NULL DEFAULT 0
                )
                """
            )
            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_chat_messages_chat_id_id
                ON chat_messages (chat_id, id)
                """
            )

    def append_turn(
        self,
        chat_id: str | int,
        user_prompt: str,
        assistant_output: str,
        has_photo: bool = False,
        is_voice: bool = False,
    ) -> int:
        """Persist a completed prompt/output pair for a specific Telegram chat_id."""
        now = datetime.now(timezone.utc).isoformat()
        with self._lock, self._conn:
            cur = self._conn.execute(
                """
                INSERT INTO chat_messages
                    (chat_id, created_at, user_prompt, assistant_output, has_photo, is_voice)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    str(chat_id).strip(),
                    now,
                    user_prompt.strip(),
                    assistant_output.strip(),
                    1 if has_photo else 0,
                    1 if is_voice else 0,
                ),
            )
            return int(cur.lastrowid or 0)

    def get_recent_turns(self, chat_id: str | int, limit: int = 10) -> list[dict[str, str]]:
        """Return the most recent prompt/output turns for chat_id in chronological order."""
        if limit <= 0:
            return []
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT user_prompt, assistant_output, created_at
                FROM chat_messages
                WHERE chat_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (str(chat_id).strip(), int(limit)),
            ).fetchall()
        return [
            {
                "user": str(row["user_prompt"]),
                "assistant": str(row["assistant_output"]),
                "created_at": str(row["created_at"]),
            }
            for row in reversed(rows)
        ]

    def count_turns(self, chat_id: str | int | None = None) -> int:
        with self._lock:
            if chat_id is None:
                row = self._conn.execute("SELECT COUNT(*) AS cnt FROM chat_messages").fetchone()
            else:
                row = self._conn.execute(
                    "SELECT COUNT(*) AS cnt FROM chat_messages WHERE chat_id = ?",
                    (str(chat_id).strip(),),
                ).fetchone()
            return int(row["cnt"]) if row else 0

    def close(self) -> None:
        with self._lock:
            self._conn.close()
