"""JSON-backed persistence for seen mobile.de listing IDs (works in GitHub Actions & locally)."""

from __future__ import annotations

import json
import logging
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
