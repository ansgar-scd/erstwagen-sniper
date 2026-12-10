"""JSON-backed persistence for seen mobile.de listing IDs (works in GitHub Actions & locally)."""

from __future__ import annotations

import json
import logging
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
