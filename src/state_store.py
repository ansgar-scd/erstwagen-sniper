from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)


class StateStore:
    """Persistenter Duplikatschutz für bereits geprüfte mobile.de Inserate (JSON im Repo)."""

    def __init__(self, file_path: str | Path, retention_days: int = 90) -> None:
        self.path = Path(file_path)
        self.retention_days = retention_days
        self._data: dict[str, Any] = {"version": 1, "listings": {}}
        self._dirty = False
        self.load()

    def load(self) -> None:
        if not self.path.is_file():
            self._data = {"version": 1, "listings": {}}
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and isinstance(raw.get("listings"), dict):
                self._data = raw
            else:
                logger.warning("Unerwartetes Format in %s — starte mit leerem Zustand.", self.path)
                self._data = {"version": 1, "listings": {}}
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Konnte %s nicht lesen (%s) — starte mit leerem Zustand.", self.path, exc)
            self._data = {"version": 1, "listings": {}}

    def is_seen(self, listing_id: str) -> bool:
        return str(listing_id) in self._data["listings"]

    def mark_seen(
        self,
        listing_id: str,
        status: str,
        title: str = "",
        score: Optional[float] = None,
        reason: str = "",
    ) -> None:
        entry: dict[str, Any] = {
            "seen_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "status": status,
            "title": title[:120],
        }
        if score is not None:
            entry["score"] = round(float(score), 2)
        if reason:
            entry["reason"] = reason[:200]
        self._data["listings"][str(listing_id)] = entry
        self._dirty = True

    def prune_old_entries(self) -> int:
        if self.retention_days <= 0:
            return 0
        cutoff = datetime.now(timezone.utc) - timedelta(days=self.retention_days)
        listings = self._data["listings"]
        to_delete: list[str] = []
        for lid, info in listings.items():
            seen_at_str = info.get("seen_at") if isinstance(info, dict) else None
            if not seen_at_str:
                continue
            try:
                dt = datetime.fromisoformat(seen_at_str.replace("Z", "+00:00"))
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                if dt < cutoff:
                    to_delete.append(lid)
            except ValueError:
                continue
        for lid in to_delete:
            del listings[lid]
        if to_delete:
            self._dirty = True
            logger.info("%d veraltete Einträge (>%d Tage) bereinigt.", len(to_delete), self.retention_days)
        return len(to_delete)

    def save(self) -> bool:
        """Speichert die JSON-Datei atomar. Gibt True zurück, wenn Änderungen geschrieben wurden."""
        self.prune_old_entries()
        if not self._dirty and self.path.is_file():
            return False
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.path.with_suffix(".tmp")
        tmp_path.write_text(
            json.dumps(self._data, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        tmp_path.replace(self.path)
        self._dirty = False
        return True

    def count(self) -> int:
        return len(self._data["listings"])
