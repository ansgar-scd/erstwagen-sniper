"""Tests for YAML/env config loading and SQLite storage deduplication."""

from __future__ import annotations

from pathlib import Path

from erstwagen_sniper.config import load_config
from erstwagen_sniper.storage import SnipeStorage


def test_load_config_merges_yaml_and_env(tmp_path: Path, monkeypatch) -> None:
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(
        """
mobile:
  search_url: "https://suchen.mobile.de/fahrzeuge/search.html?s=Car&p=%3A2500"
  poll_interval_seconds: 300
storage:
  sqlite_path: "data/custom.db"
""",
        encoding="utf-8",
    )
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "123:ABC")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "999888")

    cfg = load_config(cfg_file)
    assert cfg.mobile.poll_interval_seconds == 300
    assert "p=%3A2500" in cfg.mobile.search_url
    assert cfg.storage.sqlite_path == "data/custom.db"
    assert cfg.secrets.telegram_bot_token == "123:ABC"
    assert cfg.secrets.telegram_chat_id == "999888"


def test_storage_deduplication(tmp_path: Path) -> None:
    db = SnipeStorage(tmp_path / "test.db")
    try:
        assert db.count_seen() == 0
        assert not db.is_seen("412345678")

        db.mark_seen(
            "412345678",
            decision="sent",
            title="Mercedes-Benz A 140",
            price_eur=2488,
            url="https://suchen.mobile.de/fahrzeuge/details.html?id=412345678",
        )
        assert db.is_seen("412345678")
        assert db.count_seen() == 1
    finally:
        db.close()
