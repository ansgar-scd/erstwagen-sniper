"""Tests for YAML/env config loading and JSON storage deduplication."""

from __future__ import annotations

from pathlib import Path

from erstwagen_sniper.config import load_config
from erstwagen_sniper.storage import ChatHistoryStore, SnipeStorage


def test_load_config_merges_yaml_and_env(tmp_path: Path, monkeypatch) -> None:
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(
        """
gmail:
  sender_filter: "mobile.de"
  poll_interval_seconds: 300
storage:
  seen_path: "data/custom_seen.json"
""",
        encoding="utf-8",
    )
    monkeypatch.setenv("GMAIL_ADDRESS", "user@gmail.com")
    monkeypatch.setenv("GMAIL_APP_PASSWORD", "abcd efgh ijkl mnop")
    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-test")
    monkeypatch.setenv("TAVILY_API_KEY", "tvly-test")
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "123:ABC")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "999888")

    cfg = load_config(cfg_file)
    assert cfg.gmail.poll_interval_seconds == 300
    assert cfg.storage.seen_path == "data/custom_seen.json"
    assert cfg.secrets.gmail_address == "user@gmail.com"
    assert cfg.secrets.nvidia_api_key == "nvapi-test"
    assert cfg.secrets.tavily_api_key == "tvly-test"
    assert cfg.secrets.telegram_bot_token == "123:ABC"
    assert cfg.secrets.telegram_chat_id == "999888"


def test_storage_deduplication_persists_to_json(tmp_path: Path) -> None:
    seen_file = tmp_path / "seen.json"
    db = SnipeStorage(seen_file)
    assert db.count_seen() == 0
    assert not db.is_seen("412345678")

    db.mark_seen(
        "412345678",
        decision="sent",
        title="Mercedes-Benz A 140",
        price_eur=2488,
        score=7,
        url="https://suchen.mobile.de/fahrzeuge/details.html?id=412345678",
    )
    assert db.is_seen("412345678")
    assert db.count_seen() == 1

    # Reload from disk
    db2 = SnipeStorage(seen_file)
    assert db2.is_seen("412345678")
    assert db2.count_seen() == 1


def test_chat_history_store_is_per_user_and_persistent(tmp_path: Path) -> None:
    db_path = tmp_path / "chat_history.db"
    store = ChatHistoryStore(db_path)
    try:
        store.append_turn("111", "Hallo", "Hi!")
        store.append_turn("111", "VW Polo gut?", "Ja, sehr solide.", is_voice=True)
        store.append_turn("222", "BMW 3er?", "Eher teuer im Unterhalt.")

        assert store.count_turns() == 3
        assert store.count_turns("111") == 2
        assert store.count_turns("222") == 1

        turns_111 = store.get_recent_turns("111", limit=10)
        assert [t["user"] for t in turns_111] == ["Hallo", "VW Polo gut?"]
        assert [t["assistant"] for t in turns_111] == ["Hi!", "Ja, sehr solide."]
    finally:
        store.close()

    # Re-open DB to verify persistence across restarts
    reopened = ChatHistoryStore(db_path)
    try:
        assert reopened.count_turns("111") == 2
        assert reopened.get_recent_turns("222", limit=5)[0]["user"] == "BMW 3er?"
    finally:
        reopened.close()
