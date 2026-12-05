from datetime import datetime, timedelta, timezone

from src.state_store import StateStore


def test_state_store_persistence_and_pruning(tmp_path):
    state_file = tmp_path / "seen_listings.json"
    store = StateStore(state_file, retention_days=30)

    assert not store.is_seen("1001")
    store.mark_seen("1001", status="alert_sent", title="Mazda 3", score=9.1)
    assert store.is_seen("1001")
    assert store.save() is True

    # Neu laden
    reloaded = StateStore(state_file, retention_days=30)
    assert reloaded.is_seen("1001")
    assert reloaded.count() == 1

    # Veralteten Eintrag simulieren & bereinigen
    old_ts = (datetime.now(timezone.utc) - timedelta(days=45)).isoformat(timespec="seconds")
    reloaded._data["listings"]["9999"] = {"seen_at": old_ts, "status": "ai_rejected", "title": "Alt"}
    reloaded._dirty = True
    reloaded.save()

    reloaded2 = StateStore(state_file, retention_days=30)
    assert reloaded2.is_seen("1001")
    assert not reloaded2.is_seen("9999")
