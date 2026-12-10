"""Tests for polling pipeline deduplication, seeding, and Telegram message formatting."""

from __future__ import annotations

from pathlib import Path

from erstwagen_sniper.config import AppConfig
from erstwagen_sniper.main import ErstwagenPipeline
from erstwagen_sniper.models import CarListing
from erstwagen_sniper.storage import SnipeStorage
from erstwagen_sniper.telegram_bot import (
    TelegramCommandListener,
    TelegramNotifier,
    format_waskannstdu_message,
)


class _FakeMobileClient:
    def __init__(self, listings: list[CarListing]) -> None:
        self._listings = listings

    def fetch_newest_listings(self) -> list[CarListing]:
        return list(self._listings)


class _FakeNotifier:
    def __init__(self) -> None:
        self.sent: list[CarListing] = []

    def send_alert(self, car: CarListing) -> bool:
        self.sent.append(car)
        return True


def _sample_car(listing_id: str, title: str = "VW Polo 1.4 Automatik") -> CarListing:
    return CarListing(
        listing_id=listing_id,
        title=title,
        sub_title="TÜV neu, Scheckheft",
        price="2.350 €",
        price_eur=2350,
        mileage="128.000 km",
        first_registration="04/2005",
        power="55 kW (75 PS)",
        fuel="Benzin",
        transmission="Automatik",
        hu="04/2028",
        location="50181 Bedburg",
        seller_type="Händler",
        dealer_name="Autohaus Muster",
        dealer_rating="4,7★ (42)",
        url=f"https://suchen.mobile.de/fahrzeuge/details.html?id={listing_id}",
        photo_url="https://img.classistatic.de/api/v1/mo-prod/images/aa/test?rule=mo-1024.jpg",
    )


def test_pipeline_alerts_only_new_listings_once(tmp_path: Path) -> None:
    storage = SnipeStorage(tmp_path / "snipe.db")
    notifier = _FakeNotifier()
    cars = [_sample_car("1002", "Newest Car"), _sample_car("1001", "Older Car")]
    pipeline = ErstwagenPipeline(
        config=AppConfig(),
        mobile=_FakeMobileClient(cars),  # type: ignore[arg-type]
        storage=storage,
        notifier=notifier,  # type: ignore[arg-type]
    )

    try:
        stats1 = pipeline.run_cycle()
        assert stats1.fetched == 2
        assert stats1.alerted == 2
        assert stats1.skipped_seen == 0
        # Oldest sent first so newest lands at bottom of Telegram chat
        assert [c.listing_id for c in notifier.sent] == ["1001", "1002"]

        stats2 = pipeline.run_cycle()
        assert stats2.fetched == 2
        assert stats2.alerted == 0
        assert stats2.skipped_seen == 2
        assert len(notifier.sent) == 2
    finally:
        storage.close()


def test_pipeline_seed_only_marks_seen_without_alerting(tmp_path: Path) -> None:
    storage = SnipeStorage(tmp_path / "snipe.db")
    notifier = _FakeNotifier()
    cars = [_sample_car("2001"), _sample_car("2002")]
    pipeline = ErstwagenPipeline(
        config=AppConfig(),
        mobile=_FakeMobileClient(cars),  # type: ignore[arg-type]
        storage=storage,
        notifier=notifier,  # type: ignore[arg-type]
        seed_only=True,
    )

    try:
        stats = pipeline.run_cycle()
        assert stats.seeded == 2
        assert stats.alerted == 0
        assert len(notifier.sent) == 0
        assert storage.is_seen("2001")
        assert storage.is_seen("2002")
    finally:
        storage.close()


def test_telegram_caption_contains_key_details() -> None:
    notifier = TelegramNotifier(bot_token="token", chat_id="chat")
    car = _sample_car("3001", "Opel Corsa <Automatik> & Klima")
    caption = notifier.format_caption(car)

    assert "NEUES AUTO AUF MOBILE.DE" in caption
    assert "Opel Corsa &lt;Automatik&gt; &amp; Klima" in caption
    assert "2.350 €" in caption
    assert "128.000 km" in caption
    assert "EZ 04/2005" in caption
    assert "HU: 04/2028" in caption
    assert "50181 Bedburg" in caption
    assert "https://suchen.mobile.de/fahrzeuge/details.html?id=3001" in caption
    assert len(caption) <= 1020


def test_waskannstdu_command_handler() -> None:
    sent_texts: list[tuple[str, str | int | None]] = []

    class _DummyNotifier(TelegramNotifier):
        def send_text(self, text: str, chat_id: str | int | None = None) -> bool:
            sent_texts.append((text, chat_id))
            return True

    notifier = _DummyNotifier(bot_token="tok", chat_id="123")
    listener = TelegramCommandListener(notifier=notifier, poll_interval_seconds=300)

    assert not listener.handle_update({"message": {"text": "/start", "chat": {"id": 42}}})
    assert listener.handle_update(
        {"message": {"text": "/waskannstdu@mein_erstwagen_sniper_bot", "chat": {"id": 42}}}
    )
    assert len(sent_texts) == 1
    reply_text, target_chat = sent_texts[0]
    assert target_chat == 42
    assert reply_text == format_waskannstdu_message(300)
    assert "alle 5 Minuten" in reply_text
    assert "bis 2.500 €" in reply_text
    assert "bis 160.000 km" in reply_text
    assert "Bedburg" in reply_text
