"""Tests for Gmail -> Tavily -> NVIDIA Nemotron 3.5 -> Telegram pipeline and /waskannstdu."""

from __future__ import annotations

from pathlib import Path

from erstwagen_sniper.ai_analyzer import extract_json_object
from erstwagen_sniper.config import AppConfig
from erstwagen_sniper.groq_transcriber import normalize_audio_filename
from erstwagen_sniper.main import ErstwagenPipeline
from erstwagen_sniper.models import CarEvaluation, CarListing, TavilyResearchResult
from erstwagen_sniper.storage import ChatHistoryStore, SnipeStorage, SubscriberStore
from erstwagen_sniper.tavily_client import should_research_question
from erstwagen_sniper.telegram_bot import (
    TelegramCommandListener,
    TelegramNotifier,
    format_waskannstdu_message,
)


class _FakeGmailFetcher:
    def __init__(self, listings: list[CarListing]) -> None:
        self._listings = listings

    def fetch_listings(self) -> list[CarListing]:
        return list(self._listings)


class _FakeResearcher:
    def research_car(self, car: CarListing) -> TavilyResearchResult:
        return TavilyResearchResult(
            defects_and_reliability="Bekannt für Rost an Radläufen; Automatik robust bei Ölwechsel.",
            market_price_and_tips="Marktpreis liegt bei 2.200–2.800 €.",
        )


class _FakeAnalyzer:
    def evaluate_car(self, car: CarListing, research: TavilyResearchResult) -> CarEvaluation:
        return CarEvaluation(
            identified_vehicle=car.title,
            overall_score=8,
            verdict_badge="TOP-DEAL",
            worth_it_summary="Sehr faires Preis-Leistungs-Verhältnis mit langer HU.",
            known_defects="Auf Rost an Schwellern und sauberes Schalten der Automatik achten.",
            watch_out_for="Kaltstart-Probefahrt und letzten Automatikölwechsel prüfen.",
            seriousness_check="Händlerangebot mit plausiblen Eckdaten, keine Red Flags.",
        )


class _FakeNotifier:
    def __init__(self) -> None:
        self.sent: list[tuple[CarListing, CarEvaluation, list[str] | None]] = []

    def send_alert(
        self,
        car: CarListing,
        evaluation: CarEvaluation,
        chat_ids: list[str] | None = None,
    ) -> bool:
        self.sent.append((car, evaluation, chat_ids))
        return True


def _sample_car(listing_id: str, title: str = "VW Polo 1.4 Automatik") -> CarListing:
    return CarListing(
        listing_id=listing_id,
        url=f"https://suchen.mobile.de/fahrzeuge/details.html?id={listing_id}",
        title=title,
        price_eur=2350,
        mileage_km=128000,
        first_registration="04/2005",
        registration_year=2005,
        power_ps=75,
        fuel="Benzin",
        transmission="Automatik",
        hu_until="04/2028",
        location="50181 Bedburg",
        seller_type="Händler",
        image_urls=["https://img.classistatic.de/api/v1/mo-prod/images/aa/test?rule=mo-1024.jpg"],
    )


def test_pipeline_evaluates_and_alerts_every_new_car_once(tmp_path: Path) -> None:
    storage = SnipeStorage(tmp_path / "seen.json")
    notifier = _FakeNotifier()
    cars = [_sample_car("1002", "Newest Car"), _sample_car("1001", "Older Car")]
    pipeline = ErstwagenPipeline(
        config=AppConfig(),
        gmail=_FakeGmailFetcher(cars),  # type: ignore[arg-type]
        storage=storage,
        researcher=_FakeResearcher(),  # type: ignore[arg-type]
        analyzer=_FakeAnalyzer(),  # type: ignore[arg-type]
        notifier=notifier,  # type: ignore[arg-type]
    )

    stats1 = pipeline.run_cycle()
    assert stats1.fetched == 2
    assert stats1.alerted == 2
    assert stats1.skipped_seen == 0
    assert [c.listing_id for c, _, _ in notifier.sent] == ["1001", "1002"]

    stats2 = pipeline.run_cycle()
    assert stats2.fetched == 2
    assert stats2.alerted == 0
    assert stats2.skipped_seen == 2


def test_extract_json_object_handles_fenced_json() -> None:
    raw = '```json\n{"overall_score": 8, "verdict_badge": "TOP-DEAL"}\n```'
    parsed = extract_json_object(raw)
    assert parsed["overall_score"] == 8
    assert parsed["verdict_badge"] == "TOP-DEAL"


def test_telegram_alert_message_contains_all_evaluation_sections() -> None:
    notifier = TelegramNotifier(bot_token="token", chat_id="chat")
    car = _sample_car("3001", "Opel Corsa <Automatik> & Klima")
    ev = _FakeAnalyzer().evaluate_car(car, TavilyResearchResult())
    msg = notifier.format_alert_message(car, ev)

    assert "TOP-DEAL (8/10)" in msg
    assert "Opel Corsa &lt;Automatik&gt; &amp; Klima" in msg
    assert "2.350 €" in msg
    assert "128.000 km" in msg
    assert "Lohnt sich das?" in msg
    assert "Mögliche Mängel" in msg
    assert "Worauf achten?" in msg
    assert "Seriositäts-Check:" in msg
    assert "https://suchen.mobile.de/fahrzeuge/details.html?id=3001" in msg


def test_waskannstdu_command_handler() -> None:
    sent_texts: list[tuple[str, str | int | None, str | None]] = []

    class _DummyNotifier(TelegramNotifier):
        def send_text(
            self,
            text: str,
            chat_id: str | int | None = None,
            parse_mode: str | None = "HTML",
        ) -> bool:
            sent_texts.append((text, chat_id, parse_mode))
            return True

    notifier = _DummyNotifier(bot_token="tok", chat_id="123")
    listener = TelegramCommandListener(notifier=notifier, poll_interval_seconds=300)

    assert not listener.handle_update({"message": {"text": "/unknown", "chat": {"id": 42}}})
    assert listener.handle_update(
        {"message": {"text": "/waskannstdu@mein_erstwagen_sniper_bot", "chat": {"id": 42}}}
    )
    assert len(sent_texts) == 1
    reply_text, target_chat, _ = sent_texts[0]
    assert target_chat == 42
    assert reply_text == format_waskannstdu_message(300)
    assert reply_text.startswith(
        "Ich checke alle 5 Minuten automatisch mobile.de nach den folgenden Kriterien."
    )
    assert "Seriosität" in reply_text
    assert "bis 2.500 €" in reply_text
    assert "Foto" in reply_text


def test_ai_chat_text_and_photo_routing() -> None:
    sent_texts: list[tuple[str, str | int | None, str | None]] = []
    calls: list[tuple[str, list[str]]] = []

    class _DummyNotifier(TelegramNotifier):
        def send_typing(self, chat_id: str | int) -> None:
            return None

        def download_photo_as_data_url(self, file_id: str) -> str | None:
            return f"data:image/jpeg;base64,FAKE_{file_id}"

        def send_text(
            self,
            text: str,
            chat_id: str | int | None = None,
            parse_mode: str | None = "HTML",
        ) -> bool:
            sent_texts.append((text, chat_id, parse_mode))
            return True

    class _DummyChatAnalyzer:
        def answer_user_question(
            self,
            user_text: str,
            image_data_urls: list[str] | None = None,
            history: list[dict[str, str]] | None = None,
            web_context: str = "",
        ) -> str:
            urls = list(image_data_urls or [])
            calls.append((user_text, urls))
            return f"KI-Antwort ({len(urls)} Fotos) zu: {user_text or 'Foto'}"

    notifier = _DummyNotifier(bot_token="tok", chat_id="123")
    listener = TelegramCommandListener(
        notifier=notifier,
        poll_interval_seconds=300,
        analyzer=_DummyChatAnalyzer(),
    )

    # Text-only question
    assert listener.handle_update(
        {"update_id": 1, "message": {"text": "Ist ein VW Polo 1.4 Automatik gut?", "chat": {"id": 99}}}
    )
    assert calls[-1] == ("Ist ein VW Polo 1.4 Automatik gut?", [])
    assert sent_texts[-1] == ("KI-Antwort (0 Fotos) zu: Ist ein VW Polo 1.4 Automatik gut?", 99, None)

    # Single photo + caption question
    assert listener.handle_update(
        {
            "update_id": 2,
            "message": {
                "caption": "Sieht der Rost schlimm aus?",
                "photo": [{"file_id": "small_1"}, {"file_id": "large_2"}],
                "chat": {"id": 99},
            },
        }
    )
    assert calls[-1] == ("Sieht der Rost schlimm aus?", ["data:image/jpeg;base64,FAKE_large_2"])
    assert sent_texts[-1] == ("KI-Antwort (1 Fotos) zu: Sieht der Rost schlimm aus?", 99, None)

    # Multi-photo album (media_group_id) -> must batch into ONE AI call and ONE Telegram reply
    prev_sent_count = len(sent_texts)
    for idx in range(4):
        msg: dict[str, object] = {
            "media_group_id": "album_999",
            "photo": [{"file_id": f"album_photo_{idx}"}],
            "chat": {"id": 99},
        }
        if idx == 0:
            msg["caption"] = "Lohnt sich dieser Golf?"
        assert listener.handle_update({"update_id": 10 + idx, "message": msg})

    assert len(sent_texts) == prev_sent_count  # Still buffered, no spam!
    assert listener.flush_media_groups(force=True) == 1
    assert len(sent_texts) == prev_sent_count + 1
    assert calls[-1] == (
        "Lohnt sich dieser Golf?",
        [
            "data:image/jpeg;base64,FAKE_album_photo_0",
            "data:image/jpeg;base64,FAKE_album_photo_1",
            "data:image/jpeg;base64,FAKE_album_photo_2",
            "data:image/jpeg;base64,FAKE_album_photo_3",
        ],
    )
    assert sent_texts[-1] == ("KI-Antwort (4 Fotos) zu: Lohnt sich dieser Golf?", 99, None)


def test_start_auto_subscribes_and_broadcasts_alerts_to_all_subscribers(tmp_path: Path) -> None:
    sent_texts: list[tuple[str, str | int | None, str | None]] = []

    class _DummyNotifier(TelegramNotifier):
        def send_text(
            self,
            text: str,
            chat_id: str | int | None = None,
            parse_mode: str | None = "HTML",
        ) -> bool:
            sent_texts.append((text, chat_id, parse_mode))
            return True

    subs = SubscriberStore(tmp_path / "subscribers.json")
    notifier = _DummyNotifier(bot_token="tok", chat_id="100")
    listener = TelegramCommandListener(
        notifier=notifier,
        poll_interval_seconds=300,
        subscriber_store=subs,
    )

    # New user sends /start -> auto-enrolled
    assert listener.handle_update(
        {
            "update_id": 100,
            "message": {
                "text": "/start",
                "chat": {"id": 555},
                "from": {"first_name": "Max", "username": "maxmuster"},
            },
        }
    )
    assert "555" in subs.list_subscribers(default_chat_id="100")
    assert "100" in subs.list_subscribers(default_chat_id="100")
    assert "automatisch für alle neuen Auto-Alerts" in sent_texts[-1][0]

    # Pipeline broadcasts to both default owner + newly subscribed /start user
    storage = SnipeStorage(tmp_path / "seen.json")
    fake_notifier = _FakeNotifier()
    cfg = AppConfig()
    cfg.secrets.telegram_chat_id = "100"
    pipeline = ErstwagenPipeline(
        config=cfg,
        gmail=_FakeGmailFetcher([_sample_car("8001")]),  # type: ignore[arg-type]
        storage=storage,
        researcher=_FakeResearcher(),  # type: ignore[arg-type]
        analyzer=_FakeAnalyzer(),  # type: ignore[arg-type]
        notifier=fake_notifier,  # type: ignore[arg-type]
        subscriber_store=subs,
    )
    stats = pipeline.run_cycle()
    assert stats.alerted == 1
    assert set(fake_notifier.sent[0][2] or []) == {"100", "555"}

    # User sends /stop -> unsubscribed
    assert listener.handle_update(
        {"update_id": 101, "message": {"text": "/stop", "chat": {"id": 555}}}
    )
    assert "555" not in subs.list_subscribers(default_chat_id="100")


def test_voice_message_transcribes_with_groq_and_runs_tavily_nvidia_pipeline() -> None:
    sent_texts: list[tuple[str, str | int | None, str | None]] = []
    ai_calls: list[tuple[str, str]] = []

    class _DummyNotifier(TelegramNotifier):
        def send_typing(self, chat_id: str | int) -> None:
            return None

        def download_file_bytes(
            self,
            file_id: str,
            default_filename: str = "file.bin",
            default_mime: str = "application/octet-stream",
        ) -> tuple[bytes, str, str] | None:
            assert file_id == "voice_file_123"
            return b"OggS-fake-audio-bytes", "voice.ogg", "audio/ogg"

        def send_text(
            self,
            text: str,
            chat_id: str | int | None = None,
            parse_mode: str | None = "HTML",
        ) -> bool:
            sent_texts.append((text, chat_id, parse_mode))
            return True

    class _DummyTranscriber:
        def is_configured(self) -> bool:
            return True

        def transcribe_audio(
            self,
            audio_bytes: bytes,
            filename: str = "voice.ogg",
            mime_type: str = "audio/ogg",
        ) -> str:
            assert audio_bytes == b"OggS-fake-audio-bytes"
            return "Lohnt sich ein Toyota Yaris Automatik für 2400 Euro?"

    class _DummyQuestionResearcher:
        def research_question(self, user_text: str) -> str:
            return f"Tavily-Info für: {user_text}"

    class _DummyChatAnalyzer:
        def answer_user_question(
            self,
            user_text: str,
            image_data_urls: list[str] | None = None,
            history: list[dict[str, str]] | None = None,
            web_context: str = "",
        ) -> str:
            ai_calls.append((user_text, web_context))
            return "Ja, der Toyota Yaris Automatik ist sehr zuverlässig!"

    notifier = _DummyNotifier(bot_token="tok", chat_id="77")
    listener = TelegramCommandListener(
        notifier=notifier,
        poll_interval_seconds=300,
        analyzer=_DummyChatAnalyzer(),
        transcriber=_DummyTranscriber(),
        researcher=_DummyQuestionResearcher(),
    )

    assert listener.handle_update(
        {
            "update_id": 200,
            "message": {
                "voice": {"file_id": "voice_file_123", "mime_type": "audio/ogg", "duration": 4},
                "chat": {"id": 77},
            },
        }
    )
    assert ai_calls == [
        (
            "Lohnt sich ein Toyota Yaris Automatik für 2400 Euro?",
            "Tavily-Info für: Lohnt sich ein Toyota Yaris Automatik für 2400 Euro?",
        )
    ]
    assert sent_texts[-1] == ("Ja, der Toyota Yaris Automatik ist sehr zuverlässig!", 77, None)
    assert normalize_audio_filename("file_7.oga", "audio/ogg") == ("file_7.ogg", "audio/ogg")
    assert normalize_audio_filename("clip.mp3", "audio/mpeg") == ("clip.mp3", "audio/mpeg")


def test_should_research_question_skips_smalltalk_and_matches_car_queries() -> None:
    assert not should_research_question("Hallo, wie geht's dir?")
    assert not should_research_question("Danke dir!")
    assert should_research_question(
        "Recherchiere mal im Internet nach dem am häufigsten gekauften Erstwagen unter 2500 Euro gebraucht."
    )
    assert should_research_question("Welche Mängel hat ein VW Polo 1.4 Automatik?")


def test_listener_persists_turns_and_passes_history_on_next_prompt(tmp_path: Path) -> None:
    seen_histories: list[list[dict[str, str]]] = []

    class _DummyNotifier(TelegramNotifier):
        def send_typing(self, chat_id: str | int) -> None:
            return None

        def send_text(
            self,
            text: str,
            chat_id: str | int | None = None,
            parse_mode: str | None = "HTML",
        ) -> bool:
            return True

    class _DummyAnalyzer:
        def answer_user_question(
            self,
            user_text: str,
            image_data_urls: list[str] | None = None,
            history: list[dict[str, str]] | None = None,
            web_context: str = "",
        ) -> str:
            seen_histories.append(list(history or []))
            return f"Antwort auf: {user_text}"

    history_store = ChatHistoryStore(tmp_path / "chat_history.db")
    try:
        listener = TelegramCommandListener(
            notifier=_DummyNotifier(bot_token="tok", chat_id="1"),
            analyzer=_DummyAnalyzer(),
            history_store=history_store,
        )

        assert listener.handle_update(
            {"update_id": 301, "message": {"text": "Erste Frage zum Polo", "chat": {"id": 777}}}
        )
        assert listener.handle_update(
            {"update_id": 302, "message": {"text": "Und was kostet der?", "chat": {"id": 777}}}
        )
        assert listener.handle_update(
            {"update_id": 303, "message": {"text": "Andere Person", "chat": {"id": 888}}}
        )

        assert seen_histories[0] == []
        assert len(seen_histories[1]) == 1
        assert seen_histories[1][0]["user"] == "Erste Frage zum Polo"
        assert seen_histories[1][0]["assistant"] == "Antwort auf: Erste Frage zum Polo"
        # Separate user chat_id=888 has isolated history
        assert seen_histories[2] == []
        assert history_store.count_turns("777") == 2
        assert history_store.count_turns("888") == 1
    finally:
        history_store.close()
