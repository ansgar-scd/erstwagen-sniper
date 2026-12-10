"""Main entrypoint for Erstwagen-Sniper (Gmail IMAP -> Tavily + NVIDIA Nemotron 3.5 -> Telegram)."""

from __future__ import annotations

import argparse
import logging
import signal
import sys
import time
from dataclasses import dataclass

from erstwagen_sniper.ai_analyzer import NvidiaCarAnalyzer
from erstwagen_sniper.config import AppConfig, load_config
from erstwagen_sniper.gmail_fetcher import GmailFetcher
from erstwagen_sniper.groq_transcriber import GroqWhisperTranscriber
from erstwagen_sniper.models import CarListing, TavilyResearchResult
from erstwagen_sniper.storage import ChatHistoryStore, SnipeStorage, SubscriberStore
from erstwagen_sniper.tavily_client import TavilyCarResearcher
from erstwagen_sniper.telegram_bot import TelegramCommandListener, TelegramNotifier

logger = logging.getLogger("erstwagen_sniper")


@dataclass
class CycleStats:
    fetched: int = 0
    skipped_seen: int = 0
    seeded: int = 0
    alerted: int = 0
    deferred: int = 0
    errors: int = 0


class ErstwagenPipeline:
    """Polls Gmail IMAP mobile.de alerts, evaluates every new car with Tavily + Nemotron 3.5, and alerts Telegram."""

    def __init__(
        self,
        config: AppConfig,
        gmail: GmailFetcher,
        storage: SnipeStorage,
        researcher: TavilyCarResearcher | None,
        analyzer: NvidiaCarAnalyzer | None,
        notifier: TelegramNotifier | None,
        subscriber_store: SubscriberStore | None = None,
        dry_run: bool = False,
        seed_only: bool = False,
    ) -> None:
        self.config = config
        self.gmail = gmail
        self.storage = storage
        self.researcher = researcher
        self.analyzer = analyzer
        self.notifier = notifier
        self.subscriber_store = subscriber_store
        self.dry_run = dry_run
        self.seed_only = seed_only

    def run_cycle(self) -> CycleStats:
        stats = CycleStats()
        listings = self.gmail.fetch_listings()
        stats.fetched = len(listings)

        new_listings: list[CarListing] = []
        for car in listings:
            if self.storage.is_seen(car.listing_id):
                stats.skipped_seen += 1
                continue
            new_listings.append(car)

        max_per_cycle = max(1, self.config.ai.max_listings_per_cycle)
        if not self.seed_only and len(new_listings) > max_per_cycle:
            stats.deferred = len(new_listings) - max_per_cycle
            new_listings = new_listings[:max_per_cycle]

        for car in reversed(new_listings):
            if self.seed_only:
                self.storage.mark_seen(
                    car.listing_id,
                    decision="seeded",
                    title=car.title,
                    price_eur=car.price_eur,
                    url=car.url,
                )
                stats.seeded += 1
                continue

            research = (
                self.researcher.research_car(car)
                if self.researcher is not None
                else TavilyResearchResult()
            )
            assert self.analyzer is not None
            evaluation = self.analyzer.evaluate_car(car, research)

            if self.dry_run:
                logger.info(
                    "[DRY-RUN] %s | %s (%s/10 %s) | %s",
                    car.listing_id,
                    evaluation.identified_vehicle or car.title,
                    evaluation.overall_score,
                    evaluation.verdict_badge,
                    car.url,
                )
                sent = True
            elif self.notifier is not None:
                chat_ids = (
                    self.subscriber_store.list_subscribers(
                        default_chat_id=self.config.secrets.telegram_chat_id
                    )
                    if self.subscriber_store is not None
                    else None
                )
                sent = self.notifier.send_alert(car, evaluation, chat_ids=chat_ids)
                if sent and len(new_listings) > 1:
                    time.sleep(0.8)
            else:
                sent = False

            if sent:
                stats.alerted += 1
                if not self.dry_run:
                    self.storage.mark_seen(
                        car.listing_id,
                        decision="sent",
                        title=evaluation.identified_vehicle or car.title,
                        price_eur=car.price_eur,
                        score=evaluation.overall_score,
                        url=car.url,
                    )
            else:
                stats.errors += 1

        return stats


def _configure_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def _send_live_preview(
    researcher: TavilyCarResearcher,
    analyzer: NvidiaCarAnalyzer,
    notifier: TelegramNotifier,
) -> bool:
    """Run Tavily + NVIDIA Nemotron 3.5 on a realistic sample car and send it to Telegram."""
    sample = CarListing(
        listing_id="999999001",
        url="https://suchen.mobile.de/fahrzeuge/details.html?id=999999001",
        title="Mercedes-Benz A 140 Automatik, Klima, Lamellenschiebedach",
        price_eur=2488,
        mileage_km=132900,
        first_registration="07/2001",
        registration_year=2001,
        power_ps=82,
        power_kw=60,
        fuel="Benzin",
        transmission="Automatik",
        hu_until="06/2028",
        location="50933 Köln",
        seller_type="Händler",
        raw_snippet=(
            "Mercedes-Benz A 140 Automatik, Klima, Lamellenschiebedach, 2.488 €, "
            "132.900 km, EZ 07/2001, 60 kW (82 PS), Benzin, Automatik, HU 06/2028, "
            "50933 Köln, Händler: Automobile A.Keßler (4,8 Sterne)."
        ),
    )
    research = researcher.research_car(sample)
    evaluation = analyzer.evaluate_car(sample, research)
    return notifier.send_alert(sample, evaluation)


def cli(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Erstwagen-Sniper (Gmail IMAP -> Tavily + NVIDIA Nemotron 3.5 -> Telegram)"
    )
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--once", action="store_true", help="Run a single Gmail check cycle and exit")
    parser.add_argument("--dry-run", action="store_true", help="Evaluate new cars without sending Telegram alerts")
    parser.add_argument(
        "--seed-only",
        action="store_true",
        help="Mark current email listings as seen without sending Telegram alerts",
    )
    parser.add_argument(
        "--test-telegram",
        action="store_true",
        help="Send a Telegram test message and exit",
    )
    parser.add_argument(
        "--preview",
        action="store_true",
        help="Evaluate a realistic sample car with Tavily + Nemotron 3.5 and send it to Telegram",
    )
    args = parser.parse_args(argv)

    config = load_config(args.config)
    _configure_logging(config.secrets.log_level)

    notifier = TelegramNotifier(
        bot_token=config.secrets.telegram_bot_token,
        chat_id=config.secrets.telegram_chat_id,
    )

    if args.test_telegram:
        ok = notifier.send_test_message()
        logger.info("Telegram test message: %s", "OK" if ok else "FAILED")
        return 0 if ok else 1

    researcher = TavilyCarResearcher(api_key=config.secrets.tavily_api_key)
    analyzer = NvidiaCarAnalyzer(config=config)

    if args.preview:
        ok = _send_live_preview(researcher, analyzer, notifier)
        logger.info("Live AI preview alert: %s", "OK" if ok else "FAILED")
        return 0 if ok else 1

    storage = SnipeStorage(config.storage.seen_path)
    subscriber_store = SubscriberStore(config.storage.subscribers_path)
    history_store = ChatHistoryStore(config.storage.chat_history_path)
    if config.secrets.telegram_chat_id:
        subscriber_store.add_subscriber(config.secrets.telegram_chat_id)
    gmail = GmailFetcher(config.gmail, config.secrets)

    pipeline = ErstwagenPipeline(
        config=config,
        gmail=gmail,
        storage=storage,
        researcher=None if args.seed_only else researcher,
        analyzer=None if args.seed_only else analyzer,
        notifier=None if args.seed_only else notifier,
        subscriber_store=subscriber_store,
        dry_run=args.dry_run,
        seed_only=args.seed_only,
    )

    stop_requested = False

    def _handle_signal(signum: int, _frame: object) -> None:
        nonlocal stop_requested
        logger.info("Received signal %s — shutting down gracefully...", signum)
        stop_requested = True

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    transcriber = GroqWhisperTranscriber(
        api_key=config.secrets.groq_api_key,
        model=config.secrets.groq_whisper_model,
    )

    command_listener: TelegramCommandListener | None = None
    if not args.once and not args.seed_only and not args.dry_run:
        command_listener = TelegramCommandListener(
            notifier=notifier,
            poll_interval_seconds=config.gmail.poll_interval_seconds,
            analyzer=analyzer,
            subscriber_store=subscriber_store,
            transcriber=transcriber,
            researcher=researcher,
            history_store=history_store,
            history_context_turns=config.storage.history_context_turns,
        )
        command_listener.start()

    logger.info(
        "Starting Erstwagen-Sniper (gmail_configured=%s, groq_voice=%s, model=%s, interval=%ds, seen=%d, subscribers=%d, history_turns=%d)",
        gmail.is_configured(),
        transcriber.is_configured(),
        config.secrets.nvidia_model,
        config.gmail.poll_interval_seconds,
        storage.count_seen(),
        subscriber_store.count(),
        history_store.count_turns(),
    )

    try:
        while not stop_requested:
            if gmail.is_configured():
                try:
                    stats = pipeline.run_cycle()
                    logger.info(
                        "Cycle complete | fetched=%d seen=%d seeded=%d alerted=%d deferred=%d errors=%d",
                        stats.fetched,
                        stats.skipped_seen,
                        stats.seeded,
                        stats.alerted,
                        stats.deferred,
                        stats.errors,
                    )
                except Exception:
                    logger.exception("Unhandled error in Gmail polling cycle")
                    if args.once or args.seed_only:
                        return 1
            else:
                if args.once or args.seed_only:
                    logger.error("GMAIL_ADDRESS und GMAIL_APP_PASSWORD fehlen in .env / Secrets.")
                    return 1
                logger.debug("Gmail credentials not set locally — keeping /waskannstdu command listener active.")

            if args.once or args.seed_only:
                break

            sleep_s = float(config.gmail.poll_interval_seconds)
            slept = 0.0
            while slept < sleep_s and not stop_requested:
                chunk = min(1.0, sleep_s - slept)
                time.sleep(chunk)
                slept += chunk
    finally:
        if command_listener is not None:
            command_listener.stop()
        history_store.close()
        storage.close()
        logger.info("Erstwagen-Sniper stopped cleanly.")

    return 0


if __name__ == "__main__":
    sys.exit(cli())
