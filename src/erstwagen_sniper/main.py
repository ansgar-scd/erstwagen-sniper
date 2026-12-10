"""Main entrypoint and continuous 24/7 polling loop for the mobile.de Erstwagen-Sniper."""

from __future__ import annotations

import argparse
import logging
import random
import signal
import sys
import time
from dataclasses import dataclass

from erstwagen_sniper.config import AppConfig, load_config
from erstwagen_sniper.mobile_client import MobileClient, MobileRateLimitError
from erstwagen_sniper.storage import SnipeStorage
from erstwagen_sniper.telegram_bot import TelegramCommandListener, TelegramNotifier

logger = logging.getLogger("erstwagen_sniper")


@dataclass
class CycleStats:
    fetched: int = 0
    skipped_seen: int = 0
    seeded: int = 0
    alerted: int = 0
    errors: int = 0


class ErstwagenPipeline:
    """Polls mobile.de JSON search results and notifies Telegram on new listings."""

    def __init__(
        self,
        config: AppConfig,
        mobile: MobileClient,
        storage: SnipeStorage,
        notifier: TelegramNotifier | None,
        dry_run: bool = False,
        seed_only: bool = False,
    ) -> None:
        self.config = config
        self.mobile = mobile
        self.storage = storage
        self.notifier = notifier
        self.dry_run = dry_run
        self.seed_only = seed_only

    def run_cycle(self) -> CycleStats:
        stats = CycleStats()
        listings = self.mobile.fetch_newest_listings()
        stats.fetched = len(listings)

        # Send oldest-of-the-new first so newest appears at the bottom of Telegram chat
        new_listings = []
        for car in listings:
            if self.storage.is_seen(car.listing_id):
                stats.skipped_seen += 1
                continue
            new_listings.append(car)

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

            if self.dry_run:
                logger.info(
                    "[DRY-RUN] New car %s | %s (%s) | %s",
                    car.listing_id,
                    car.title,
                    car.price or "?",
                    car.url,
                )
                sent = True
            elif self.notifier is not None:
                sent = self.notifier.send_alert(car)
                if sent and len(new_listings) > 1:
                    time.sleep(0.8)
            else:
                sent = False

            if sent:
                stats.alerted += 1
                self.storage.mark_seen(
                    car.listing_id,
                    decision="sent_dry_run" if self.dry_run else "sent",
                    title=car.title,
                    price_eur=car.price_eur,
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


def cli(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Erstwagen-Sniper (mobile.de JSON-Poller -> Telegram)")
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--once", action="store_true", help="Run a single poll cycle and exit")
    parser.add_argument("--dry-run", action="store_true", help="Poll and log new cars without sending Telegram alerts")
    parser.add_argument(
        "--seed-only",
        action="store_true",
        help="Mark current listings as seen without sending Telegram alerts (useful on first run)",
    )
    parser.add_argument(
        "--test-telegram",
        action="store_true",
        help="Send a Telegram test message and exit",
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

    storage = SnipeStorage(config.storage.sqlite_path)
    mobile = MobileClient(config.mobile, proxy_url=config.secrets.mobile_proxy_url)

    pipeline = ErstwagenPipeline(
        config=config,
        mobile=mobile,
        storage=storage,
        notifier=None if args.seed_only else notifier,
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

    logger.info(
        "Starting Erstwagen-Sniper (interval=%ds +0..%ds jitter, seen=%d, endpoint=%s)",
        config.mobile.poll_interval_seconds,
        config.mobile.poll_jitter_seconds,
        storage.count_seen(),
        mobile.api_url,
    )

    command_listener: TelegramCommandListener | None = None
    if not args.once and not args.seed_only and not args.dry_run:
        command_listener = TelegramCommandListener(
            notifier=notifier,
            poll_interval_seconds=config.mobile.poll_interval_seconds,
        )
        command_listener.start()

    try:
        while not stop_requested:
            try:
                stats = pipeline.run_cycle()
                logger.info(
                    "Cycle complete | fetched=%d seen=%d seeded=%d alerted=%d errors=%d",
                    stats.fetched,
                    stats.skipped_seen,
                    stats.seeded,
                    stats.alerted,
                    stats.errors,
                )
            except MobileRateLimitError as exc:
                cooldown = min(config.mobile.max_backoff_seconds, 300)
                logger.warning("mobile.de rate-limited/blocked: %s — cooling down %ds", exc, cooldown)
                if args.once or args.seed_only:
                    return 1
                slept = 0.0
                while slept < cooldown and not stop_requested:
                    time.sleep(min(1.0, cooldown - slept))
                    slept += 1.0
                continue
            except Exception:
                logger.exception("Unhandled error in polling cycle")
                if args.once or args.seed_only:
                    return 1

            if args.once or args.seed_only:
                break

            sleep_s = config.mobile.poll_interval_seconds + random.uniform(
                0.0, float(config.mobile.poll_jitter_seconds)
            )
            logger.debug("Sleeping %.1fs until next poll...", sleep_s)
            slept = 0.0
            while slept < sleep_s and not stop_requested:
                chunk = min(1.0, sleep_s - slept)
                time.sleep(chunk)
                slept += chunk
    finally:
        if command_listener is not None:
            command_listener.stop()
        mobile.close()
        storage.close()
        logger.info("Erstwagen-Sniper stopped cleanly.")

    return 0


if __name__ == "__main__":
    sys.exit(cli())
