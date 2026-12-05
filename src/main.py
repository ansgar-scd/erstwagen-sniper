from __future__ import annotations

import argparse
import logging
import sys
import time
from dataclasses import dataclass

from src.ai_evaluator import evaluate_listing_with_gemini, should_send_alert
from src.config import AppConfig, load_config
from src.gmail_fetcher import fetch_listings_from_gmail
from src.mobile_scraper import enrich_listing_best_effort
from src.pre_filter import run_pre_filter
from src.state_store import StateStore
from src.telegram_notifier import send_telegram_alert, send_test_message

logger = logging.getLogger("erstwagen_sniper")


@dataclass
class RunStats:
    total_fetched: int = 0
    skipped_seen: int = 0
    prefilter_rejected: int = 0
    ai_evaluated: int = 0
    ai_rejected: int = 0
    alerts_sent: int = 0
    errors: int = 0
    deferred_cap: int = 0


def run_pipeline(
    cfg: AppConfig,
    dry_run: bool = False,
    limit_override: int | None = None,
) -> RunStats:
    """Führt einen kompletten Sniper-Durchlauf aus: Gmail -> Vorfilter -> KI -> Telegram -> State."""
    stats = RunStats()
    state = StateStore(cfg.state.file_path, retention_days=cfg.state.retention_days)
    max_evals = limit_override if limit_override is not None else cfg.ai.max_evaluations_per_run

    listings = fetch_listings_from_gmail(cfg.gmail, cfg.secrets)
    stats.total_fetched = len(listings)

    try:
        for listing in listings:
            if state.is_seen(listing.listing_id):
                stats.skipped_seen += 1
                continue

            # 1. Vorfilter direkt auf E-Mail-Daten (0 HTTP- & 0 API-Kosten)
            pre = run_pre_filter(listing, cfg.filters)
            if not pre.passed:
                logger.info("[VORFILTER-AUS] %s | %s -> %s", listing.listing_id, listing.title[:50], pre.reason)
                stats.prefilter_rejected += 1
                if not dry_run:
                    state.mark_seen(listing.listing_id, status="prefilter_rejected", title=listing.title, reason=pre.reason)
                continue

            # 2. Best-Effort-Anreicherung von mobile.de (fällt bei Blockierung absturzfrei zurück)
            listing = enrich_listing_best_effort(listing, cfg.scraper)

            # 3. Zweiter Vorfilter auf angereicherte Beschreibung (fängt versteckte Red Flags ab)
            if listing.enriched_from_web:
                pre_enriched = run_pre_filter(listing, cfg.filters)
                if not pre_enriched.passed:
                    logger.info(
                        "[VORFILTER-AUS/WEB] %s | %s -> %s",
                        listing.listing_id,
                        listing.title[:50],
                        pre_enriched.reason,
                    )
                    stats.prefilter_rejected += 1
                    if not dry_run:
                        state.mark_seen(
                            listing.listing_id,
                            status="prefilter_rejected",
                            title=listing.title,
                            reason=pre_enriched.reason,
                        )
                    continue

            # 4. Kontingent-Schutz für Gemini Free Tier (übrige Inserate bleiben für den nächsten Lauf offen)
            if stats.ai_evaluated >= max_evals:
                stats.deferred_cap += 1
                continue

            # 5. Ultra-pingelige KI-Bewertung (Vision + Google Search Grounding)
            try:
                outcome = evaluate_listing_with_gemini(listing, cfg.profile, cfg.ai, cfg.secrets)
                stats.ai_evaluated += 1
                ev = outcome.evaluation
                alert_ok = should_send_alert(ev, cfg.ai)

                logger.info(
                    "[KI-URTEIL] %s | %s | Gesamt=%.1f (Rob=%d, Preis=%d, Optik=%d) | Alert=%s | Modell=%s | Suchen=%d",
                    listing.listing_id,
                    ev.identified_vehicle[:45],
                    ev.overall_score,
                    ev.robustness_score,
                    ev.price_score,
                    ev.aesthetics_score,
                    alert_ok,
                    outcome.model_used,
                    len(outcome.search_queries),
                )

                if alert_ok:
                    if dry_run:
                        logger.info("[DRY-RUN] Würde Telegram-Alert senden für %s (%s)", listing.listing_id, listing.url)
                    else:
                        send_telegram_alert(listing, ev, cfg.secrets, downloaded_images=outcome.downloaded_images)
                        state.mark_seen(
                            listing.listing_id,
                            status="alert_sent",
                            title=ev.identified_vehicle or listing.title,
                            score=ev.overall_score,
                        )
                    stats.alerts_sent += 1
                else:
                    stats.ai_rejected += 1
                    reason = ev.rejection_reason or (
                        f"Score zu niedrig (Gesamt {ev.overall_score:.1f}, "
                        f"Rob {ev.robustness_score}, Preis {ev.price_score}, Optik {ev.aesthetics_score})"
                    )
                    if not dry_run:
                        state.mark_seen(
                            listing.listing_id,
                            status="ai_rejected",
                            title=ev.identified_vehicle or listing.title,
                            score=ev.overall_score,
                            reason=reason,
                        )

                if cfg.ai.delay_between_calls_sec > 0 and stats.ai_evaluated < max_evals:
                    time.sleep(cfg.ai.delay_between_calls_sec)

            except Exception as exc:  # noqa: BLE001
                stats.errors += 1
                logger.error("Fehler bei KI/Telegram für Inserat %s: %s", listing.listing_id, exc)
                # Bewusst NICHT als seen markieren, damit der nächste Lauf es erneut versuchen kann
    finally:
        if not dry_run:
            saved = state.save()
            logger.info("Zustandsspeicher (%s): %d Einträge (%s).", cfg.state.file_path, state.count(), "gespeichert" if saved else "unverändert")

    logger.info(
        "Lauf beendet — Gefunden: %d | Duplikate: %d | Vorfilter-Aus: %d | KI geprüft: %d | KI-Aus: %d | Treffer: %d | Vertagt: %d | Fehler: %d",
        stats.total_fetched,
        stats.skipped_seen,
        stats.prefilter_rejected,
        stats.ai_evaluated,
        stats.ai_rejected,
        stats.alerts_sent,
        stats.deferred_cap,
        stats.errors,
    )
    return stats


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Erstwagen-Sniper — Autonomer mobile.de Deal-Finder")
    parser.add_argument("--config", default="config.yaml", help="Pfad zur zentralen Konfigurationsdatei")
    parser.add_argument("--dry-run", action="store_true", help="Testlauf ohne Telegram-Versand und ohne State-Änderung")
    parser.add_argument("--test-telegram", action="store_true", help="Sendet nur eine Telegram-Testnachricht und beendet sich")
    parser.add_argument("--limit", type=int, default=None, help="Überschreibt max_evaluations_per_run für diesen Lauf")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    args = _parse_args(argv)
    cfg = load_config(args.config)

    if args.test_telegram:
        send_test_message(cfg.secrets)
        return 0

    run_pipeline(cfg, dry_run=args.dry_run, limit_override=args.limit)
    return 0


if __name__ == "__main__":
    sys.exit(main())
