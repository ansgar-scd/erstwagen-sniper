from __future__ import annotations

import argparse
import json
import logging
import re
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from urllib.parse import unquote, urlparse

from src.ai_evaluator import evaluate_listing_with_gemini, should_send_alert
from src.config import AppConfig, load_config
from src.gmail_fetcher import extract_listing_id_from_url, fetch_listings_from_gmail
from src.mobile_scraper import enrich_listing_best_effort
from src.models import Listing
from src.pre_filter import run_pre_filter
from src.state_store import StateStore
from src.telegram_notifier import send_telegram_alert, send_test_message

logger = logging.getLogger("erstwagen_sniper")


def _title_from_mobile_url(url: str, listing_id: str) -> str:
    """Leitet einen lesbaren Titel aus dem mobile.de URL-Slug ab (Fallback vor Web-Anreicherung)."""
    path = unquote(urlparse(url).path)
    match = re.search(r"/auto-inserat/([^/]+)/\d+\.html", path, re.IGNORECASE)
    if not match:
        return f"mobile.de Inserat {listing_id}"
    slug = match.group(1)
    words = [w for w in re.split(r"[-_]+", slug) if w]
    return " ".join(words).title() if words else f"mobile.de Inserat {listing_id}"


def load_listings_from_urls_file(file_path: str | Path) -> list[Listing]:
    """Lädt mobile.de-Inserate aus einer Textdatei (eine URL pro Zeile) für Real-World-Tests."""
    path = Path(file_path)
    listings: list[Listing] = []
    seen_ids: set[str] = set()

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        listing_id = extract_listing_id_from_url(line)
        if not listing_id:
            logger.warning("Konnte keine mobile.de-ID aus URL extrahieren, überspringe: %s", line)
            continue
        if listing_id in seen_ids:
            continue
        seen_ids.add(listing_id)
        listings.append(
            Listing(
                listing_id=listing_id,
                url=line,
                title=_title_from_mobile_url(line, listing_id),
            )
        )

    logger.info("%d eindeutige Inserate aus %s geladen.", len(listings), path)
    return listings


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
    listings_override: list[Listing] | None = None,
    ignore_seen: bool = False,
    save_state: bool = True,
    report_file: str | Path | None = None,
    allow_no_photos: bool = False,
) -> RunStats:
    """Führt einen kompletten Sniper-Durchlauf aus: Gmail/URLs -> Vorfilter -> KI -> Telegram -> State."""
    stats = RunStats()
    state = StateStore(cfg.state.file_path, retention_days=cfg.state.retention_days)
    max_evals = limit_override if limit_override is not None else cfg.ai.max_evaluations_per_run
    report_items: list[dict] = []

    listings = listings_override if listings_override is not None else fetch_listings_from_gmail(cfg.gmail, cfg.secrets)
    stats.total_fetched = len(listings)

    try:
        for listing in listings:
            if not ignore_seen and state.is_seen(listing.listing_id):
                stats.skipped_seen += 1
                continue

            # 1. Vorfilter direkt auf E-Mail-Daten (0 HTTP- & 0 API-Kosten)
            pre = run_pre_filter(listing, cfg.filters)
            if not pre.passed:
                logger.info("[VORFILTER-AUS] %s | %s -> %s", listing.listing_id, listing.title[:50], pre.reason)
                stats.prefilter_rejected += 1
                report_items.append(
                    {
                        "listing_id": listing.listing_id,
                        "url": listing.url,
                        "title": listing.title,
                        "status": "prefilter_rejected",
                        "enriched_from_web": False,
                        "reason": pre.reason,
                    }
                )
                if not dry_run and save_state:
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
                    report_items.append(
                        {
                            "listing_id": listing.listing_id,
                            "url": listing.url,
                            "title": listing.title,
                            "status": "prefilter_rejected_web",
                            "enriched_from_web": True,
                            "images_found": len(listing.image_urls),
                            "price_eur": listing.price_eur,
                            "mileage_km": listing.mileage_km,
                            "reason": pre_enriched.reason,
                        }
                    )
                    if not dry_run and save_state:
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
                report_items.append(
                    {
                        "listing_id": listing.listing_id,
                        "url": listing.url,
                        "title": listing.title,
                        "status": "deferred_cap",
                        "enriched_from_web": listing.enriched_from_web,
                    }
                )
                continue

            # 5. Ultra-pingelige KI-Bewertung (Vision + optional Google Search Grounding)
            try:
                eval_kwargs = {"allow_no_photos": True} if allow_no_photos else {}
                outcome = evaluate_listing_with_gemini(listing, cfg.profile, cfg.ai, cfg.secrets, **eval_kwargs)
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

                entry = {
                    "listing_id": listing.listing_id,
                    "url": listing.url,
                    "title": listing.title,
                    "identified_vehicle": ev.identified_vehicle,
                    "enriched_from_web": listing.enriched_from_web,
                    "price_eur": listing.price_eur,
                    "mileage_km": listing.mileage_km,
                    "images_found": len(listing.image_urls),
                    "images_downloaded": len(outcome.downloaded_images),
                    "model_used": outcome.model_used,
                    "search_queries_count": len(outcome.search_queries),
                    "overall_score": ev.overall_score,
                    "robustness_score": ev.robustness_score,
                    "price_score": ev.price_score,
                    "aesthetics_score": ev.aesthetics_score,
                    "send_alert_raw": ev.send_alert,
                    "alert_sent": alert_ok and not dry_run,
                    "status": "alert_sent" if alert_ok else "ai_rejected",
                    "rejection_reason": ev.rejection_reason,
                }

                if alert_ok:
                    if dry_run:
                        logger.info("[DRY-RUN] Würde Telegram-Alert senden für %s (%s)", listing.listing_id, listing.url)
                    else:
                        send_telegram_alert(listing, ev, cfg.secrets, downloaded_images=outcome.downloaded_images)
                        if save_state:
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
                    entry["rejection_reason"] = reason
                    if not dry_run and save_state:
                        state.mark_seen(
                            listing.listing_id,
                            status="ai_rejected",
                            title=ev.identified_vehicle or listing.title,
                            score=ev.overall_score,
                            reason=reason,
                        )

                report_items.append(entry)

                if cfg.ai.delay_between_calls_sec > 0 and stats.ai_evaluated < max_evals:
                    time.sleep(cfg.ai.delay_between_calls_sec)

            except Exception as exc:  # noqa: BLE001
                stats.errors += 1
                logger.error("Fehler bei KI/Telegram für Inserat %s: %s", listing.listing_id, exc)
                report_items.append(
                    {
                        "listing_id": listing.listing_id,
                        "url": listing.url,
                        "title": listing.title,
                        "status": "error",
                        "enriched_from_web": listing.enriched_from_web,
                        "error": str(exc),
                    }
                )
                # Bewusst NICHT als seen markieren, damit der nächste Lauf es erneut versuchen kann
    finally:
        if not dry_run and save_state:
            saved = state.save()
            logger.info("Zustandsspeicher (%s): %d Einträge (%s).", cfg.state.file_path, state.count(), "gespeichert" if saved else "unverändert")
        if report_file is not None:
            out_path = Path(report_file)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(
                json.dumps({"stats": asdict(stats), "results": report_items}, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            logger.info("Lauf-Report gespeichert unter %s (%d Einträge).", out_path, len(report_items))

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
    parser.add_argument("--urls-file", default=None, help="Lädt mobile.de-URLs aus einer Textdatei statt aus Gmail")
    parser.add_argument("--ignore-seen", action="store_true", help="Ignoriert bereits gesehene Inserate aus seen_listings.json")
    parser.add_argument("--no-save-state", action="store_true", help="Speichert Ergebnisse nicht in seen_listings.json")
    parser.add_argument("--report-file", default=None, help="Speichert einen JSON-Bericht aller geprüften Inserate")
    parser.add_argument("--allow-no-photos", action="store_true", help="Testmodus: erlaubt hohe Optik-Bewertung auch wenn Scraper blockiert wurde")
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

    listings_override = load_listings_from_urls_file(args.urls_file) if args.urls_file else None
    run_pipeline(
        cfg,
        dry_run=args.dry_run,
        limit_override=args.limit,
        listings_override=listings_override,
        ignore_seen=args.ignore_seen,
        save_state=not args.no_save_state,
        report_file=args.report_file,
        allow_no_photos=args.allow_no_photos,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
