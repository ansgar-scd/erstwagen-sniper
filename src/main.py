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
from src.gmail_fetcher import (
    _extract_fields_from_text,
    extract_listing_id_from_url,
    fetch_listings_from_gmail,
    upgrade_mobile_image_url,
)
from src.mobile_scraper import enrich_listing_best_effort
from src.models import Listing
from src.pre_filter import (
    WORKFLOW_SUB_2500,
    analyze_sub2500_factors,
    detect_workflow_tier,
    run_pre_filter,
)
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


_APIFY_FUEL_MAP = {
    "petrol": "Benzin",
    "diesel": "Diesel",
    "lpg": "Autogas (LPG)",
    "cng": "Erdgas (CNG)",
    "hybrid": "Hybrid",
    "electric": "Elektro",
}

_APIFY_TRANS_MAP = {
    "automatic": "Automatik",
    "manual gearbox": "Schaltgetriebe",
    "semi-automatic": "Halbautomatik",
}


def _parse_apify_int(val: object) -> int | None:
    if val is None:
        return None
    if isinstance(val, (int, float)):
        return int(val)
    digits = re.sub(r"[^\d]", "", str(val))
    return int(digits) if digits else None


def load_listings_from_apify_json(file_path: str | Path) -> list[Listing]:
    """Lädt vollständige mobile.de-Inserate aus einem Apify-Scraper-JSON-Export (inkl. Fotos & Attributen)."""
    path = Path(file_path)
    raw_items = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw_items, list):
        raise ValueError(f"Erwarte JSON-Liste in {path}, erhalten: {type(raw_items).__name__}")

    listings: list[Listing] = []
    seen_ids: set[str] = set()

    for item in raw_items:
        if not isinstance(item, dict):
            continue
        url = str(item.get("url") or "").strip()
        listing_id = str(item.get("id") or "").strip() or (extract_listing_id_from_url(url) or "")
        if not listing_id or listing_id in seen_ids:
            continue
        seen_ids.add(listing_id)

        title = str(item.get("title") or "").strip() or _title_from_mobile_url(url, listing_id)
        attrs = item.get("attributes") or {}
        dealer = item.get("dealerDetails") or {}

        # Preis
        price_eur: int | None = None
        price_obj = item.get("price")
        if isinstance(price_obj, dict):
            total = price_obj.get("total")
            if isinstance(total, dict) and total.get("amount") is not None:
                price_eur = _parse_apify_int(total.get("amount"))

        # Kilometerstand
        mileage_km = _parse_apify_int(attrs.get("Mileage"))

        # Erstzulassung
        first_reg = str(attrs.get("First Registration") or "").strip() or None
        reg_year: int | None = None
        if first_reg:
            ym = re.search(r"(19[89]\d|20[0-2]\d)", first_reg)
            if ym:
                reg_year = int(ym.group(1))

        # Leistung (z. B. "142 kW (193 hp)")
        power_kw: int | None = None
        power_ps: int | None = None
        power_raw = str(attrs.get("Power") or "")
        if power_raw:
            m_both = re.search(r"(\d{2,3})\s*kW\s*\((\d{2,4})\s*(?:hp|PS)\)", power_raw, re.IGNORECASE)
            if m_both:
                power_kw = int(m_both.group(1))
                power_ps = int(m_both.group(2))
            else:
                extracted = _extract_fields_from_text(power_raw)
                power_kw = extracted["power_kw"]
                power_ps = extracted["power_ps"]

        # Kraftstoff & Getriebe normalisieren
        fuel_raw = str(attrs.get("Fuel") or "").strip()
        fuel = _APIFY_FUEL_MAP.get(fuel_raw.lower(), fuel_raw or None)

        trans_raw = str(attrs.get("Transmission") or "").strip()
        transmission = _APIFY_TRANS_MAP.get(trans_raw.lower(), trans_raw or None)

        # HU/TÜV
        hu_raw = str(attrs.get("HU") or "").strip()
        hu_until = "Neu" if hu_raw.lower() == "new" else (hu_raw or None)

        # Standort & Verkäufertyp
        location = str(dealer.get("address") or "").strip() or None
        seller_raw = str(dealer.get("sellerType") or "").strip().lower()
        seller_type = "Privat" if "private" in seller_raw else ("Händler" if seller_raw else None)

        # Beschreibung + strukturierte Zusatzinfos (Vorbesitzer, Zustand, Ausstattung, Händlerbewertung)
        desc_parts: list[str] = []
        raw_desc = str(item.get("description") or "").strip()
        if raw_desc:
            desc_parts.append(raw_desc)

        meta_facts: list[str] = []
        for label, key in (
            ("Zustand", "Vehicle condition"),
            ("Kategorie", "Category"),
            ("Hubraum", "Cubic Capacity"),
            ("Vorbesitzer", "Number of Vehicle Owners"),
            ("Farbe", "Colour"),
            ("Innenausstattung", "Interior Design"),
            ("Klimatisierung", "Climatisation"),
            ("Schadstoffklasse", "Emission Class"),
            ("Einparkhilfe", "Parking sensors"),
            ("Letzter Service", "Date of last service (date)"),
        ):
            val = attrs.get(key)
            if val and str(val).strip() not in ("-", "None"):
                meta_facts.append(f"{label}: {val}")
        if meta_facts:
            desc_parts.append("Fahrzeugdaten: " + " | ".join(meta_facts))

        features = item.get("features") or []
        if isinstance(features, list) and features:
            desc_parts.append("Ausstattung: " + ", ".join(str(f) for f in features[:30]))

        score = dealer.get("score")
        if isinstance(score, dict) and score.get("total"):
            desc_parts.append(
                f"Anbieter: {dealer.get('name') or 'k. A.'} ({seller_type or 'k. A.'}), "
                f"Bewertung {score.get('total')}/5 ({dealer.get('activeRatingCount') or 0} Bewertungen)"
            )

        # Hochauflösende Fotos (mo-1024.jpg für schnelle & scharfe Vision-Analyse)
        raw_images = item.get("images") or []
        if not raw_images and item.get("previewImage"):
            raw_images = [item["previewImage"]]
        image_urls = [upgrade_mobile_image_url(str(u)) for u in raw_images if isinstance(u, str) and u.startswith("http")]

        listings.append(
            Listing(
                listing_id=listing_id,
                url=url or f"https://suchen.mobile.de/fahrzeuge/details.html?id={listing_id}",
                title=title,
                price_eur=price_eur,
                mileage_km=mileage_km,
                first_registration=first_reg,
                registration_year=reg_year,
                power_ps=power_ps,
                power_kw=power_kw,
                fuel=fuel,
                transmission=transmission,
                location=location,
                seller_type=seller_type,
                hu_until=hu_until,
                description="\n".join(desc_parts),
                image_urls=image_urls,
                enriched_from_web=True,
            )
        )

    logger.info("%d vollständige Inserate aus Apify-JSON %s geladen.", len(listings), path)
    return listings


@dataclass
class RunStats:
    total_fetched: int = 0
    skipped_seen: int = 0
    standard_routed: int = 0
    sub_2500_routed: int = 0
    prefilter_rejected: int = 0
    ai_evaluated: int = 0
    ai_rejected: int = 0
    alerts_sent: int = 0
    standard_alerts: int = 0
    sub_2500_alerts: int = 0
    errors: int = 0
    deferred_cap: int = 0


def _resolve_tier_components(cfg: AppConfig, tier: str):
    if tier == WORKFLOW_SUB_2500:
        return cfg.sub_2500.filters, cfg.sub_2500.profile, cfg.sub_2500.build_ai_config(cfg.ai)
    return cfg.filters, cfg.profile, cfg.ai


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

            # 0. Preis-Detektor: ordnet jedes Inserat automatisch < 2.500 € oder Standard (>= 2.500 €) zu
            tier = detect_workflow_tier(listing, cfg)
            active_filters, active_profile, active_ai = _resolve_tier_components(cfg, tier)

            # 1. Vorfilter direkt auf E-Mail-Daten (0 HTTP- & 0 API-Kosten)
            pre = run_pre_filter(listing, active_filters)
            if not pre.passed:
                if tier == WORKFLOW_SUB_2500:
                    stats.sub_2500_routed += 1
                else:
                    stats.standard_routed += 1
                logger.info(
                    "[VORFILTER-AUS | %s] %s | %s -> %s",
                    tier,
                    listing.listing_id,
                    listing.title[:50],
                    pre.reason,
                )
                stats.prefilter_rejected += 1
                report_items.append(
                    {
                        "listing_id": listing.listing_id,
                        "url": listing.url,
                        "title": listing.title,
                        "workflow_tier": tier,
                        "price_eur": listing.price_eur,
                        "status": "prefilter_rejected",
                        "enriched_from_web": False,
                        "reason": pre.reason,
                    }
                )
                if not dry_run and save_state:
                    state.mark_seen(listing.listing_id, status="prefilter_rejected", title=listing.title, reason=pre.reason)
                continue

            # 2. Best-Effort-Anreicherung von mobile.de (nur wenn Daten nicht bereits vollständig sind)
            was_pre_enriched = listing.enriched_from_web
            if not was_pre_enriched:
                listing = enrich_listing_best_effort(listing, cfg.scraper)
                # Falls Preis erst durch mobile.de-Detailseite bekannt wurde, Detektor erneut prüfen
                new_tier = detect_workflow_tier(listing, cfg)
                if new_tier != tier:
                    logger.info(
                        "[DETEKTOR-UMROUTUNG] %s | Preis %s € -> Workflow %s",
                        listing.listing_id,
                        listing.price_eur,
                        new_tier,
                    )
                    tier = new_tier
                    active_filters, active_profile, active_ai = _resolve_tier_components(cfg, tier)

            if tier == WORKFLOW_SUB_2500:
                stats.sub_2500_routed += 1
            else:
                stats.standard_routed += 1

            # 3. Zweiter Vorfilter auf frisch angereicherte Beschreibung (fängt versteckte Red Flags ab)
            if not was_pre_enriched and listing.enriched_from_web:
                pre_enriched = run_pre_filter(listing, active_filters)
                if not pre_enriched.passed:
                    logger.info(
                        "[VORFILTER-AUS/WEB | %s] %s | %s -> %s",
                        tier,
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
                            "workflow_tier": tier,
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

            # 4. Kontingent-Schutz (übrige Inserate bleiben für den nächsten Lauf offen)
            if stats.ai_evaluated >= max_evals:
                stats.deferred_cap += 1
                report_items.append(
                    {
                        "listing_id": listing.listing_id,
                        "url": listing.url,
                        "title": listing.title,
                        "workflow_tier": tier,
                        "status": "deferred_cap",
                        "enriched_from_web": listing.enriched_from_web,
                    }
                )
                continue

            # 5. KI-Bewertung (Workflow-spezifischer Prompt, Python-Faktoren & Schwellenwerte)
            try:
                eval_kwargs: dict = {}
                if allow_no_photos:
                    eval_kwargs["allow_no_photos"] = True
                if tier == WORKFLOW_SUB_2500:
                    factors = analyze_sub2500_factors(listing)
                    eval_kwargs["workflow_tier"] = tier
                    eval_kwargs["python_factors_text"] = factors.format_for_prompt()

                outcome = evaluate_listing_with_gemini(listing, active_profile, active_ai, cfg.secrets, **eval_kwargs)
                stats.ai_evaluated += 1
                ev = outcome.evaluation
                alert_ok = should_send_alert(ev, active_ai)

                logger.info(
                    "[KI-URTEIL | %s] %s | %s | Gesamt=%.1f (Rob=%d, Preis=%d, Optik=%d) | Alert=%s | Modell=%s | Suchen=%d",
                    tier,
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
                    "workflow_tier": tier,
                    "telegram_bot": "bot_2" if tier == WORKFLOW_SUB_2500 else "bot_1",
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
                        logger.info(
                            "[DRY-RUN | %s] Würde Telegram-Alert (%s) senden für %s (%s)",
                            tier,
                            "Bot 2" if tier == WORKFLOW_SUB_2500 else "Bot 1",
                            listing.listing_id,
                            listing.url,
                        )
                    else:
                        if tier == WORKFLOW_SUB_2500:
                            send_telegram_alert(
                                listing,
                                ev,
                                cfg.secrets,
                                downloaded_images=outcome.downloaded_images,
                                workflow_tier=tier,
                            )
                        else:
                            send_telegram_alert(
                                listing,
                                ev,
                                cfg.secrets,
                                downloaded_images=outcome.downloaded_images,
                            )
                        if save_state:
                            state.mark_seen(
                                listing.listing_id,
                                status="alert_sent",
                                title=ev.identified_vehicle or listing.title,
                                score=ev.overall_score,
                            )
                    stats.alerts_sent += 1
                    if tier == WORKFLOW_SUB_2500:
                        stats.sub_2500_alerts += 1
                    else:
                        stats.standard_alerts += 1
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
        "Lauf beendet — Gefunden: %d (Standard: %d, <2500€: %d) | Duplikate: %d | Vorfilter-Aus: %d | KI geprüft: %d | KI-Aus: %d | Treffer: %d (Bot1: %d, Bot2: %d) | Vertagt: %d | Fehler: %d",
        stats.total_fetched,
        stats.standard_routed,
        stats.sub_2500_routed,
        stats.skipped_seen,
        stats.prefilter_rejected,
        stats.ai_evaluated,
        stats.ai_rejected,
        stats.alerts_sent,
        stats.standard_alerts,
        stats.sub_2500_alerts,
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
    parser.add_argument("--json-file", default=None, help="Lädt vollständige Inserate aus einem Apify mobile.de JSON-Export")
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
        send_test_message(cfg.secrets, workflow_tier="standard")
        if cfg.secrets.telegram_bot_token_2:
            send_test_message(cfg.secrets, workflow_tier=WORKFLOW_SUB_2500)
        return 0

    listings_override: list[Listing] | None = None
    if args.json_file:
        listings_override = load_listings_from_apify_json(args.json_file)
    elif args.urls_file:
        listings_override = load_listings_from_urls_file(args.urls_file)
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
