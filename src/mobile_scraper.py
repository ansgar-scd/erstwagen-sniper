from __future__ import annotations

import json
import logging
import re
import time
from typing import Any
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup

from src.config import ScraperConfig
from src.gmail_fetcher import _extract_fields_from_text, upgrade_mobile_image_url
from src.models import Listing

logger = logging.getLogger(__name__)

_BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8",
    "Accept-Language": "de-DE,de;q=0.9,en;q=0.5",
    "Cache-Control": "no-cache",
}

_BLOCK_INDICATORS = (
    "access denied",
    "captcha",
    "cloudflare",
    "datadome",
    "perimeterx",
    "just a moment",
    "bot detection",
    "zugriff verweigert",
    "sicherheitsabfrage",
)

_IMAGE_URL_RE = re.compile(
    r"https://img\.classistatic\.de/api/v1/mo-prod/images/[a-z0-9/\-]+(?:\?rule=mo-\d+\.(?:jpg|webp))?",
    re.IGNORECASE,
)


def _image_dedupe_key(url: str) -> str:
    """Normalisiert Bild-URLs ohne Query-String, damit dasselbe Foto nicht in 2 Auflösungen landet."""
    parsed = urlparse(url)
    return f"{parsed.netloc}{parsed.path}".lower()


def _extract_json_ld_objects(soup: BeautifulSoup) -> list[dict[str, Any]]:
    objects: list[dict[str, Any]] = []
    for script in soup.find_all("script", type="application/ld+json"):
        raw = script.string or script.get_text()
        if not raw:
            continue
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict):
            if "@graph" in data and isinstance(data["@graph"], list):
                objects.extend(x for x in data["@graph"] if isinstance(x, dict))
            else:
                objects.append(data)
        elif isinstance(data, list):
            objects.extend(x for x in data if isinstance(x, dict))
    return objects


def _enrich_from_html(listing: Listing, html: str) -> Listing:
    soup = BeautifulSoup(html, "html.parser")
    existing_keys = {_image_dedupe_key(u) for u in listing.image_urls}
    new_images: list[str] = []

    def add_image(url: str) -> None:
        if not url or not url.startswith("http"):
            return
        upgraded = upgrade_mobile_image_url(url)
        key = _image_dedupe_key(upgraded)
        if key not in existing_keys:
            existing_keys.add(key)
            new_images.append(upgraded)

    # 1. Strukturierte JSON-LD Daten auslesen
    for obj in _extract_json_ld_objects(soup):
        obj_type = str(obj.get("@type", "")).lower()
        if not any(t in obj_type for t in ("car", "vehicle", "product", "offer")):
            continue

        if obj.get("name") and len(str(obj["name"])) > len(listing.title):
            listing.title = str(obj["name"]).strip()[:160]

        if obj.get("description") and not listing.description:
            listing.description = str(obj["description"]).strip()

        offers = obj.get("offers")
        if isinstance(offers, dict) and listing.price_eur is None:
            price = offers.get("price")
            if price is not None:
                try:
                    listing.price_eur = int(float(str(price)))
                except ValueError:
                    pass

        mileage = obj.get("mileageFromOdometer")
        if isinstance(mileage, dict) and listing.mileage_km is None:
            val = mileage.get("value")
            if val is not None:
                try:
                    listing.mileage_km = int(float(str(val)))
                except ValueError:
                    pass

        if obj.get("fuelType") and not listing.fuel:
            listing.fuel = str(obj["fuelType"]).strip()

        if obj.get("vehicleTransmission") and not listing.transmission:
            listing.transmission = str(obj["vehicleTransmission"]).strip()

        imgs = obj.get("image")
        if isinstance(imgs, str):
            add_image(imgs)
        elif isinstance(imgs, list):
            for img in imgs:
                if isinstance(img, str):
                    add_image(img)
                elif isinstance(img, dict) and img.get("url"):
                    add_image(str(img["url"]))

    # 2. OpenGraph-Bild & classistatic-Galerie-URLs im HTML
    og_img = soup.find("meta", property="og:image")
    if og_img and og_img.get("content"):
        add_image(str(og_img["content"]))

    for match in _IMAGE_URL_RE.finditer(html):
        add_image(match.group(0))
        if len(new_images) >= 12:
            break

    # Hochauflösende Galerie-Bilder bevorzugen, E-Mail-Bilder als Backup behalten
    if new_images:
        listing.image_urls = new_images + [u for u in listing.image_urls if u not in new_images]

    # 3. Meta-Description / Seitentext für fehlende Felder
    if not listing.description:
        meta_desc = soup.find("meta", attrs={"name": "description"})
        if meta_desc and meta_desc.get("content"):
            listing.description = str(meta_desc["content"]).strip()

    page_text = soup.get_text(" ", strip=True)
    extracted = _extract_fields_from_text(page_text[:12000])
    if listing.price_eur is None:
        listing.price_eur = extracted["price_eur"]
    if listing.mileage_km is None:
        listing.mileage_km = extracted["mileage_km"]
    if listing.first_registration is None:
        listing.first_registration = extracted["first_registration"]
    if listing.registration_year is None:
        listing.registration_year = extracted["registration_year"]
    if listing.power_ps is None:
        listing.power_ps = extracted["power_ps"]
    if listing.power_kw is None:
        listing.power_kw = extracted["power_kw"]
    if listing.fuel is None:
        listing.fuel = extracted["fuel"]
    if listing.transmission is None:
        listing.transmission = extracted["transmission"]
    if listing.location is None:
        listing.location = extracted["location"]
    if listing.hu_until is None:
        listing.hu_until = extracted["hu_until"]
    if listing.seller_type is None:
        listing.seller_type = extracted["seller_type"]

    listing.enriched_from_web = True
    return listing


def enrich_listing_best_effort(listing: Listing, cfg: ScraperConfig) -> Listing:
    """
    Versucht die mobile.de Detailseite abzurufen.
    Bei Blockierung (403/429/Captcha/Timeout) fällt die Funktion absturzfrei auf die E-Mail-Daten zurück.
    """
    if not cfg.enabled:
        return listing

    try:
        resp = requests.get(
            listing.url,
            headers=_BROWSER_HEADERS,
            timeout=cfg.timeout_sec,
            allow_redirects=True,
        )
    except requests.RequestException as exc:
        logger.info("Detailseite %s nicht erreichbar (%s) -> Fallback auf E-Mail-Daten.", listing.listing_id, exc)
        return listing

    if resp.status_code != 200:
        logger.info(
            "Detailseite %s blockiert/Status %d -> Fallback auf E-Mail-Daten.",
            listing.listing_id,
            resp.status_code,
        )
        return listing

    body = resp.text or ""
    lower_head = body[:6000].lower()
    if any(indicator in lower_head for indicator in _BLOCK_INDICATORS):
        logger.info("Detailseite %s zeigt Bot-Schutz/Challenge -> Fallback auf E-Mail-Daten.", listing.listing_id)
        return listing

    try:
        enriched = _enrich_from_html(listing, body)
        logger.info("Detailseite %s erfolgreich angereichert (%d Bilder).", listing.listing_id, len(enriched.image_urls))
        return enriched
    except Exception as exc:  # noqa: BLE001
        logger.warning("Parsing-Fehler bei Detailseite %s (%s) -> Fallback auf E-Mail-Daten.", listing.listing_id, exc)
        return listing
    finally:
        if cfg.delay_between_requests_sec > 0:
            time.sleep(cfg.delay_between_requests_sec)
