from __future__ import annotations

import email
import imaplib
import logging
import re
from datetime import datetime, timedelta, timezone
from email.header import decode_header
from email.message import Message
from typing import Optional
from urllib.parse import parse_qs, unquote, urlparse

from bs4 import BeautifulSoup, Tag

from src.config import GmailConfig, SecretsConfig
from src.models import Listing

logger = logging.getLogger(__name__)

# IMAP erfordert englische Monatskürzel unabhängig von der System-Locale
_IMAP_MONTHS = [
    "Jan", "Feb", "Mar", "Apr", "May", "Jun",
    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
]

# Muster zur Extraktion der mobile.de Inserats-ID aus direkten oder Tracking-URLs
_ID_PATTERNS = [
    re.compile(r"[?&]id=(\d{6,20})(?:&|$)", re.IGNORECASE),
    re.compile(r"/(\d{6,20})\.html", re.IGNORECASE),
    re.compile(r"details\.html[^\"']*?(?:id=|%3Fid%3D)(\d{6,20})", re.IGNORECASE),
    re.compile(r"adId=(\d{6,20})", re.IGNORECASE),
]

_PRICE_RE = re.compile(
    r"(?:(?:€|EUR)\s*([0-9]{1,3}(?:[.\s\u00a0][0-9]{3})+|[0-9]{3,6})|([0-9]{1,3}(?:[.\s\u00a0][0-9]{3})+|[0-9]{3,6})\s*(?:€|EUR))",
    re.IGNORECASE,
)
_KM_RE = re.compile(r"([0-9]{1,3}(?:[.\s\u00a0][0-9]{3})+|[0-9]{3,6})\s*km\b", re.IGNORECASE)
_EZ_RE = re.compile(r"(?:EZ\s*)?(0[1-9]|1[0-2])/(19[89]\d|20[0-2]\d)\b", re.IGNORECASE)
_YEAR_RE = re.compile(r"\bEZ\s*(19[89]\d|20[0-2]\d)\b", re.IGNORECASE)
_POWER_BOTH_RE = re.compile(r"(\d{2,3})\s*kW\s*\((\d{2,4})\s*PS\)", re.IGNORECASE)
_PS_RE = re.compile(r"\b(\d{2,4})\s*PS\b", re.IGNORECASE)
_KW_RE = re.compile(r"\b(\d{2,3})\s*kW\b", re.IGNORECASE)
_LOCATION_RE = re.compile(r"\b(?:DE[-\s]?)?(\d{5})\s+([A-ZÄÖÜ][A-Za-zÄÖÜäöüß\-\s/]{2,35})")
_HU_RE = re.compile(r"\bHU\s*(?:neu|(0[1-9]|1[0-2])/(20[2-3]\d))", re.IGNORECASE)

_FUEL_KEYWORDS = [
    ("plug-in-hybrid", "Plug-in-Hybrid"),
    ("hybrid", "Hybrid"),
    ("benzin", "Benzin"),
    ("diesel", "Diesel"),
    ("elektro", "Elektro"),
    ("autogas", "Autogas (LPG)"),
    ("lpg", "Autogas (LPG)"),
    ("erdgas", "Erdgas (CNG)"),
    ("cng", "Erdgas (CNG)"),
]

_TRANSMISSION_KEYWORDS = [
    ("schaltgetriebe", "Schaltgetriebe"),
    ("halbautomatik", "Halbautomatik"),
    ("automatik", "Automatik"),
]

_GENERIC_LINK_TEXTS = {
    "zum inserat",
    "inserat ansehen",
    "details",
    "mehr erfahren",
    "jetzt ansehen",
    "angebot ansehen",
    "weiter",
    "hier klicken",
}

_SKIP_IMAGE_SUBSTRINGS = (
    "logo",
    "icon",
    "pixel",
    "spacer",
    "tracking",
    "beacon",
    "badge",
    "button",
    "rating",
    "star",
    "arrow",
    "facebook",
    "instagram",
    "twitter",
    "youtube",
    "appstore",
    "googleplay",
    "playstore",
    ".svg",
    ".gif",
    "1x1",
)


def extract_listing_id_from_url(url: str) -> Optional[str]:
    """Extrahiert die numerische mobile.de Inserats-ID aus einer URL (inkl. Redirect-URLs)."""
    if not url:
        return None
    candidates = [url, unquote(url)]
    parsed = urlparse(url)
    qs = parse_qs(parsed.query)
    for values in qs.values():
        for val in values:
            candidates.append(val)
            candidates.append(unquote(val))

    for candidate in candidates:
        lower = candidate.lower()
        if "mobile.de" not in lower and "classistatic" not in lower and "details.html" not in lower and "adid=" not in lower:
            # Nur prüfen, wenn die ursprüngliche URL bereits zu mobile.de gehört
            if "mobile.de" not in url.lower():
                continue
        for pattern in _ID_PATTERNS:
            match = pattern.search(candidate)
            if match:
                return match.group(1)
    return None


def canonical_listing_url(listing_id: str) -> str:
    return f"https://suchen.mobile.de/fahrzeuge/details.html?id={listing_id}"


def upgrade_mobile_image_url(url: str) -> str:
    """Ersetzt kleine Thumbnail-Regeln bei mobile.de/classistatic-Bildern durch hochauflösende Varianten."""
    if not url:
        return url
    upgraded = re.sub(r"rule=mo-\d+\.jpg", "rule=mo-1024.jpg", url, flags=re.IGNORECASE)
    upgraded = re.sub(r"rule=mo-\d+\.webp", "rule=mo-1024.webp", upgraded, flags=re.IGNORECASE)
    upgraded = re.sub(r"\$_\d+\.(JPG|JPEG|PNG|WEBP)", "$_57.JPG", upgraded, flags=re.IGNORECASE)
    return upgraded


def _is_valid_car_image_url(url: str) -> bool:
    if not url or not url.startswith(("http://", "https://")):
        return False
    lower = url.lower()
    if any(skip in lower for skip in _SKIP_IMAGE_SUBSTRINGS):
        return False
    # Bekannte Bild-CDNs von mobile.de / eBay Kleinanzeigen oder direkte Bild-Endungen
    if any(host in lower for host in ("classistatic.de", "ebayimg.com", "mobile.de")):
        return True
    if re.search(r"\.(jpe?g|png|webp)(\?|$)", lower):
        return True
    return False


def _parse_int(raw: str) -> Optional[int]:
    digits = re.sub(r"[^\d]", "", raw)
    return int(digits) if digits else None


def _extract_fields_from_text(text: str) -> dict:
    """Extrahiert Preis, km, EZ, Leistung, Kraftstoff, Getriebe, Standort & HU aus Freitext."""
    normalized = re.sub(r"[\u00a0\u202f]+", " ", text)
    normalized = re.sub(r"\s+", " ", normalized).strip()
    lower = normalized.lower()

    price_eur: Optional[int] = None
    for m in _PRICE_RE.finditer(normalized):
        val = _parse_int(m.group(1) or m.group(2) or "")
        if val and 300 <= val <= 500000:
            price_eur = val
            break

    mileage_km: Optional[int] = None
    km_match = _KM_RE.search(normalized)
    if km_match:
        val = _parse_int(km_match.group(1))
        if val is not None and 0 <= val <= 1500000:
            mileage_km = val

    first_registration: Optional[str] = None
    registration_year: Optional[int] = None
    ez_match = _EZ_RE.search(normalized)
    if ez_match:
        first_registration = f"{ez_match.group(1)}/{ez_match.group(2)}"
        registration_year = int(ez_match.group(2))
    else:
        y_match = _YEAR_RE.search(normalized)
        if y_match:
            first_registration = y_match.group(1)
            registration_year = int(y_match.group(1))

    power_kw: Optional[int] = None
    power_ps: Optional[int] = None
    both_match = _POWER_BOTH_RE.search(normalized)
    if both_match:
        power_kw = int(both_match.group(1))
        power_ps = int(both_match.group(2))
    else:
        ps_match = _PS_RE.search(normalized)
        if ps_match:
            power_ps = int(ps_match.group(1))
            power_kw = round(power_ps / 1.35962)
        kw_match = _KW_RE.search(normalized)
        if kw_match and power_kw is None:
            power_kw = int(kw_match.group(1))
            power_ps = round(power_kw * 1.35962)

    fuel: Optional[str] = None
    for kw, label in _FUEL_KEYWORDS:
        if kw in lower:
            fuel = label
            break

    transmission: Optional[str] = None
    for kw, label in _TRANSMISSION_KEYWORDS:
        if kw in lower:
            transmission = label
            break

    location: Optional[str] = None
    loc_match = _LOCATION_RE.search(normalized)
    if loc_match:
        city = loc_match.group(2).strip(" ,;-|")
        location = f"{loc_match.group(1)} {city}"

    hu_until: Optional[str] = None
    hu_match = _HU_RE.search(normalized)
    if hu_match:
        hu_until = "Neu" if "neu" in hu_match.group(0).lower() else f"{hu_match.group(1)}/{hu_match.group(2)}"

    seller_type: Optional[str] = None
    if "privatanbieter" in lower or "privatverkauf" in lower:
        seller_type = "Privat"
    elif "händler" in lower or "autohaus" in lower or "gmbh" in lower:
        seller_type = "Händler"

    return {
        "price_eur": price_eur,
        "mileage_km": mileage_km,
        "first_registration": first_registration,
        "registration_year": registration_year,
        "power_kw": power_kw,
        "power_ps": power_ps,
        "fuel": fuel,
        "transmission": transmission,
        "location": location,
        "hu_until": hu_until,
        "seller_type": seller_type,
    }


def _find_card_container(anchor: Tag, target_id: str) -> Tag:
    """Wandert im DOM nach oben bis zum größten Container, der nur dieses eine Inserat enthält."""
    best = anchor
    current = anchor.parent
    depth = 0
    while isinstance(current, Tag) and current.name not in ("body", "html", "[document]") and depth < 8:
        ids_in_subtree = set()
        for a in current.find_all("a", href=True):
            lid = extract_listing_id_from_url(str(a["href"]))
            if lid:
                ids_in_subtree.add(lid)
        if ids_in_subtree == {target_id}:
            best = current
            current = current.parent
            depth += 1
        else:
            break
    return best


def _extract_title_from_card(card: Tag, anchors: list[Tag]) -> str:
    """Wählt den aussagekräftigsten Fahrzeugtitel aus Überschriften oder Links der Karte."""
    candidates: list[str] = []
    for tag in card.find_all(["h1", "h2", "h3", "h4", "strong", "b"]):
        txt = " ".join(tag.get_text(" ", strip=True).split())
        if len(txt) >= 5 and txt.lower() not in _GENERIC_LINK_TEXTS and not _PRICE_RE.fullmatch(txt):
            candidates.append(txt)

    for a in anchors:
        txt = " ".join(a.get_text(" ", strip=True).split())
        if len(txt) >= 5 and txt.lower() not in _GENERIC_LINK_TEXTS and not _PRICE_RE.fullmatch(txt):
            candidates.append(txt)

    if candidates:
        # Bevorzuge Texte, die Buchstaben enthalten und nicht nur Zahlen/Preis sind
        scored = [c for c in candidates if re.search(r"[A-Za-zÄÖÜäöüß]{2,}", c)]
        if scored:
            # Meist ist der erste sinnvolle Titel oder der längste (bis ~100 Zeichen) der Fahrzeugname
            return max(scored[:5], key=lambda s: min(len(s), 100))[:140]

    # Fallback: erste Textzeile der Karte
    first_line = next((line.strip() for line in card.get_text("\n").splitlines() if len(line.strip()) >= 5), "")
    return first_line[:140] or "Unbekanntes Fahrzeug"


def parse_mobile_email_html(html: str, email_subject: str = "") -> list[Listing]:
    """Parst eine mobile.de Suchauftrags-E-Mail (HTML) und liefert alle enthaltenen Inserate."""
    soup = BeautifulSoup(html, "html.parser")
    anchors_by_id: dict[str, list[Tag]] = {}

    for a in soup.find_all("a", href=True):
        lid = extract_listing_id_from_url(str(a["href"]))
        if lid:
            anchors_by_id.setdefault(lid, []).append(a)

    listings: list[Listing] = []
    for lid, anchors in anchors_by_id.items():
        # Besten Container für diese ID finden
        cards = [_find_card_container(a, lid) for a in anchors]
        card = max(cards, key=lambda c: len(c.get_text(" ", strip=True)))
        card_text = " ".join(card.get_text(" ", strip=True).split())

        title = _extract_title_from_card(card, anchors)
        fields = _extract_fields_from_text(card_text)

        image_urls: list[str] = []
        seen_imgs: set[str] = set()
        for img in card.find_all("img", src=True):
            src = upgrade_mobile_image_url(str(img["src"]).strip())
            if _is_valid_car_image_url(src) and src not in seen_imgs:
                seen_imgs.add(src)
                image_urls.append(src)

        listings.append(
            Listing(
                listing_id=lid,
                url=canonical_listing_url(lid),
                title=title,
                price_eur=fields["price_eur"],
                mileage_km=fields["mileage_km"],
                first_registration=fields["first_registration"],
                registration_year=fields["registration_year"],
                power_ps=fields["power_ps"],
                power_kw=fields["power_kw"],
                fuel=fields["fuel"],
                transmission=fields["transmission"],
                location=fields["location"],
                seller_type=fields["seller_type"],
                hu_until=fields["hu_until"],
                raw_snippet=card_text[:1500],
                image_urls=image_urls,
                email_subject=email_subject,
            )
        )

    return listings


def parse_mobile_email_text(text: str, email_subject: str = "") -> list[Listing]:
    """Fallback-Parser für reine Text-E-Mails ohne HTML-Teil."""
    url_re = re.compile(r"https?://[^\s<>\"']+", re.IGNORECASE)
    found: dict[str, Listing] = {}
    for match in url_re.finditer(text):
        url = match.group(0).rstrip(").,;")
        lid = extract_listing_id_from_url(url)
        if not lid or lid in found:
            continue
        start = max(0, match.start() - 350)
        end = min(len(text), match.end() + 350)
        snippet = " ".join(text[start:end].split())
        fields = _extract_fields_from_text(snippet)
        found[lid] = Listing(
            listing_id=lid,
            url=canonical_listing_url(lid),
            title=email_subject or f"mobile.de Inserat {lid}",
            price_eur=fields["price_eur"],
            mileage_km=fields["mileage_km"],
            first_registration=fields["first_registration"],
            registration_year=fields["registration_year"],
            power_ps=fields["power_ps"],
            power_kw=fields["power_kw"],
            fuel=fields["fuel"],
            transmission=fields["transmission"],
            location=fields["location"],
            seller_type=fields["seller_type"],
            hu_until=fields["hu_until"],
            raw_snippet=snippet,
            email_subject=email_subject,
        )
    return list(found.values())


def _decode_mime_header(raw_value: Optional[str]) -> str:
    if not raw_value:
        return ""
    parts = []
    for chunk, charset in decode_header(raw_value):
        if isinstance(chunk, bytes):
            parts.append(chunk.decode(charset or "utf-8", errors="replace"))
        else:
            parts.append(chunk)
    return "".join(parts).strip()


def _extract_email_bodies(msg: Message) -> tuple[str, str]:
    """Liefert (html_body, plain_body) aus einer MIME-Nachricht."""
    html_parts: list[str] = []
    plain_parts: list[str] = []

    if msg.is_multipart():
        for part in msg.walk():
            content_type = part.get_content_type()
            disposition = str(part.get("Content-Disposition") or "").lower()
            if "attachment" in disposition:
                continue
            payload = part.get_payload(decode=True)
            if not payload:
                continue
            charset = part.get_content_charset() or "utf-8"
            decoded = payload.decode(charset, errors="replace")
            if content_type == "text/html":
                html_parts.append(decoded)
            elif content_type == "text/plain":
                plain_parts.append(decoded)
    else:
        payload = msg.get_payload(decode=True)
        if payload:
            charset = msg.get_content_charset() or "utf-8"
            decoded = payload.decode(charset, errors="replace")
            if msg.get_content_type() == "text/html":
                html_parts.append(decoded)
            else:
                plain_parts.append(decoded)

    return "\n".join(html_parts), "\n".join(plain_parts)


def fetch_listings_from_gmail(gmail_cfg: GmailConfig, secrets: SecretsConfig) -> list[Listing]:
    """Ruft aktuelle mobile.de Suchauftrags-Mails per Gmail IMAP ab und extrahiert Inserate."""
    if not secrets.gmail_address or not secrets.gmail_app_password:
        raise ValueError("GMAIL_ADDRESS und GMAIL_APP_PASSWORD müssen als Secrets/Env gesetzt sein.")

    listings_by_id: dict[str, Listing] = {}
    logger.info("Verbinde mit Gmail IMAP (%s:%s) für %s ...", gmail_cfg.imap_host, gmail_cfg.imap_port, secrets.gmail_address)

    with imaplib.IMAP4_SSL(gmail_cfg.imap_host, gmail_cfg.imap_port) as imap:
        imap.login(secrets.gmail_address, secrets.gmail_app_password)
        status, _ = imap.select(gmail_cfg.mailbox, readonly=not gmail_cfg.mark_as_read)
        if status != "OK":
            raise RuntimeError(f"IMAP-Postfach '{gmail_cfg.mailbox}' konnte nicht geöffnet werden.")

        criteria: list[str] = []
        if gmail_cfg.sender_filter:
            criteria.extend(["FROM", f'"{gmail_cfg.sender_filter}"'])
        if gmail_cfg.lookback_days > 0:
            since_dt = datetime.now(timezone.utc) - timedelta(days=gmail_cfg.lookback_days)
            since_str = f"{since_dt.day:02d}-{_IMAP_MONTHS[since_dt.month - 1]}-{since_dt.year}"
            criteria.extend(["SINCE", since_str])
        else:
            criteria.append("UNSEEN")

        status, data = imap.search(None, *criteria)
        if status != "OK" or not data or not data[0]:
            logger.info("Keine passenden mobile.de E-Mails gefunden.")
            return []

        msg_ids = data[0].split()
        # Neueste zuerst, begrenzt auf max_emails_per_run
        msg_ids = msg_ids[-gmail_cfg.max_emails_per_run :][::-1]
        logger.info("%d mobile.de E-Mail(s) im Zeitfenster gefunden.", len(msg_ids))

        for msg_id in msg_ids:
            fetch_cmd = "(RFC822)" if gmail_cfg.mark_as_read else "(BODY.PEEK[])"
            status, msg_data = imap.fetch(msg_id, fetch_cmd)
            if status != "OK" or not msg_data:
                continue

            raw_bytes = None
            for part in msg_data:
                if isinstance(part, tuple) and len(part) >= 2:
                    raw_bytes = part[1]
                    break
            if not raw_bytes:
                continue

            msg = email.message_from_bytes(raw_bytes)
            subject = _decode_mime_header(msg.get("Subject"))
            html_body, plain_body = _extract_email_bodies(msg)

            extracted = parse_mobile_email_html(html_body, email_subject=subject) if html_body else []
            if not extracted and plain_body:
                extracted = parse_mobile_email_text(plain_body, email_subject=subject)

            for item in extracted:
                if item.listing_id not in listings_by_id:
                    listings_by_id[item.listing_id] = item

    logger.info("Insgesamt %d eindeutige Inserate aus Gmail extrahiert.", len(listings_by_id))
    return list(listings_by_id.values())
