"""Lightweight, browser-free mobile.de JSON client using curl_cffi TLS fingerprinting."""

from __future__ import annotations

import logging
import random
import re
import time
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlparse

from curl_cffi import requests as cffi_requests

from erstwagen_sniper.config import MobileConfig
from erstwagen_sniper.models import CarListing

logger = logging.getLogger(__name__)

MOBILE_JSON_ENDPOINT = "https://m.mobile.de/svc/s/"
_WEB_ONLY_PARAMS = {"ref", "refId"}
_PRICE_DIGITS_RE = re.compile(r"\d+")
_AD_ID_PARAM_RE = re.compile(r"[?&](?:id|adId)=(\d+)")


class MobileRateLimitError(RuntimeError):
    """Raised when mobile.de returns 429 or repeated 401/403 blocks."""


def build_api_url(search_url: str) -> str:
    """Convert a suchen.mobile.de search URL into the m.mobile.de/svc/s/ JSON API URL."""
    parsed = urlparse(search_url.strip())
    pairs = [
        (k, v)
        for k, v in parse_qsl(parsed.query, keep_blank_values=False)
        if k not in _WEB_ONLY_PARAMS
    ]
    query = urlencode(pairs, doseq=True)
    return f"{MOBILE_JSON_ENDPOINT}?{query}" if query else MOBILE_JSON_ENDPOINT


class MobileClient:
    """Direct HTTP client for mobile.de's JSON search endpoint.

    Uses curl_cffi browser TLS impersonation, cookie/session recycling,
    and clean exponential backoff on 401/403/429 responses.
    """

    def __init__(self, config: MobileConfig, proxy_url: str | None = None) -> None:
        self.config = config
        self.api_url = build_api_url(config.search_url)
        self.proxies = {"http": proxy_url, "https": proxy_url} if proxy_url else None
        self._session: cffi_requests.Session | None = None
        self._session_created_at: float = 0.0
        self._consecutive_errors: int = 0

    def _session_expired(self) -> bool:
        if self._session is None:
            return True
        age_seconds = time.monotonic() - self._session_created_at
        return age_seconds >= self.config.session_max_age_minutes * 60

    def refresh_session(self) -> None:
        """Create a fresh curl_cffi session."""
        if self._session is not None:
            try:
                self._session.close()
            except Exception:
                logger.debug("Ignoring error while closing previous mobile.de session")

        logger.info("Initializing fresh mobile.de session (impersonate=%s)", self.config.impersonate)
        session = cffi_requests.Session(impersonate=self.config.impersonate)
        if self.proxies:
            session.proxies = self.proxies

        self._session = session
        self._session_created_at = time.monotonic()

    def _ensure_session(self) -> cffi_requests.Session:
        if self._session_expired():
            self.refresh_session()
        assert self._session is not None
        return self._session

    def compute_backoff_seconds(self, retry_after_header: str | None = None) -> float:
        """Compute exponential backoff with jitter, respecting Retry-After if present."""
        if retry_after_header:
            try:
                parsed = float(retry_after_header)
                if parsed > 0:
                    return min(
                        parsed + random.uniform(1.0, 5.0),
                        float(self.config.max_backoff_seconds),
                    )
            except ValueError:
                pass
        base = min(
            20.0 * (2 ** max(0, self._consecutive_errors - 1)),
            float(self.config.max_backoff_seconds),
        )
        jitter = random.uniform(0.0, min(15.0, base * 0.25))
        return min(base + jitter, float(self.config.max_backoff_seconds))

    def _build_headers(self) -> dict[str, str]:
        headers = {
            "X-Mobile-Client": self.config.mobile_client_header,
            "Accept": "application/json",
        }
        if self.config.accept_language:
            headers["Accept-Language"] = self.config.accept_language
        return headers

    def _request_json(self, url: str, max_retries: int = 3) -> dict[str, Any]:
        last_status: int | None = None

        for attempt in range(1, max_retries + 1):
            session = self._ensure_session()
            try:
                resp = session.get(url, headers=self._build_headers(), timeout=25)
            except Exception as exc:
                self._consecutive_errors += 1
                backoff = self.compute_backoff_seconds()
                logger.warning(
                    "mobile.de network error (attempt %d/%d): %s — backing off %.1fs",
                    attempt,
                    max_retries,
                    exc,
                    backoff,
                )
                if attempt < max_retries:
                    time.sleep(backoff)
                    self.refresh_session()
                continue

            last_status = resp.status_code
            if resp.status_code == 200:
                try:
                    payload = resp.json()
                except Exception as exc:
                    self._consecutive_errors += 1
                    logger.warning(
                        "mobile.de returned non-JSON HTTP 200 (attempt %d/%d): %s",
                        attempt,
                        max_retries,
                        exc,
                    )
                    if attempt < max_retries:
                        time.sleep(self.compute_backoff_seconds())
                        self.refresh_session()
                    continue
                if isinstance(payload, dict):
                    self._consecutive_errors = 0
                    return payload

            if resp.status_code in (401, 403, 429):
                self._consecutive_errors += 1
                backoff = self.compute_backoff_seconds(resp.headers.get("Retry-After"))
                logger.warning(
                    "mobile.de returned HTTP %s (attempt %d/%d) — refreshing session & sleeping %.1fs",
                    resp.status_code,
                    attempt,
                    max_retries,
                    backoff,
                )
                if attempt < max_retries:
                    time.sleep(backoff)
                    self.refresh_session()
                continue

            logger.error("Unexpected mobile.de HTTP %s: %s", resp.status_code, resp.text[:300])
            resp.raise_for_status()

        raise MobileRateLimitError(
            f"mobile.de JSON request failed after {max_retries} attempts (last HTTP status: {last_status})"
        )

    def fetch_newest_listings(self) -> list[CarListing]:
        """Poll the mobile.de JSON endpoint and return parsed CarListing objects."""
        payload = self._request_json(self.api_url)
        raw_items = payload.get("items")
        if not isinstance(raw_items, list):
            return []

        listings: list[CarListing] = []
        for raw in raw_items:
            if not isinstance(raw, dict):
                continue
            parsed = self.parse_listing(raw)
            if parsed is not None:
                listings.append(parsed)
        return listings

    @staticmethod
    def parse_listing(raw: dict[str, Any]) -> CarListing | None:
        """Parse a single item from the m.mobile.de/svc/s/ JSON payload."""
        listing_id = _extract_listing_id(raw)
        if not listing_id:
            return None

        attr = raw.get("attr") if isinstance(raw.get("attr"), dict) else {}
        contact = raw.get("contact") if isinstance(raw.get("contact"), dict) else {}

        title = _clean_text(
            raw.get("title")
            or raw.get("shortTitle")
            or f"{(raw.get('make') or {}).get('localized', '')} {(raw.get('model') or {}).get('localized', '')}"
        )
        if not title:
            title = f"Inserat #{listing_id}"

        sub_title = _clean_text(raw.get("subTitle"))
        price_str = _clean_text(raw.get("p") or _extract_nested_price(raw.get("price")))
        price_eur = _parse_price_eur(price_str)

        zip_code = _clean_text(attr.get("z"))
        city = _clean_text(attr.get("loc"))
        location = " ".join(part for part in (zip_code, city) if part)

        dealer_name = _clean_text(contact.get("name"))
        seller_type = _clean_text(raw.get("st") or contact.get("type"))
        dealer_rating = _extract_dealer_rating(contact)

        raw_url = _clean_text(raw.get("url"))
        if raw_url.startswith("http"):
            url = raw_url
        elif raw_url.startswith("/"):
            url = f"https://suchen.mobile.de{raw_url}"
        else:
            url = f"https://suchen.mobile.de/fahrzeuge/details.html?id={listing_id}"

        photo_url = _extract_photo_url(raw)
        created_ts = _parse_int(raw.get("created"))

        return CarListing(
            listing_id=listing_id,
            title=title,
            sub_title=sub_title,
            price=price_str,
            price_eur=price_eur,
            mileage=_clean_text(attr.get("ml")),
            first_registration=_clean_text(attr.get("fr")),
            power=_clean_text(attr.get("pw")),
            fuel=_clean_text(attr.get("ft")),
            transmission=_clean_text(attr.get("tr")),
            hu=_clean_text(attr.get("gi")),
            location=location,
            seller_type=seller_type,
            dealer_name=dealer_name,
            dealer_rating=dealer_rating,
            url=url,
            photo_url=photo_url,
            created_ts=created_ts,
        )

    def close(self) -> None:
        if self._session is not None:
            try:
                self._session.close()
            except Exception:
                logger.debug("Ignoring error while closing mobile.de session")
            self._session = None


def _clean_text(value: Any) -> str:
    if value is None:
        return ""
    return " ".join(str(value).replace("\u00a0", " ").split()).strip()


def _parse_int(value: Any) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _extract_nested_price(price_obj: Any) -> str:
    if isinstance(price_obj, dict):
        for key in ("gross", "grs", "formatted", "amount"):
            val = price_obj.get(key)
            if isinstance(val, dict):
                val = val.get("localized") or val.get("amount")
            if val:
                return str(val)
    elif price_obj is not None:
        return str(price_obj)
    return ""


def _parse_price_eur(price_str: str) -> int | None:
    if not price_str:
        return None
    # Remove decimal comma part if present (e.g. "2.488,00 €" -> "2.488")
    whole = price_str.split(",")[0]
    digits = "".join(_PRICE_DIGITS_RE.findall(whole))
    if not digits:
        return None
    try:
        return int(digits)
    except ValueError:
        return None


def _extract_listing_id(raw: dict[str, Any]) -> str:
    for key in ("id", "adId", "listingId"):
        val = raw.get(key)
        if val is not None and str(val).strip():
            return str(val).strip()

    for url_candidate in (raw.get("url"), raw.get("detailUrl")):
        if isinstance(url_candidate, str):
            m = _AD_ID_PARAM_RE.search(url_candidate)
            if m:
                return m.group(1)

    finance_plans = raw.get("financePlans")
    if isinstance(finance_plans, list):
        for plan in finance_plans:
            if isinstance(plan, dict) and isinstance(plan.get("url"), str):
                m = _AD_ID_PARAM_RE.search(plan["url"])
                if m:
                    return m.group(1)

    return ""


def _extract_dealer_rating(contact: dict[str, Any]) -> str:
    rating = contact.get("rating")
    if not isinstance(rating, dict):
        return ""
    score = rating.get("scoreLocalized") or rating.get("score")
    count = rating.get("totalCount") or rating.get("count")
    if score is None:
        return ""
    if count:
        return f"{score}★ ({count})"
    return f"{score}★"


def _normalize_image_url(raw_url: str) -> str | None:
    url = raw_url.strip()
    if not url:
        return None
    if url.startswith("//"):
        url = f"https:{url}"
    elif not url.startswith("http"):
        url = f"https://{url.lstrip('/')}"
    if "img.classistatic.de" in url and "rule=" not in url:
        sep = "&" if "?" in url else "?"
        url = f"{url}{sep}rule=mo-1024.jpg"
    return url


def _extract_photo_url(raw: dict[str, Any]) -> str | None:
    images = raw.get("images")
    if isinstance(images, list):
        for img in images:
            if isinstance(img, str):
                norm = _normalize_image_url(img)
                if norm:
                    return norm
            elif isinstance(img, dict):
                for key in ("xxxl", "xxl", "xl", "l", "m", "uri", "url", "src"):
                    val = img.get(key)
                    if isinstance(val, str) and val.strip():
                        norm = _normalize_image_url(val)
                        if norm:
                            return norm

    single = raw.get("image") or raw.get("previewImage")
    if isinstance(single, dict):
        for key in ("xxxl", "xxl", "xl", "l", "m", "uri", "url", "src"):
            val = single.get(key)
            if isinstance(val, str) and val.strip():
                norm = _normalize_image_url(val)
                if norm:
                    return norm
    elif isinstance(single, str):
        return _normalize_image_url(single)

    return None
