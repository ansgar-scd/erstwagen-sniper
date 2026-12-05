from __future__ import annotations

import html
import logging
from typing import Optional

import requests

from src.ai_evaluator import DownloadedImage
from src.config import SecretsConfig
from src.models import AIEvaluation, Listing

logger = logging.getLogger(__name__)

_TELEGRAM_API_BASE = "https://api.telegram.org/bot{token}/{method}"
_MAX_CAPTION_LEN = 1020


def _fmt_number(val: Optional[int], suffix: str) -> str:
    if val is None:
        return "k. A."
    return f"{val:,} {suffix}".replace(",", ".")


def format_telegram_message(listing: Listing, evaluation: AIEvaluation) -> str:
    """Erstellt eine kompakte, glasklare Kaufempfehlung im Telegram-HTML-Format."""
    title = html.escape(evaluation.identified_vehicle or listing.title)
    price_str = _fmt_number(listing.price_eur, "€")
    km_str = _fmt_number(listing.mileage_km, "km")
    ez_str = html.escape(listing.first_registration or (str(listing.registration_year) if listing.registration_year else "k. A."))
    ps_str = f"{listing.power_ps} PS" if listing.power_ps else "k. A."
    meta_extra = " · ".join(
        html.escape(x)
        for x in [listing.fuel, listing.transmission, listing.location]
        if x
    )

    robustness = html.escape(evaluation.robustness_summary.strip())
    price_verdict = html.escape(evaluation.price_verdict.strip())
    aesthetics = html.escape(evaluation.aesthetics_verdict.strip())
    url = html.escape(listing.url, quote=True)

    lines = [
        f"🎯 <b>ERSTWAGEN-TREFFER ({evaluation.overall_score:.1f}/10)</b>",
        f"<b>{title}</b>",
        f"💶 <b>{price_str}</b> · 🛣 {km_str} · 📅 EZ {ez_str} · ⚡ {ps_str}",
    ]
    if meta_extra:
        lines.append(f"📍 {meta_extra}")

    lines.extend(
        [
            "",
            f"🔧 <b>Robustheit &amp; Kosten ({evaluation.robustness_score}/10):</b>",
            robustness,
            "",
            f"💰 <b>Preis-Urteil ({evaluation.price_score}/10):</b>",
            price_verdict,
            "",
            f"✨ <b>Optik &amp; Zustand ({evaluation.aesthetics_score}/10):</b>",
            aesthetics,
            "",
            f'🔗 <a href="{url}">Direkt zum mobile.de-Inserat</a>',
        ]
    )
    return "\n".join(lines)


def _post_telegram(token: str, method: str, data: dict, files: Optional[dict] = None) -> dict:
    url = _TELEGRAM_API_BASE.format(token=token, method=method)
    resp = requests.post(url, data=data, files=files, timeout=20)
    resp.raise_for_status()
    payload = resp.json()
    if not payload.get("ok"):
        raise RuntimeError(f"Telegram API Fehler ({method}): {payload}")
    return payload


def send_telegram_alert(
    listing: Listing,
    evaluation: AIEvaluation,
    secrets: SecretsConfig,
    downloaded_images: Optional[list[DownloadedImage]] = None,
) -> None:
    """Sendet das beste Foto + kompakte Kaufempfehlung an Telegram (mit sauberem Fallback)."""
    if not secrets.telegram_bot_token or not secrets.telegram_chat_id:
        raise ValueError("TELEGRAM_BOT_TOKEN und TELEGRAM_CHAT_ID müssen als Secrets/Env gesetzt sein.")

    message_html = format_telegram_message(listing, evaluation)
    best_img: Optional[DownloadedImage] = None
    if downloaded_images:
        idx = min(max(evaluation.best_image_index, 0), len(downloaded_images) - 1)
        best_img = downloaded_images[idx]

    # Falls Nachricht unter 1020 Zeichen liegt -> direkt als Foto-Caption senden
    if best_img is not None and len(message_html) <= _MAX_CAPTION_LEN:
        try:
            ext = "jpg" if "jpeg" in best_img.mime_type else best_img.mime_type.split("/")[-1]
            _post_telegram(
                secrets.telegram_bot_token,
                "sendPhoto",
                data={
                    "chat_id": secrets.telegram_chat_id,
                    "caption": message_html,
                    "parse_mode": "HTML",
                },
                files={"photo": (f"car.{ext}", best_img.data, best_img.mime_type)},
            )
            logger.info("Telegram-Alert mit Foto für Inserat %s gesendet.", listing.listing_id)
            return
        except Exception as exc:  # noqa: BLE001
            logger.warning("sendPhoto fehlgeschlagen (%s) — weiche auf Textnachricht aus.", exc)

    # Falls Nachricht länger als 1020 Zeichen: erst Foto, direkt danach vollständige Analyse
    if best_img is not None and len(message_html) > _MAX_CAPTION_LEN:
        try:
            ext = "jpg" if "jpeg" in best_img.mime_type else best_img.mime_type.split("/")[-1]
            short_caption = f"🎯 <b>ERSTWAGEN-TREFFER ({evaluation.overall_score:.1f}/10)</b> — {html.escape(listing.title)}"
            _post_telegram(
                secrets.telegram_bot_token,
                "sendPhoto",
                data={
                    "chat_id": secrets.telegram_chat_id,
                    "caption": short_caption[:_MAX_CAPTION_LEN],
                    "parse_mode": "HTML",
                },
                files={"photo": (f"car.{ext}", best_img.data, best_img.mime_type)},
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Vorab-Foto fehlgeschlagen (%s) — sende nur Text.", exc)

    _post_telegram(
        secrets.telegram_bot_token,
        "sendMessage",
        data={
            "chat_id": secrets.telegram_chat_id,
            "text": message_html,
            "parse_mode": "HTML",
            "disable_web_page_preview": False,
        },
    )
    logger.info("Telegram-Textalert für Inserat %s gesendet.", listing.listing_id)


def send_test_message(secrets: SecretsConfig) -> None:
    """Sendet eine kurze Testnachricht zur Verifizierung von Bot-Token und Chat-ID."""
    if not secrets.telegram_bot_token or not secrets.telegram_chat_id:
        raise ValueError("TELEGRAM_BOT_TOKEN und TELEGRAM_CHAT_ID müssen als Secrets/Env gesetzt sein.")
    _post_telegram(
        secrets.telegram_bot_token,
        "sendMessage",
        data={
            "chat_id": secrets.telegram_chat_id,
            "text": "✅ <b>Erstwagen-Sniper Testlauf erfolgreich!</b>\nTelegram-Verbindung steht — der Sniper ist einsatzbereit.",
            "parse_mode": "HTML",
        },
    )
    logger.info("Telegram-Testnachricht erfolgreich versendet.")
