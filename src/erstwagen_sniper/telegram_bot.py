"""Telegram notification sender for new mobile.de car listings."""

from __future__ import annotations

import html
import logging

import httpx

from erstwagen_sniper.models import CarListing

logger = logging.getLogger(__name__)


class TelegramNotifier:
    """Sends rich HTML photo alerts for new mobile.de listings via Telegram Bot API."""

    def __init__(self, bot_token: str, chat_id: str, timeout: float = 15.0) -> None:
        self.bot_token = bot_token
        self.chat_id = chat_id
        self.timeout = timeout
        self._api_base = f"https://api.telegram.org/bot{bot_token}"

    def format_caption(self, car: CarListing) -> str:
        """Build a concise HTML message (<= 1024 chars for Telegram photo captions)."""
        e = html.escape

        lines = [
            "🚗 <b>NEUES AUTO AUF MOBILE.DE</b>",
            f"<b>{e(car.title)}</b>",
        ]
        if car.sub_title:
            lines.append(f"<i>{e(_truncate(car.sub_title, 160))}</i>")

        facts_1 = [
            f"💶 <b>{e(car.price or 'k. A.')}</b>",
            f"🛣 {e(car.mileage or 'k. A.')}",
            f"📅 EZ {e(car.first_registration or 'k. A.')}",
        ]
        lines.append(" · ".join(facts_1))

        facts_2 = [
            part
            for part in (
                f"⚡ {e(car.power)}" if car.power else "",
                f"⛽ {e(car.fuel)}" if car.fuel else "",
                f"⚙️ {e(car.transmission)}" if car.transmission else "",
            )
            if part
        ]
        if facts_2:
            lines.append(" · ".join(facts_2))

        if car.hu:
            lines.append(f"🔧 HU: {e(car.hu)}")

        loc_parts = [p for p in (car.location, car.dealer_name) if p]
        if loc_parts:
            loc_line = " · ".join(e(p) for p in loc_parts)
            if car.dealer_rating:
                loc_line = f"{loc_line} ({e(car.dealer_rating)})"
            lines.append(f"📍 {loc_line}")

        lines.append("")
        lines.append(f'🔗 <a href="{e(car.url, quote=True)}">Direkt zum mobile.de-Inserat</a>')

        caption = "\n".join(lines)
        if len(caption) > 1020:
            caption = caption[:1019] + "…"
        return caption

    def send_alert(self, car: CarListing) -> bool:
        """Send a photo alert to Telegram, falling back to sendMessage if photo upload fails."""
        if not self.bot_token or not self.chat_id:
            logger.warning("Telegram credentials missing — skipping send for listing %s.", car.listing_id)
            return False

        caption = self.format_caption(car)

        with httpx.Client(timeout=self.timeout) as client:
            if car.photo_url:
                resp = client.post(
                    f"{self._api_base}/sendPhoto",
                    json={
                        "chat_id": self.chat_id,
                        "photo": car.photo_url,
                        "caption": caption,
                        "parse_mode": "HTML",
                    },
                )
                if resp.is_success:
                    return True
                logger.warning(
                    "Telegram sendPhoto failed (HTTP %s: %s) — falling back to sendMessage.",
                    resp.status_code,
                    resp.text[:200],
                )

            fallback_resp = client.post(
                f"{self._api_base}/sendMessage",
                json={
                    "chat_id": self.chat_id,
                    "text": caption,
                    "parse_mode": "HTML",
                    "disable_web_page_preview": False,
                },
            )
            if not fallback_resp.is_success:
                logger.error(
                    "Telegram sendMessage failed (HTTP %s): %s",
                    fallback_resp.status_code,
                    fallback_resp.text[:200],
                )
                return False
            return True

    def send_test_message(self) -> bool:
        """Send a short test message to verify Telegram bot token and chat ID."""
        if not self.bot_token or not self.chat_id:
            logger.error("TELEGRAM_BOT_TOKEN oder TELEGRAM_CHAT_ID fehlt in .env")
            return False

        text = (
            "✅ <b>Erstwagen-Sniper (mobile.de JSON-Poller) aktiv!</b>\n"
            "Prüft alle 5 Minuten auf neue Autos und meldet sie sofort hier."
        )
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(
                f"{self._api_base}/sendMessage",
                json={
                    "chat_id": self.chat_id,
                    "text": text,
                    "parse_mode": "HTML",
                },
            )
            if not resp.is_success:
                logger.error("Telegram test message failed (HTTP %s): %s", resp.status_code, resp.text[:200])
                return False
            return True


def _truncate(text: str, max_len: int) -> str:
    clean = " ".join(text.split())
    if len(clean) <= max_len:
        return clean
    return clean[: max_len - 1].rstrip() + "…"
