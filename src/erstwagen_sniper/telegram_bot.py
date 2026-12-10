"""Telegram notification sender for new mobile.de car listings."""

from __future__ import annotations

import html
import logging
import threading
import time
from typing import Any

import httpx

from erstwagen_sniper.models import CarListing

logger = logging.getLogger(__name__)


def format_waskannstdu_message(poll_interval_seconds: int = 300) -> str:
    """Return a short, easy-to-read German explanation for the /waskannstdu command."""
    minutes = max(1, round(poll_interval_seconds / 60))
    return (
        "🚗 <b>Hallo! Ich bin der Erstwagen-Sniper.</b>\n\n"
        f"Ich checke automatisch <b>alle {minutes} Minuten</b> auf mobile.de, ob unter "
        "folgenden Kriterien ein neues Auto veröffentlicht wird — und gebe dir sofort "
        "mit Foto, Eckdaten und Direktlink Bescheid:\n\n"
        "• 💶 <b>Preis:</b> bis 2.500 €\n"
        "• 🛣 <b>Kilometerstand:</b> bis 160.000 km\n"
        "• ⚙️ <b>Getriebe:</b> Automatik &amp; Halbautomatik\n"
        "• 📍 <b>Standort:</b> 150 km Umkreis um Bedburg (NRW)\n"
        "• 🏢 <b>Anbieter:</b> nur Händler\n"
        "• 🔧 <b>HU / TÜV:</b> mind. 12 Monate gültig\n"
        "• ✅ <b>Zustand:</b> unbeschädigt &amp; fahrtauglich\n"
        "• 💺 <b>Sitzplätze:</b> ab 4 Sitzen\n\n"
        "Du musst nichts weiter tun — sobald ein neues passendes Auto online geht, "
        "melde ich mich sofort hier!"
    )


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

    def send_text(self, text: str, chat_id: str | int | None = None) -> bool:
        """Send an HTML text message to the specified chat_id (defaults to configured chat_id)."""
        target_chat = str(chat_id) if chat_id is not None else self.chat_id
        if not self.bot_token or not target_chat:
            logger.error("TELEGRAM_BOT_TOKEN oder TELEGRAM_CHAT_ID fehlt in .env")
            return False

        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(
                f"{self._api_base}/sendMessage",
                json={
                    "chat_id": target_chat,
                    "text": text,
                    "parse_mode": "HTML",
                    "disable_web_page_preview": True,
                },
            )
            if not resp.is_success:
                logger.error(
                    "Telegram sendMessage failed (HTTP %s): %s",
                    resp.status_code,
                    resp.text[:200],
                )
                return False
            return True

    def register_commands(self) -> bool:
        """Register bot commands in Telegram's command menu."""
        if not self.bot_token:
            return False
        try:
            with httpx.Client(timeout=self.timeout) as client:
                resp = client.post(
                    f"{self._api_base}/setMyCommands",
                    json={
                        "commands": [
                            {
                                "command": "waskannstdu",
                                "description": "Erklärt kurz, wie der Bot funktioniert und wonach er sucht",
                            }
                        ]
                    },
                )
                return resp.is_success
        except Exception as exc:
            logger.warning("Could not register Telegram commands: %s", exc)
            return False

    def send_test_message(self) -> bool:
        """Send a short test message to verify Telegram bot token and chat ID."""
        text = (
            "✅ <b>Erstwagen-Sniper (mobile.de JSON-Poller) aktiv!</b>\n"
            "Prüft alle 5 Minuten auf neue Autos und meldet sie sofort hier."
        )
        return self.send_text(text)


class TelegramCommandListener:
    """Background long-polling listener for Telegram bot commands like /waskannstdu."""

    def __init__(self, notifier: TelegramNotifier, poll_interval_seconds: int = 300) -> None:
        self.notifier = notifier
        self.poll_interval_seconds = poll_interval_seconds
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._offset: int | None = None
        self._started_at = int(time.time())

    def start(self) -> None:
        if not self.notifier.bot_token:
            logger.warning("Skipping Telegram command listener (missing TELEGRAM_BOT_TOKEN).")
            return
        self.notifier.register_commands()
        self._thread = threading.Thread(
            target=self._run_loop,
            name="telegram-commands",
            daemon=True,
        )
        self._thread.start()
        logger.info("Telegram command listener started (/waskannstdu ready).")

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=3.0)

    def handle_update(self, update: dict[str, Any]) -> bool:
        """Process a single Telegram update dict. Returns True if a command was answered."""
        msg = update.get("message")
        if not isinstance(msg, dict):
            return False

        msg_date = msg.get("date")
        if isinstance(msg_date, int) and msg_date < self._started_at - 60:
            return False

        text = str(msg.get("text") or "").strip()
        if not text:
            return False

        command = text.split()[0].split("@")[0].lower()
        if command != "/waskannstdu":
            return False

        chat = msg.get("chat")
        chat_id = chat.get("id") if isinstance(chat, dict) else None
        if chat_id is None:
            return False

        logger.info("Received /waskannstdu from chat_id=%s", chat_id)
        return self.notifier.send_text(
            format_waskannstdu_message(self.poll_interval_seconds),
            chat_id=chat_id,
        )

    def _run_loop(self) -> None:
        api_url = f"https://api.telegram.org/bot{self.notifier.bot_token}/getUpdates"
        while not self._stop_event.is_set():
            params: dict[str, Any] = {
                "timeout": 20,
                "allowed_updates": ["message"],
            }
            if self._offset is not None:
                params["offset"] = self._offset
            try:
                with httpx.Client(timeout=30.0) as client:
                    resp = client.get(api_url, params=params)
                if not resp.is_success:
                    logger.warning("Telegram getUpdates HTTP %s: %s", resp.status_code, resp.text[:200])
                    self._stop_event.wait(5.0)
                    continue
                payload = resp.json()
                updates = payload.get("result") if isinstance(payload, dict) else None
                if isinstance(updates, list):
                    for upd in updates:
                        if not isinstance(upd, dict):
                            continue
                        upd_id = upd.get("update_id")
                        if isinstance(upd_id, int):
                            self._offset = upd_id + 1
                        self.handle_update(upd)
            except Exception as exc:
                logger.warning("Telegram command listener error: %s", exc)
                self._stop_event.wait(5.0)


def _truncate(text: str, max_len: int) -> str:
    clean = " ".join(text.split())
    if len(clean) <= max_len:
        return clean
    return clean[: max_len - 1].rstrip() + "…"
