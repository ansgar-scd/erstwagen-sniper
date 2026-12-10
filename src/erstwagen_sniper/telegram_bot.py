"""Telegram notification sender and /waskannstdu command listener."""

from __future__ import annotations

import html
import logging
import threading
import time
from typing import Any

import httpx

from erstwagen_sniper.models import CarEvaluation, CarListing

logger = logging.getLogger(__name__)

_MAX_CAPTION_LEN = 1020


def format_waskannstdu_message(poll_interval_seconds: int = 300) -> str:
    """Return a short, easy-to-read German explanation for the /waskannstdu command."""
    minutes = max(1, round(poll_interval_seconds / 60))
    return (
        "🚗 <b>Hallo! Ich bin der Erstwagen-Sniper.</b>\n\n"
        f"Ich checke automatisch <b>alle {minutes} Minuten</b> deine mobile.de-Suchauftrags-Mails "
        "und bewerte jedes neue Auto per Web-Recherche &amp; KI (<b>Lohnt es sich?</b>, "
        "<b>typische Mängel</b>, <b>worauf achten</b> &amp; <b>Seriositäts-Check</b>) — "
        "und schicke dir sofort hier Bescheid.\n\n"
        "<b>Meine aktuellen Suchkriterien:</b>\n"
        "• 💶 <b>Preis:</b> bis 2.500 €\n"
        "• 🛣 <b>Kilometerstand:</b> bis 160.000 km\n"
        "• ⚙️ <b>Getriebe:</b> Automatik &amp; Halbautomatik\n"
        "• 📍 <b>Standort:</b> 150 km Umkreis um Bedburg (NRW)\n"
        "• 🏢 <b>Anbieter:</b> nur Händler\n"
        "• 🔧 <b>HU / TÜV:</b> mind. 12 Monate gültig\n"
        "• ✅ <b>Zustand:</b> unbeschädigt &amp; fahrtauglich\n"
        "• 💺 <b>Sitzplätze:</b> ab 4 Sitzen\n\n"
        "Du musst nichts weiter tun — sobald ein neues passendes Auto reinkommt, "
        "melde ich mich sofort mit der kompletten Einschätzung!"
    )


def _fmt_number(val: int | None, suffix: str) -> str:
    if val is None:
        return "k. A."
    return f"{val:,} {suffix}".replace(",", ".")


def _badge_emoji(verdict_badge: str, score: int) -> str:
    upper = verdict_badge.upper()
    if "TOP" in upper or score >= 8:
        return "🟢"
    if "SOLIDE" in upper or score >= 6:
        return "🟡"
    if "FINGER" in upper or score <= 3:
        return "🔴"
    return "🟠"


class TelegramNotifier:
    """Sends rich HTML car evaluation alerts via Telegram Bot API."""

    def __init__(self, bot_token: str, chat_id: str, timeout: float = 15.0) -> None:
        self.bot_token = bot_token
        self.chat_id = chat_id
        self.timeout = timeout
        self._api_base = f"https://api.telegram.org/bot{bot_token}"

    def format_alert_message(self, car: CarListing, evaluation: CarEvaluation) -> str:
        """Build an informative, scannable German HTML evaluation message."""
        e = html.escape
        badge = evaluation.verdict_badge.strip().upper() or "PRÜFEN"
        emoji = _badge_emoji(badge, evaluation.overall_score)
        title = e(evaluation.identified_vehicle.strip() or car.title)

        price_str = _fmt_number(car.price_eur, "€")
        km_str = _fmt_number(car.mileage_km, "km")
        ez_str = e(car.first_registration or (str(car.registration_year) if car.registration_year else "k. A."))
        ps_str = f"{car.power_ps} PS" if car.power_ps else ""

        lines = [
            f"{emoji} <b>{e(badge)} ({evaluation.overall_score}/10)</b> — <b>{title}</b>",
            f"💶 <b>{price_str}</b> · 🛣 {km_str} · 📅 EZ {ez_str}",
        ]

        facts_2 = [
            part
            for part in (
                f"⚡ {ps_str}" if ps_str else "",
                f"⛽ {e(car.fuel)}" if car.fuel else "",
                f"⚙️ {e(car.transmission)}" if car.transmission else "",
                f"🔧 HU {e(car.hu_until)}" if car.hu_until else "",
            )
            if part
        ]
        if facts_2:
            lines.append(" · ".join(facts_2))

        loc_parts = [e(p) for p in (car.location, car.seller_type) if p]
        if loc_parts:
            lines.append("📍 " + " · ".join(loc_parts))

        lines.extend(
            [
                "",
                f"💡 <b>Lohnt sich das?</b>\n{e(_truncate(evaluation.worth_it_summary, 260))}",
                "",
                f"🔧 <b>Mögliche Mängel &amp; Schwachstellen:</b>\n{e(_truncate(evaluation.known_defects, 260))}",
                "",
                f"⚠️ <b>Worauf achten?</b>\n{e(_truncate(evaluation.watch_out_for, 240))}",
                "",
                f"🛡 <b>Seriositäts-Check:</b>\n{e(_truncate(evaluation.seriousness_check, 240))}",
                "",
                f'🔗 <a href="{e(car.url, quote=True)}">Direkt zum mobile.de-Inserat</a>',
            ]
        )
        return "\n".join(lines)

    def send_alert(self, car: CarListing, evaluation: CarEvaluation) -> bool:
        """Send photo + full evaluation to Telegram with clean fallback."""
        if not self.bot_token or not self.chat_id:
            logger.warning("Telegram credentials missing — skipping send for listing %s.", car.listing_id)
            return False

        message_html = self.format_alert_message(car, evaluation)
        photo_url = car.primary_photo_url

        with httpx.Client(timeout=self.timeout) as client:
            if photo_url and len(message_html) <= _MAX_CAPTION_LEN:
                resp = client.post(
                    f"{self._api_base}/sendPhoto",
                    json={
                        "chat_id": self.chat_id,
                        "photo": photo_url,
                        "caption": message_html,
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
            elif photo_url and len(message_html) > _MAX_CAPTION_LEN:
                e = html.escape
                emoji = _badge_emoji(evaluation.verdict_badge, evaluation.overall_score)
                short_caption = (
                    f"{emoji} <b>{e(evaluation.verdict_badge.upper())} ({evaluation.overall_score}/10)</b> — "
                    f"{e(evaluation.identified_vehicle or car.title)}"
                )[:_MAX_CAPTION_LEN]
                client.post(
                    f"{self._api_base}/sendPhoto",
                    json={
                        "chat_id": self.chat_id,
                        "photo": photo_url,
                        "caption": short_caption,
                        "parse_mode": "HTML",
                    },
                )

            fallback_resp = client.post(
                f"{self._api_base}/sendMessage",
                json={
                    "chat_id": self.chat_id,
                    "text": message_html,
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
            "✅ <b>Erstwagen-Sniper (Gmail IMAP + Tavily + NVIDIA Nemotron 3.5) aktiv!</b>\n"
            "Prüft alle 5 Minuten neue mobile.de-Suchauftrags-Mails und schickt dir sofort eine KI-Bewertung."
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
