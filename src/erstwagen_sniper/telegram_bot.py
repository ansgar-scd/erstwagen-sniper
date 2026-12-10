"""Telegram notification sender and /waskannstdu command listener."""

from __future__ import annotations

import base64
import html
import logging
import mimetypes
import threading
import time
from typing import Any

import httpx

from erstwagen_sniper.models import CarEvaluation, CarListing

logger = logging.getLogger(__name__)

_MAX_CAPTION_LEN = 1020
_MAX_MESSAGE_LEN = 4000


def format_waskannstdu_message(poll_interval_seconds: int = 300) -> str:
    """Return a short, easy-to-read German explanation for the /waskannstdu command."""
    minutes = max(1, round(poll_interval_seconds / 60))
    return (
        f"Ich checke alle {minutes} Minuten automatisch mobile.de nach den folgenden Kriterien. "
        "Sobald ein neues Inserat online geht, prüfe ich das Auto per Web-Recherche und KI auf "
        "Preis-Leistung, typische Mängel sowie Seriosität und schicke dir sofort Foto, Eckdaten "
        "und den Direktlink.\n\n"
        "<b>Aktuelle Suchkriterien:</b>\n"
        "• 💶 <b>Preis:</b> bis 2.500 €\n"
        "• 🛣 <b>Kilometerstand:</b> bis 160.000 km\n"
        "• ⚙️ <b>Getriebe:</b> Automatik &amp; Halbautomatik\n"
        "• 📍 <b>Standort:</b> 150 km Umkreis um Bedburg (NRW)\n"
        "• 🏢 <b>Anbieter:</b> nur Händler\n"
        "• 🔧 <b>HU / TÜV:</b> mind. 12 Monate gültig\n"
        "• ✅ <b>Zustand:</b> unbeschädigt &amp; fahrtauglich\n"
        "• 💺 <b>Sitzplätze:</b> ab 4 Sitzen\n\n"
        "Du kannst mir außerdem jederzeit einfach eine Nachricht schreiben oder eine Sprachnachricht "
        "schicken — gerne auch mit Foto (z. B. ein Inserat, ein Schaden oder ein Auto) — und die KI "
        "antwortet dir direkt hier im Chat!"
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

    def send_alert(
        self,
        car: CarListing,
        evaluation: CarEvaluation,
        chat_ids: list[str] | None = None,
    ) -> bool:
        """Send photo + full evaluation to all subscribed chat_ids (or default chat_id)."""
        targets = [str(c).strip() for c in (chat_ids if chat_ids is not None else [self.chat_id]) if str(c).strip()]
        if not self.bot_token or not targets:
            logger.warning("Telegram credentials/targets missing — skipping send for listing %s.", car.listing_id)
            return False

        message_html = self.format_alert_message(car, evaluation)
        photo_url = car.primary_photo_url
        any_sent = False

        with httpx.Client(timeout=self.timeout) as client:
            for target_chat in targets:
                if self._send_alert_to_chat(client, target_chat, car, evaluation, message_html, photo_url):
                    any_sent = True
        return any_sent

    def _send_alert_to_chat(
        self,
        client: httpx.Client,
        target_chat: str,
        car: CarListing,
        evaluation: CarEvaluation,
        message_html: str,
        photo_url: str | None,
    ) -> bool:
        if photo_url and len(message_html) <= _MAX_CAPTION_LEN:
            resp = client.post(
                f"{self._api_base}/sendPhoto",
                json={
                    "chat_id": target_chat,
                    "photo": photo_url,
                    "caption": message_html,
                    "parse_mode": "HTML",
                },
            )
            if resp.is_success:
                return True
            logger.warning(
                "Telegram sendPhoto failed for chat_id=%s (HTTP %s: %s) — falling back to sendMessage.",
                target_chat,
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
                    "chat_id": target_chat,
                    "photo": photo_url,
                    "caption": short_caption,
                    "parse_mode": "HTML",
                },
            )

        fallback_resp = client.post(
            f"{self._api_base}/sendMessage",
            json={
                "chat_id": target_chat,
                "text": message_html,
                "parse_mode": "HTML",
                "disable_web_page_preview": False,
            },
        )
        if not fallback_resp.is_success:
            logger.error(
                "Telegram sendMessage failed for chat_id=%s (HTTP %s): %s",
                target_chat,
                fallback_resp.status_code,
                fallback_resp.text[:200],
            )
            return False
        return True

    def send_text(
        self,
        text: str,
        chat_id: str | int | None = None,
        parse_mode: str | None = "HTML",
    ) -> bool:
        """Send a text message (split safely if > 4000 chars) to chat_id."""
        target_chat = str(chat_id) if chat_id is not None else self.chat_id
        if not self.bot_token or not target_chat:
            logger.error("TELEGRAM_BOT_TOKEN oder TELEGRAM_CHAT_ID fehlt in .env")
            return False

        chunks = _split_message(text, _MAX_MESSAGE_LEN)
        with httpx.Client(timeout=self.timeout) as client:
            for chunk in chunks:
                payload: dict[str, Any] = {
                    "chat_id": target_chat,
                    "text": chunk,
                    "disable_web_page_preview": True,
                }
                if parse_mode:
                    payload["parse_mode"] = parse_mode
                resp = client.post(f"{self._api_base}/sendMessage", json=payload)
                if not resp.is_success:
                    logger.error(
                        "Telegram sendMessage failed (HTTP %s): %s",
                        resp.status_code,
                        resp.text[:200],
                    )
                    return False
        return True

    def send_typing(self, chat_id: str | int) -> None:
        """Show the 'typing...' indicator in Telegram while generating an AI reply."""
        if not self.bot_token:
            return
        try:
            with httpx.Client(timeout=5.0) as client:
                client.post(
                    f"{self._api_base}/sendChatAction",
                    json={"chat_id": str(chat_id), "action": "typing"},
                )
        except Exception as exc:
            logger.debug("Ignoring typing indicator error: %s", exc)

    def download_file_bytes(
        self,
        file_id: str,
        default_filename: str = "file.bin",
        default_mime: str = "application/octet-stream",
    ) -> tuple[bytes, str, str] | None:
        """Download any Telegram file by file_id and return (bytes, filename, mime_type)."""
        if not self.bot_token or not file_id:
            return None
        try:
            with httpx.Client(timeout=25.0) as client:
                meta_resp = client.get(f"{self._api_base}/getFile", params={"file_id": file_id})
                if not meta_resp.is_success:
                    return None
                file_path = (meta_resp.json().get("result") or {}).get("file_path")
                if not file_path:
                    return None
                file_url = f"https://api.telegram.org/file/bot{self.bot_token}/{file_path}"
                file_resp = client.get(file_url)
                if not file_resp.is_success or not file_resp.content:
                    return None
                filename = file_path.rsplit("/", 1)[-1] or default_filename
                mime, _ = mimetypes.guess_type(filename)
                mime_type = mime or default_mime
                return file_resp.content, filename, mime_type
        except Exception as exc:
            logger.warning("Failed to download Telegram file %s: %s", file_id, exc)
            return None

    def download_photo_as_data_url(self, file_id: str) -> str | None:
        """Download a Telegram photo by file_id and encode it as a base64 data URL."""
        downloaded = self.download_file_bytes(
            file_id,
            default_filename="photo.jpg",
            default_mime="image/jpeg",
        )
        if downloaded is None:
            return None
        content, _filename, mime_type = downloaded
        b64 = base64.b64encode(content).decode("ascii")
        return f"data:{mime_type};base64,{b64}"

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
                                "command": "start",
                                "description": "Für automatische Auto-Alerts & KI-Chat anmelden",
                            },
                            {
                                "command": "waskannstdu",
                                "description": "Erklärt kurz, wie der Bot funktioniert und wonach er sucht",
                            },
                            {
                                "command": "stop",
                                "description": "Automatische Auto-Alerts abbestellen",
                            },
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
    """Background long-polling listener for /waskannstdu and free-form AI chat (text + photo albums)."""

    _MEDIA_GROUP_SETTLE_SECONDS = 1.5
    _MAX_ALBUM_PHOTOS = 6

    def __init__(
        self,
        notifier: TelegramNotifier,
        poll_interval_seconds: int = 300,
        analyzer: Any | None = None,
        subscriber_store: Any | None = None,
        transcriber: Any | None = None,
        researcher: Any | None = None,
        history_store: Any | None = None,
        history_context_turns: int = 10,
    ) -> None:
        self.notifier = notifier
        self.poll_interval_seconds = poll_interval_seconds
        self.analyzer = analyzer
        self.subscriber_store = subscriber_store
        self.transcriber = transcriber
        self.researcher = researcher
        self.history_store = history_store
        self.history_context_turns = max(1, int(history_context_turns))
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._offset: int | None = None
        self._started_at = int(time.time())
        self._history_by_chat: dict[str, list[dict[str, str]]] = {}
        self._seen_update_ids: set[int] = set()
        self._media_groups: dict[str, dict[str, Any]] = {}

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
        logger.info("Telegram command & AI chat listener started (/waskannstdu + NVIDIA chat ready).")

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=3.0)

    def handle_update(self, update: dict[str, Any]) -> bool:
        """Process a single Telegram update dict. Returns True if handled/queued."""
        upd_id = update.get("update_id")
        if isinstance(upd_id, int):
            if upd_id in self._seen_update_ids:
                return False
            self._seen_update_ids.add(upd_id)
            if len(self._seen_update_ids) > 2000:
                self._seen_update_ids = set(sorted(self._seen_update_ids)[-1000:])

        msg = update.get("message")
        if not isinstance(msg, dict):
            return False

        msg_date = msg.get("date")
        if isinstance(msg_date, int) and msg_date < self._started_at - 60:
            return False

        chat = msg.get("chat")
        chat_id = chat.get("id") if isinstance(chat, dict) else None
        if chat_id is None:
            return False

        text = str(msg.get("text") or msg.get("caption") or "").strip()
        photos = msg.get("photo")
        has_photo = isinstance(photos, list) and len(photos) > 0
        voice = msg.get("voice") if isinstance(msg.get("voice"), dict) else None
        audio = msg.get("audio") if isinstance(msg.get("audio"), dict) else None
        voice_obj = voice or audio

        if not text and not has_photo and voice_obj is None:
            return False

        if text.startswith("/"):
            command = text.split()[0].split("@")[0].lower()
            if command == "/start":
                user_name = _extract_sender_name(msg)
                is_new = False
                if self.subscriber_store is not None:
                    is_new = self.subscriber_store.add_subscriber(chat_id, name=user_name)
                logger.info(
                    "Received /start from chat_id=%s (name=%s, newly_subscribed=%s)",
                    chat_id,
                    user_name,
                    is_new,
                )
                banner = (
                    "✅ <b>Du bist jetzt automatisch für alle neuen Auto-Alerts, Commands &amp; KI-Fragen angemeldet!</b>\n\n"
                    if is_new
                    else "✅ <b>Du bist bereits für alle neuen Auto-Alerts, Commands &amp; KI-Fragen angemeldet!</b>\n\n"
                )
                return self.notifier.send_text(
                    banner + format_waskannstdu_message(self.poll_interval_seconds),
                    chat_id=chat_id,
                )
            if command == "/waskannstdu":
                logger.info("Received /waskannstdu from chat_id=%s", chat_id)
                return self.notifier.send_text(
                    format_waskannstdu_message(self.poll_interval_seconds),
                    chat_id=chat_id,
                )
            if command == "/stop":
                removed = (
                    self.subscriber_store.remove_subscriber(chat_id)
                    if self.subscriber_store is not None
                    else False
                )
                logger.info("Received /stop from chat_id=%s (removed=%s)", chat_id, removed)
                msg_text = (
                    "🛑 Du wurdest von den automatischen Auto-Alerts abgemeldet.\n"
                    "Mit /start kannst du dich jederzeit wieder anmelden."
                )
                return self.notifier.send_text(msg_text, chat_id=chat_id)
            return False

        if self.analyzer is None:
            return False

        if voice_obj is not None and not has_photo:
            return self._handle_voice_message(chat_id=chat_id, voice_obj=voice_obj, caption=text)

        file_id: str | None = None
        if has_photo:
            largest = photos[-1]
            if isinstance(largest, dict) and largest.get("file_id"):
                file_id = str(largest["file_id"])

        media_group_id = msg.get("media_group_id")
        if media_group_id:
            mg_key = str(media_group_id)
            group = self._media_groups.setdefault(
                mg_key,
                {
                    "chat_id": chat_id,
                    "texts": [],
                    "file_ids": [],
                    "last_seen": time.monotonic(),
                },
            )
            if text and text not in group["texts"]:
                group["texts"].append(text)
            if file_id and file_id not in group["file_ids"]:
                group["file_ids"].append(file_id)
            group["last_seen"] = time.monotonic()
            logger.debug(
                "Buffered photo %d for media_group_id=%s (chat_id=%s)",
                len(group["file_ids"]),
                mg_key,
                chat_id,
            )
            return True

        return self._answer_chat_message(
            chat_id=chat_id,
            text=text,
            file_ids=[file_id] if file_id else [],
        )

    def flush_media_groups(self, force: bool = False) -> int:
        """Send one combined AI reply for each settled Telegram photo album."""
        now = time.monotonic()
        ready_keys = [
            key
            for key, group in self._media_groups.items()
            if force or (now - float(group["last_seen"])) >= self._MEDIA_GROUP_SETTLE_SECONDS
        ]
        flushed = 0
        for key in ready_keys:
            group = self._media_groups.pop(key)
            combined_text = "\n".join(group["texts"]).strip()
            self._answer_chat_message(
                chat_id=group["chat_id"],
                text=combined_text,
                file_ids=group["file_ids"][: self._MAX_ALBUM_PHOTOS],
            )
            flushed += 1
        return flushed

    def _handle_voice_message(
        self,
        chat_id: str | int,
        voice_obj: dict[str, Any],
        caption: str = "",
    ) -> bool:
        """Download a Telegram voice message, transcribe via Groq Whisper, and forward to AI pipeline."""
        file_id = str(voice_obj.get("file_id") or "").strip()
        if not file_id:
            return False

        self.notifier.send_typing(chat_id)

        if self.transcriber is None or not self.transcriber.is_configured():
            logger.warning("Voice message received from chat_id=%s, but GROQ_API_KEY is missing.", chat_id)
            return self.notifier.send_text(
                "Sprachnachrichten sind aktuell nicht konfiguriert (GROQ_API_KEY fehlt).",
                chat_id=chat_id,
                parse_mode=None,
            )

        default_mime = str(voice_obj.get("mime_type") or "audio/ogg")
        downloaded = self.notifier.download_file_bytes(
            file_id,
            default_filename="voice.ogg",
            default_mime=default_mime,
        )
        if downloaded is None:
            return self.notifier.send_text(
                "Sorry, ich konnte deine Sprachnachricht gerade nicht herunterladen. Versuch es gern nochmal!",
                chat_id=chat_id,
                parse_mode=None,
            )

        audio_bytes, filename, mime_type = downloaded
        try:
            transcript = self.transcriber.transcribe_audio(
                audio_bytes,
                filename=filename,
                mime_type=mime_type,
            )
        except Exception:
            logger.exception("Groq Whisper transcription failed for chat_id=%s", chat_id)
            return self.notifier.send_text(
                "Sorry, die Spracherkennung war gerade kurz nicht erreichbar. Versuch es gleich nochmal!",
                chat_id=chat_id,
                parse_mode=None,
            )

        combined = f"{caption}\n{transcript}".strip() if caption else transcript
        if not combined:
            return self.notifier.send_text(
                "Ich konnte in der Sprachnachricht leider keinen Text erkennen — sprich es gern nochmal kurz ein!",
                chat_id=chat_id,
                parse_mode=None,
            )

        logger.info("Transcribed voice message for chat_id=%s: %s", chat_id, combined[:120])
        return self._answer_chat_message(chat_id=chat_id, text=combined, file_ids=[], is_voice=True)

    def _answer_chat_message(
        self,
        chat_id: str | int,
        text: str,
        file_ids: list[str],
        is_voice: bool = False,
    ) -> bool:
        logger.info(
            "Answering AI chat message for chat_id=%s (photos=%d, voice=%s)",
            chat_id,
            len(file_ids),
            is_voice,
        )
        self.notifier.send_typing(chat_id)

        image_data_urls: list[str] = []
        for fid in file_ids[: self._MAX_ALBUM_PHOTOS]:
            data_url = self.notifier.download_photo_as_data_url(fid)
            if data_url:
                image_data_urls.append(data_url)

        web_context = ""
        if self.researcher is not None and text:
            try:
                web_context = self.researcher.research_question(text)
            except Exception as exc:
                logger.warning("Tavily question research failed: %s", exc)

        chat_key = str(chat_id)
        if self.history_store is not None:
            history = self.history_store.get_recent_turns(chat_key, limit=self.history_context_turns)
        else:
            history = self._history_by_chat.get(chat_key, [])

        reply = self.analyzer.answer_user_question(
            user_text=text,
            image_data_urls=image_data_urls,
            history=history,
            web_context=web_context,
        )

        sent = self.notifier.send_text(reply, chat_id=chat_id, parse_mode=None)
        if sent:
            photo_prefix = f"[{len(image_data_urls)} Foto(s)] " if image_data_urls else ""
            voice_prefix = "[Sprachnachricht] " if is_voice else ""
            user_record = f"{voice_prefix}{photo_prefix}{text}".strip() or "[Foto]"
            if self.history_store is not None:
                try:
                    self.history_store.append_turn(
                        chat_id=chat_key,
                        user_prompt=user_record,
                        assistant_output=reply,
                        has_photo=bool(image_data_urls),
                        is_voice=is_voice,
                    )
                except Exception:
                    logger.exception("Failed to persist chat history turn for chat_id=%s", chat_key)
            else:
                updated_history = (
                    history + [{"user": user_record[:800], "assistant": reply[:800]}]
                )[-self.history_context_turns :]
                self._history_by_chat[chat_key] = updated_history

        return sent

    def _run_loop(self) -> None:
        api_url = f"https://api.telegram.org/bot{self.notifier.bot_token}/getUpdates"
        while not self._stop_event.is_set():
            poll_timeout = 1 if self._media_groups else 20
            params: dict[str, Any] = {
                "timeout": poll_timeout,
                "allowed_updates": ["message"],
            }
            if self._offset is not None:
                params["offset"] = self._offset
            try:
                with httpx.Client(timeout=poll_timeout + 10.0) as client:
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
                self.flush_media_groups(force=False)
            except Exception as exc:
                logger.warning("Telegram command listener error: %s", exc)
                self.flush_media_groups(force=False)
                self._stop_event.wait(5.0)


def _extract_sender_name(msg: dict[str, Any]) -> str:
    sender = msg.get("from")
    if not isinstance(sender, dict):
        return ""
    first = str(sender.get("first_name") or "").strip()
    username = str(sender.get("username") or "").strip()
    if first and username:
        return f"{first} (@{username})"
    return first or (f"@{username}" if username else "")


def _truncate(text: str, max_len: int) -> str:
    clean = " ".join(text.split())
    if len(clean) <= max_len:
        return clean
    return clean[: max_len - 1].rstrip() + "…"


def _split_message(text: str, max_len: int) -> list[str]:
    if len(text) <= max_len:
        return [text]
    chunks: list[str] = []
    remaining = text
    while len(remaining) > max_len:
        split_at = remaining.rfind("\n", 0, max_len)
        if split_at <= 0:
            split_at = max_len
        chunks.append(remaining[:split_at].rstrip())
        remaining = remaining[split_at:].lstrip()
    if remaining:
        chunks.append(remaining)
    return chunks
