"""Groq Whisper API client for fast, free German voice message transcription."""

from __future__ import annotations

import logging

import httpx

logger = logging.getLogger(__name__)

GROQ_TRANSCRIPTIONS_URL = "https://api.groq.com/openai/v1/audio/transcriptions"
_SUPPORTED_AUDIO_EXTS = {"flac", "mp3", "mp4", "mpeg", "mpga", "m4a", "ogg", "opus", "wav", "webm"}


def normalize_audio_filename(filename: str, mime_type: str = "audio/ogg") -> tuple[str, str]:
    """Ensure Telegram's .oga voice extension is sent as .ogg so Groq Whisper accepts it."""
    clean = (filename or "voice.ogg").strip()
    ext = clean.rsplit(".", 1)[-1].lower() if "." in clean else ""
    if ext in _SUPPORTED_AUDIO_EXTS:
        return clean, mime_type
    stem = clean.rsplit(".", 1)[0] if "." in clean else clean
    return f"{stem or 'voice'}.ogg", "audio/ogg"


class GroqWhisperTranscriber:
    """Transcribes Telegram voice messages via Groq's whisper-large-v3-turbo endpoint."""

    def __init__(
        self,
        api_key: str,
        model: str = "whisper-large-v3-turbo",
        language: str = "de",
        timeout: float = 45.0,
    ) -> None:
        self.api_key = api_key.strip()
        self.model = model.strip() or "whisper-large-v3-turbo"
        self.language = language.strip()
        self.timeout = timeout

    def is_configured(self) -> bool:
        return bool(self.api_key)

    def transcribe_audio(
        self,
        audio_bytes: bytes,
        filename: str = "voice.ogg",
        mime_type: str = "audio/ogg",
    ) -> str:
        """Send raw audio bytes to Groq Whisper API and return plain transcribed text."""
        if not self.is_configured():
            raise ValueError("GROQ_API_KEY is required for voice transcription.")
        if not audio_bytes:
            return ""

        safe_filename, safe_mime = normalize_audio_filename(filename, mime_type)

        data: dict[str, str] = {
            "model": self.model,
            "response_format": "json",
        }
        if self.language:
            data["language"] = self.language

        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(
                GROQ_TRANSCRIPTIONS_URL,
                headers={"Authorization": f"Bearer {self.api_key}"},
                files={"file": (safe_filename, audio_bytes, safe_mime)},
                data=data,
            )
            if not resp.is_success:
                logger.error(
                    "Groq Whisper API failed (HTTP %s): %s",
                    resp.status_code,
                    resp.text[:300],
                )
                resp.raise_for_status()
            payload = resp.json()
            text = str(payload.get("text") or "").strip() if isinstance(payload, dict) else ""
            logger.info("Groq Whisper transcribed %d bytes -> %d chars.", len(audio_bytes), len(text))
            return text
