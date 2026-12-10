"""Configuration loading from config.yaml and environment variables (.env / GitHub Secrets)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field


class GmailConfig(BaseModel):
    imap_host: str = "imap.gmail.com"
    imap_port: int = 993
    mailbox: str = "INBOX"
    sender_filter: str = "mobile.de"
    lookback_days: int = 3
    max_emails_per_run: int = 25
    mark_as_read: bool = False
    poll_interval_seconds: int = 300


class AIConfig(BaseModel):
    max_images_per_item: int = 3
    max_listings_per_cycle: int = 10


class StorageConfig(BaseModel):
    seen_path: str = "data/seen_listings.json"
    subscribers_path: str = "data/subscribers.json"
    chat_history_path: str = "data/chat_history.db"
    history_context_turns: int = 10


class SecretsConfig(BaseModel):
    gmail_address: str = ""
    gmail_app_password: str = ""
    nvidia_api_key: str = ""
    nvidia_model: str = "nvidia/nemotron-3.5-super-vl-120b-a12b"
    nvidia_base_url: str = "https://integrate.api.nvidia.com/v1"
    tavily_api_key: str = ""
    groq_api_key: str = ""
    groq_whisper_model: str = "whisper-large-v3-turbo"
    telegram_bot_token: str = ""
    telegram_chat_id: str = ""
    log_level: str = "INFO"


class AppConfig(BaseModel):
    gmail: GmailConfig = Field(default_factory=GmailConfig)
    ai: AIConfig = Field(default_factory=AIConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)
    secrets: SecretsConfig = Field(default_factory=SecretsConfig)


def load_config(
    config_path: str | Path = "config.yaml",
    env_path: str | Path | None = None,
) -> AppConfig:
    """Load YAML configuration and merge secrets from environment/.env."""
    if env_path is not None:
        load_dotenv(dotenv_path=env_path, override=False)
    else:
        load_dotenv(override=False)

    path = Path(config_path)
    raw_data: dict[str, Any] = {}
    if path.exists():
        with path.open("r", encoding="utf-8") as fh:
            raw_data = yaml.safe_load(fh) or {}

    secrets = SecretsConfig(
        gmail_address=os.getenv("GMAIL_ADDRESS", "").strip(),
        gmail_app_password=os.getenv("GMAIL_APP_PASSWORD", "").strip(),
        nvidia_api_key=os.getenv("NVIDIA_API_KEY", "").strip(),
        nvidia_model=os.getenv("NVIDIA_MODEL", "nvidia/nemotron-3.5-super-vl-120b-a12b").strip(),
        nvidia_base_url=os.getenv("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1").strip(),
        tavily_api_key=os.getenv("TAVILY_API_KEY", "").strip(),
        groq_api_key=os.getenv("GROQ_API_KEY", "").strip(),
        groq_whisper_model=os.getenv("GROQ_WHISPER_MODEL", "whisper-large-v3-turbo").strip(),
        telegram_bot_token=os.getenv("TELEGRAM_BOT_TOKEN", "").strip(),
        telegram_chat_id=os.getenv("TELEGRAM_CHAT_ID", "").strip(),
        log_level=os.getenv("LOG_LEVEL", "INFO").strip().upper(),
    )

    raw_data["secrets"] = secrets.model_dump()
    return AppConfig.model_validate(raw_data)
