"""Configuration loading from config.yaml and environment variables (.env)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field

DEFAULT_SEARCH_URL = (
    "https://suchen.mobile.de/fahrzeuge/search.html?"
    "asl=true&cn=DE&dam=false&gi=12&gn=Bedburg%2C+Nordrhein-Westfalen"
    "&isSearchRequest=true&ll=50.997341%2C6.57868&ml=%3A160000&od=down"
    "&p=%3A2500&rd=150&ref=srpHead&refId=96c24b82-22ea-0fb0-7ea8-4cabc0bb960d"
    "&rtd=true&s=Car&sb=doc&sc=4&st=DEALER&tr=AUTOMATIC_GEAR&tr=SEMIAUTOMATIC_GEAR&vc=Car"
)


class MobileConfig(BaseModel):
    search_url: str = DEFAULT_SEARCH_URL
    poll_interval_seconds: int = 300
    poll_jitter_seconds: int = 20
    session_max_age_minutes: int = 35
    impersonate: str = "chrome"
    mobile_client_header: str = "de.mobile.android.app/10.0.0"
    accept_language: str = "de"
    max_backoff_seconds: int = 600


class StorageConfig(BaseModel):
    sqlite_path: str = "data/erstwagen_sniper.db"


class SecretsConfig(BaseModel):
    telegram_bot_token: str = ""
    telegram_chat_id: str = ""
    mobile_proxy_url: str | None = None
    log_level: str = "INFO"


class AppConfig(BaseModel):
    mobile: MobileConfig = Field(default_factory=MobileConfig)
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

    proxy = os.getenv("MOBILE_PROXY_URL", "").strip() or None
    secrets = SecretsConfig(
        telegram_bot_token=os.getenv("TELEGRAM_BOT_TOKEN", "").strip(),
        telegram_chat_id=os.getenv("TELEGRAM_CHAT_ID", "").strip(),
        mobile_proxy_url=proxy,
        log_level=os.getenv("LOG_LEVEL", "INFO").strip().upper(),
    )

    raw_data["secrets"] = secrets.model_dump()
    return AppConfig.model_validate(raw_data)
