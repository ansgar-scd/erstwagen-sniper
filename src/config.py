from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Optional

import yaml


def _load_dotenv_if_present(dotenv_path: Path) -> None:
    """Leichtgewichtiger .env-Loader für lokale Tests (ohne extra Abhängigkeit)."""
    if not dotenv_path.is_file():
        return
    for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


@dataclass
class ProfileConfig:
    description: str
    preferred_traits: list[str] = field(default_factory=list)
    avoid_traits: list[str] = field(default_factory=list)


@dataclass
class FilterConfig:
    min_price_eur: Optional[int] = 1500
    max_price_eur: Optional[int] = 10000
    max_km: Optional[int] = 165000
    min_year: Optional[int] = 2006
    max_year: Optional[int] = 2026
    min_ps: Optional[int] = None
    max_ps: Optional[int] = None
    blacklisted_models: list[str] = field(default_factory=list)
    excluded_fuels: list[str] = field(default_factory=list)
    excluded_transmissions: list[str] = field(default_factory=list)
    red_flag_keywords: list[str] = field(default_factory=list)


@dataclass
class AIConfig:
    api_base_url: str = "https://integrate.api.nvidia.com/v1"
    model: str = "nvidia/nemotron-3.5-super-vl-120b-a12b"
    fallback_model: str = ""
    use_tavily_search: bool = True
    max_tool_rounds: int = 3
    max_tokens: int = 4096
    request_timeout_sec: int = 120
    min_overall_score: float = 7.5
    min_dimension_score: int = 7
    max_images_per_listing: int = 5
    max_evaluations_per_run: int = 12
    delay_between_calls_sec: float = 2.0


@dataclass
class GmailConfig:
    imap_host: str = "imap.gmail.com"
    imap_port: int = 993
    mailbox: str = "INBOX"
    sender_filter: str = "mobile.de"
    lookback_days: int = 3
    max_emails_per_run: int = 25
    mark_as_read: bool = False


@dataclass
class ScraperConfig:
    enabled: bool = True
    timeout_sec: int = 12
    delay_between_requests_sec: float = 1.5


@dataclass
class StateConfig:
    file_path: str = "data/seen_listings.json"
    retention_days: int = 90


@dataclass
class SecretsConfig:
    gmail_address: str = ""
    gmail_app_password: str = ""
    nvidia_api_key: str = ""
    tavily_api_key: str = ""
    telegram_bot_token: str = ""
    telegram_bot_token_2: str = ""
    telegram_chat_id: str = ""
    telegram_chat_id_2: str = ""


@dataclass
class Sub2500WorkflowConfig:
    enabled: bool = True
    price_threshold_eur: int = 2500
    profile: ProfileConfig = field(default_factory=lambda: ProfileConfig(description=""))
    filters: FilterConfig = field(default_factory=FilterConfig)
    min_overall_score: float = 7.5
    min_dimension_score: int = 7

    def build_ai_config(self, base_ai: AIConfig) -> AIConfig:
        """Erstellt eine AIConfig mit den Schwellenwerten des Budget-Workflows."""
        return replace(
            base_ai,
            min_overall_score=self.min_overall_score,
            min_dimension_score=self.min_dimension_score,
        )


@dataclass
class AppConfig:
    profile: ProfileConfig
    filters: FilterConfig
    ai: AIConfig
    gmail: GmailConfig
    scraper: ScraperConfig
    state: StateConfig
    secrets: SecretsConfig
    sub_2500: Sub2500WorkflowConfig = field(default_factory=Sub2500WorkflowConfig)


def load_config(config_path: str | Path = "config.yaml") -> AppConfig:
    """Lädt config.yaml und Umgebungsvariablen (GitHub Secrets / lokale .env)."""
    cfg_path = Path(config_path)
    _load_dotenv_if_present(cfg_path.parent / ".env")

    if not cfg_path.is_file():
        raise FileNotFoundError(f"Konfigurationsdatei nicht gefunden: {cfg_path.resolve()}")

    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}

    profile_raw = raw.get("profile") or {}
    filters_raw = raw.get("filters") or {}
    ai_raw = raw.get("ai") or {}
    gmail_raw = raw.get("gmail") or {}
    scraper_raw = raw.get("scraper") or {}
    state_raw = raw.get("state") or {}
    sub2500_raw = raw.get("sub_2500_workflow") or {}

    def _parse_profile(d: dict) -> ProfileConfig:
        return ProfileConfig(
            description=str(d.get("description", "")).strip(),
            preferred_traits=[str(x) for x in d.get("preferred_traits", [])],
            avoid_traits=[str(x) for x in d.get("avoid_traits", [])],
        )

    def _parse_filters(d: dict) -> FilterConfig:
        return FilterConfig(
            min_price_eur=d.get("min_price_eur"),
            max_price_eur=d.get("max_price_eur"),
            max_km=d.get("max_km"),
            min_year=d.get("min_year"),
            max_year=d.get("max_year"),
            min_ps=d.get("min_ps"),
            max_ps=d.get("max_ps"),
            blacklisted_models=[str(x).lower().strip() for x in d.get("blacklisted_models", []) if x],
            excluded_fuels=[str(x).lower().strip() for x in d.get("excluded_fuels", []) if x],
            excluded_transmissions=[str(x).lower().strip() for x in d.get("excluded_transmissions", []) if x],
            red_flag_keywords=[str(x).lower().strip() for x in d.get("red_flag_keywords", []) if x],
        )

    profile = _parse_profile(profile_raw)
    filters = _parse_filters(filters_raw)

    ai = AIConfig(
        api_base_url=str(ai_raw.get("api_base_url", "https://integrate.api.nvidia.com/v1")).rstrip("/"),
        model=str(ai_raw.get("model", "nvidia/nemotron-3.5-super-vl-120b-a12b")),
        fallback_model=str(ai_raw.get("fallback_model", "")),
        use_tavily_search=bool(ai_raw.get("use_tavily_search", True)),
        max_tool_rounds=int(ai_raw.get("max_tool_rounds", 3)),
        max_tokens=int(ai_raw.get("max_tokens", 4096)),
        request_timeout_sec=int(ai_raw.get("request_timeout_sec", 120)),
        min_overall_score=float(ai_raw.get("min_overall_score", 7.5)),
        min_dimension_score=int(ai_raw.get("min_dimension_score", 7)),
        max_images_per_listing=int(ai_raw.get("max_images_per_listing", 5)),
        max_evaluations_per_run=int(ai_raw.get("max_evaluations_per_run", 12)),
        delay_between_calls_sec=float(ai_raw.get("delay_between_calls_sec", 2.0)),
    )

    gmail = GmailConfig(
        imap_host=str(gmail_raw.get("imap_host", "imap.gmail.com")),
        imap_port=int(gmail_raw.get("imap_port", 993)),
        mailbox=str(gmail_raw.get("mailbox", "INBOX")),
        sender_filter=str(gmail_raw.get("sender_filter", "mobile.de")),
        lookback_days=int(gmail_raw.get("lookback_days", 3)),
        max_emails_per_run=int(gmail_raw.get("max_emails_per_run", 25)),
        mark_as_read=bool(gmail_raw.get("mark_as_read", False)),
    )

    scraper = ScraperConfig(
        enabled=bool(scraper_raw.get("enabled", True)),
        timeout_sec=int(scraper_raw.get("timeout_sec", 12)),
        delay_between_requests_sec=float(scraper_raw.get("delay_between_requests_sec", 1.5)),
    )

    state = StateConfig(
        file_path=str(state_raw.get("file_path", "data/seen_listings.json")),
        retention_days=int(state_raw.get("retention_days", 90)),
    )

    sub2500_ai_raw = sub2500_raw.get("ai") or {}
    sub_2500 = Sub2500WorkflowConfig(
        enabled=bool(sub2500_raw.get("enabled", bool(sub2500_raw))),
        price_threshold_eur=int(sub2500_raw.get("price_threshold_eur", 2500)),
        profile=_parse_profile(sub2500_raw.get("profile") or profile_raw),
        filters=_parse_filters(sub2500_raw.get("filters") or filters_raw),
        min_overall_score=float(sub2500_ai_raw.get("min_overall_score", ai.min_overall_score)),
        min_dimension_score=int(sub2500_ai_raw.get("min_dimension_score", ai.min_dimension_score)),
    )

    secrets = SecretsConfig(
        gmail_address=os.environ.get("GMAIL_ADDRESS", "").strip(),
        gmail_app_password=os.environ.get("GMAIL_APP_PASSWORD", "").replace(" ", "").strip(),
        nvidia_api_key=os.environ.get("NVIDIA_API_KEY", "").strip(),
        tavily_api_key=os.environ.get("TAVILY_API_KEY", "").strip(),
        telegram_bot_token=os.environ.get("TELEGRAM_BOT_TOKEN", "").strip(),
        telegram_bot_token_2=os.environ.get("TELEGRAM_BOT_TOKEN_2", "").strip(),
        telegram_chat_id=os.environ.get("TELEGRAM_CHAT_ID", "").strip(),
        telegram_chat_id_2=os.environ.get("TELEGRAM_CHAT_ID_2", "").strip(),
    )

    return AppConfig(
        profile=profile,
        filters=filters,
        ai=ai,
        gmail=gmail,
        scraper=scraper,
        state=state,
        secrets=secrets,
        sub_2500=sub_2500,
    )
