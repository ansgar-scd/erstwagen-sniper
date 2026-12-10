"""Data models for mobile.de Gmail listings, Tavily research, and NVIDIA Nemotron evaluations."""

from __future__ import annotations

from pydantic import BaseModel, Field


class CarListing(BaseModel):
    """Normalized car listing extracted from a mobile.de search alert email."""

    listing_id: str
    url: str
    title: str
    price_eur: int | None = None
    mileage_km: int | None = None
    first_registration: str = ""
    registration_year: int | None = None
    power_ps: int | None = None
    power_kw: int | None = None
    fuel: str = ""
    transmission: str = ""
    hu_until: str = ""
    location: str = ""
    seller_type: str = ""
    raw_snippet: str = ""
    image_urls: list[str] = Field(default_factory=list)
    email_subject: str = ""

    @property
    def primary_photo_url(self) -> str | None:
        return self.image_urls[0] if self.image_urls else None


class TavilyResearchResult(BaseModel):
    """Web research findings for model reliability, defects, and market value."""

    defects_and_reliability: str = ""
    market_price_and_tips: str = ""
    sources: list[str] = Field(default_factory=list)


class CarEvaluation(BaseModel):
    """Structured NVIDIA Nemotron 3.5 VL assessment of a car listing."""

    identified_vehicle: str = ""
    overall_score: int = Field(default=5, ge=1, le=10)
    verdict_badge: str = "PRÜFEN"
    worth_it_summary: str = ""
    known_defects: str = ""
    watch_out_for: str = ""
    seriousness_check: str = ""
