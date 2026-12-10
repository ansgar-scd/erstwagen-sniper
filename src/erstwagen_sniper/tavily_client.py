"""Tavily web research for car reliability, known defects, and realistic German market pricing."""

from __future__ import annotations

import logging
from typing import Any

from tavily import TavilyClient

from erstwagen_sniper.models import CarListing, TavilyResearchResult

logger = logging.getLogger(__name__)


class TavilyCarResearcher:
    """Queries Tavily for model-specific weaknesses, automatic transmission issues, and pricing."""

    def __init__(self, api_key: str, client: Any | None = None) -> None:
        self.api_key = api_key
        self._client = client if client is not None else (TavilyClient(api_key=api_key) if api_key else None)

    def research_car(self, car: CarListing) -> TavilyResearchResult:
        if self._client is None:
            logger.warning("TAVILY_API_KEY not configured — skipping web research for %s.", car.listing_id)
            return TavilyResearchResult()

        sources: list[str] = []
        year_hint = str(car.registration_year) if car.registration_year else ""
        trans_hint = car.transmission or "Automatik"

        defects_query = (
            f"{car.title} {year_hint} {trans_hint} bekannte Mängel Schwachstellen "
            "Zuverlässigkeit Probleme Kaufberatung"
        ).strip()
        price_query = (
            f"{car.title} {year_hint} Gebrauchtwagen Erfahrung Unterhaltskosten Preis EUR"
        ).strip()

        defects_summary = self._search(defects_query, sources)
        price_summary = self._search(price_query, sources)

        return TavilyResearchResult(
            defects_and_reliability=defects_summary,
            market_price_and_tips=price_summary,
            sources=sources[:6],
        )

    def research_question(self, user_text: str) -> str:
        """Run a concise Tavily web search to enrich free-form car questions (text or voice)."""
        cleaned = " ".join(user_text.split()).strip()
        if self._client is None or len(cleaned) < 12:
            return ""
        sources: list[str] = []
        return self._search(f"{cleaned[:220]} Auto Gebrauchtwagen", sources)

    def _search(self, query: str, sources: list[str]) -> str:
        try:
            res = self._client.search(
                query=query,
                search_depth="basic",
                max_results=3,
                include_answer=True,
            )
            return _format_tavily_response(res, sources)
        except Exception as exc:
            logger.warning("Tavily search failed for '%s': %s", query[:80], exc)
            return ""


def _format_tavily_response(response: dict[str, Any], sources: list[str]) -> str:
    parts: list[str] = []
    answer = response.get("answer")
    if isinstance(answer, str) and answer.strip():
        parts.append(f"Zusammenfassung: {answer.strip()}")

    for result in response.get("results") or []:
        if not isinstance(result, dict):
            continue
        url = result.get("url")
        if isinstance(url, str) and url and url not in sources:
            sources.append(url)
        title = str(result.get("title") or "").strip()
        content = str(result.get("content") or "").strip()
        if content:
            parts.append(f"- {title}: {content[:350]}")

    return "\n".join(parts)[:1800]
