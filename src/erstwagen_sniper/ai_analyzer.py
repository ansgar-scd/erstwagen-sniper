"""NVIDIA Nemotron 3.5 VL evaluator for mobile.de car listings."""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from openai import OpenAI

from erstwagen_sniper.config import AppConfig
from erstwagen_sniper.models import CarEvaluation, CarListing, TavilyResearchResult

logger = logging.getLogger(__name__)


class NvidiaCarAnalyzer:
    """Evaluates every new mobile.de listing with NVIDIA Nemotron 3.5 VL + Tavily context."""

    def __init__(self, config: AppConfig, client: Any | None = None) -> None:
        self.config = config
        self.model = config.secrets.nvidia_model
        if client is not None:
            self._client = client
        elif config.secrets.nvidia_api_key:
            self._client = OpenAI(
                base_url=config.secrets.nvidia_base_url,
                api_key=config.secrets.nvidia_api_key,
            )
        else:
            self._client = None

    def evaluate_car(self, car: CarListing, research: TavilyResearchResult) -> CarEvaluation:
        if self._client is None:
            logger.warning("NVIDIA_API_KEY not configured — using fallback summary for %s.", car.listing_id)
            return _fallback_evaluation(car, reason="KI-Bewertung nicht konfiguriert (NVIDIA_API_KEY fehlt).")

        prompt = self._build_prompt(car, research)
        image_urls = car.image_urls[: max(1, self.config.ai.max_images_per_item)]

        try:
            raw_text = self._call_model(prompt=prompt, image_urls=image_urls)
            data = extract_json_object(raw_text)
            return CarEvaluation.model_validate(data)
        except Exception:
            logger.exception("NVIDIA Nemotron evaluation failed for %s", car.listing_id)
            return _fallback_evaluation(car, reason="KI-Auswertung kurzzeitig nicht verfügbar.")

    def _call_model(self, prompt: str, image_urls: list[str]) -> str:
        content: list[dict[str, Any]] = []
        for url in image_urls:
            content.append({"type": "image_url", "image_url": {"url": url}})
        content.append({"type": "text", "text": prompt})

        response = self._client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Du bist ein ehrlicher, erfahrener Kfz-Meister und Gebrauchtwagen-Kaufberater für "
                        "Erstwagen-Käufer in Deutschland (Budget bis 2.500 €, Automatik/Halbautomatik). "
                        "Antworte AUSSCHLIESSLICH mit einem validen JSON-Objekt ohne Markdown-Blöcke drumherum."
                    ),
                },
                {"role": "user", "content": content},
            ],
            temperature=0.25,
            top_p=0.9,
            max_tokens=1200,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        msg_content = response.choices[0].message.content
        if isinstance(msg_content, list):
            return "\n".join(p.get("text", "") for p in msg_content if isinstance(p, dict))
        return str(msg_content or "")

    def _build_prompt(self, car: CarListing, research: TavilyResearchResult) -> str:
        price_str = f"{car.price_eur:,} €".replace(",", ".") if car.price_eur else "k. A."
        km_str = f"{car.mileage_km:,} km".replace(",", ".") if car.mileage_km else "k. A."
        ps_str = f"{car.power_ps} PS" if car.power_ps else "k. A."

        return f"""Bewerte dieses mobile.de-Gebrauchtwagen-Inserat kurz, ehrlich und praxisnah auf Deutsch für einen Erstwagen-Käufer.

=== INSERATSDATEN ===
Titel: {car.title}
Preis: {price_str}
Kilometerstand: {km_str}
Erstzulassung: {car.first_registration or "k. A."}
Leistung: {ps_str}
Kraftstoff: {car.fuel or "k. A."}
Getriebe: {car.transmission or "k. A."}
HU / TÜV: {car.hu_until or "k. A."}
Standort: {car.location or "k. A."}
Anbieter: {car.seller_type or "k. A."}
Mail-Auszug: {car.raw_snippet[:900] or "Keine weiteren Details"}

=== WEB-RECHERCHE (TAVILY) ===
Bekannte Mängel & Zuverlässigkeit:
{research.defects_and_reliability or "Keine Web-Daten verfügbar — nutze dein Kfz-Fachwissen."}

Marktpreis & Kaufberatung:
{research.market_price_and_tips or "Keine Web-Daten verfügbar — nutze dein Kfz-Fachwissen."}

=== AUFGABE ===
Antworte ausschließlich als JSON-Objekt mit genau diesen Feldern (knapp, direkt, informativ, kein Blabla):
{{
  "identified_vehicle": "Genauer Modellname inkl. Generation/Motor falls erkennbar",
  "overall_score": 1-10 (Ganzzahl: 8-10 = Top-Deal, 6-7 = Solide/Prüfenswert, 4-5 = Vorsicht, 1-3 = Finger weg),
  "verdict_badge": "TOP-DEAL" | "SOLIDE" | "VORSICHT" | "FINGER WEG",
  "worth_it_summary": "1-2 prägnante Sätze: Lohnt sich das Auto für den Preis? Wie ist die Preis-Leistung als Erstwagen?",
  "known_defects": "1-2 prägnante Sätze: Konkrete typische Schwachstellen dieses Modells/Motors/Automatikgetriebes (z. B. Rost, Steuerkette, Getriebe, Elektronik).",
  "watch_out_for": "1-2 prägnante Sätze: Worauf sollte man bei Besichtigung, Probefahrt und Papieren unbedingt achten?",
  "seriousness_check": "1-2 prägnante Sätze: Wirkt das Angebot/der Preis/der Anbieter seriös oder gibt es Red Flags (z. B. 'Im Kundenauftrag', Export, ungewöhnlich billig, fehlende Infos)?"
}}"""


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """Extract the first valid JSON object from an LLM response."""
    cleaned = raw_text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)

    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    start = cleaned.find("{")
    if start != -1:
        try:
            obj, _ = json.JSONDecoder().raw_decode(cleaned, start)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass

    raise ValueError(f"Could not parse JSON object from NVIDIA response: {raw_text[:250]}")


def _fallback_evaluation(car: CarListing, reason: str) -> CarEvaluation:
    return CarEvaluation(
        identified_vehicle=car.title,
        overall_score=5,
        verdict_badge="PRÜFEN",
        worth_it_summary=reason,
        known_defects="Bitte vor Ort auf Rost, Automatik-Schaltverhalten, Ölverlust und Wartungshistorie achten.",
        watch_out_for="Scheckheft, HU-Bericht, Probefahrt (kalt starten!) und Gewährleistung prüfen.",
        seriousness_check="Händlerbewertungen online checken und prüfen, ob wirklich mit Gewährleistung (nicht 'im Kundenauftrag') verkauft wird.",
    )
