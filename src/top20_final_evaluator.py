from __future__ import annotations

import argparse
import base64
import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel, Field, field_validator

from src.ai_evaluator import (
    _TAVILY_SEARCH_TOOL,
    _extract_json_from_text,
    _post_nvidia_chat,
    _run_tavily_search,
    download_listing_images,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("top20_final_evaluator")

DEFAULT_MODEL = "nvidia/nemotron-3.5-super-vl-120b-a12b"
DEFAULT_API_BASE_URL = "https://integrate.api.nvidia.com/v1"

# Gewichtungen (Summe = 1.00 -> Score 0..100 durch Multiplikation mit 10)
WEIGHTS: dict[str, float] = {
    "design_sportiness_score": 0.18,
    "size_practicality_score": 0.14,
    "interior_quality_score": 0.14,
    "equipment_modernity_score": 0.12,
    "safety_beginner_score": 0.14,
    "reliability_condition_score": 0.14,
    "running_costs_score": 0.08,
    "driving_fun_score": 0.06,
}

DIMENSION_LABELS: dict[str, str] = {
    "design_sportiness_score": "Design & Sportlichkeit (18%)",
    "size_practicality_score": "Größe & 4-Sitzer-Alltag (14%)",
    "interior_quality_score": "Innenraum & Leder/Wertigkeit (14%)",
    "equipment_modernity_score": "Ausstattung & Moderne (12%)",
    "safety_beginner_score": "Sicherheit / Fahranfänger (14%)",
    "reliability_condition_score": "Technik, Rost & Zustand (14%)",
    "running_costs_score": "Teenager-Unterhalt (8%)",
    "driving_fun_score": "Fahrspaß & Sweetspot (6%)",
}


def _coerce_str_list(v: Any) -> list[str]:
    if v is None:
        return []
    if isinstance(v, list):
        return [str(x).strip() for x in v if str(x).strip()]
    if isinstance(v, str):
        parts = [p.strip(" -•*\t") for p in re.split(r"[\n;]+", v) if p.strip(" -•*\t")]
        return parts or ([v.strip()] if v.strip() else [])
    return [str(v).strip()]


def _clamp_score(v: Any) -> float:
    try:
        val = float(v)
    except (TypeError, ValueError):
        return 5.0
    return round(max(0.0, min(10.0, val)), 1)


class CarDeepEvaluation(BaseModel):
    """Strukturierte Tiefenbewertung — Kritik-zuerst-Reihenfolge gegen Noten-Inflation."""

    identified_vehicle: str = Field(
        ...,
        description="Exaktes Fahrzeug: Marke, Modell, Baureihe/Generation, Motorisierung & Motorcode, PS, Baujahr, Karosserieform.",
    )
    photo_observations: list[str] = Field(
        default_factory=list,
        description="Konkrete Beobachtungen aus den beigefügten Fotos: Außenform/Optik, Lack/Rost, Felgen, Innenraum/Leder/Stoff, Abnutzung Lenkrad/Sitze, Cockpit-Modernität.",
    )
    research_facts: list[str] = Field(
        default_factory=list,
        description="Konkrete Fakten aus der Websuche: Motor-Schwachstellen/Steuerkette/Zahnriemen, Euro-NCAP-Sterne & ESP-Verfügbarkeit, grobe Versicherungstypklasse/Unterhalt.",
    )
    weaknesses_and_risks: list[str] = Field(
        default_factory=list,
        description="PFLICHT: Mindestens 3 konkrete, ehrliche Schwächen oder Nachteile dieses Autos als Erstwagen für einen Teenager.",
    )
    strengths: list[str] = Field(
        default_factory=list,
        description="Die 3 bis 5 stärksten objektiven Pluspunkte dieses konkreten Exemplars als Teenager-Erstwagen.",
    )
    # Erst NACH der Kritik kommen die 8 Einzelscores (0.0 - 10.0, 0.5er oder 0.1er Abstufung)
    design_sportiness_score: float = Field(..., ge=0.0, le=10.0)
    size_practicality_score: float = Field(..., ge=0.0, le=10.0)
    interior_quality_score: float = Field(..., ge=0.0, le=10.0)
    equipment_modernity_score: float = Field(..., ge=0.0, le=10.0)
    safety_beginner_score: float = Field(..., ge=0.0, le=10.0)
    reliability_condition_score: float = Field(..., ge=0.0, le=10.0)
    running_costs_score: float = Field(..., ge=0.0, le=10.0)
    driving_fun_score: float = Field(..., ge=0.0, le=10.0)
    verdict_summary: str = Field(
        ...,
        description="Prägnantes, gnadenlos ehrliches 2-3-Satz-Fazit für einen 18-jährigen Fahranfänger (OHNE jede Preis-Aussage).",
    )

    @field_validator("photo_observations", "research_facts", "weaknesses_and_risks", "strengths", mode="before")
    @classmethod
    def _val_lists(cls, v: Any) -> list[str]:
        return _coerce_str_list(v)

    @field_validator(
        "design_sportiness_score",
        "size_practicality_score",
        "interior_quality_score",
        "equipment_modernity_score",
        "safety_beginner_score",
        "reliability_condition_score",
        "running_costs_score",
        "driving_fun_score",
        mode="before",
    )
    @classmethod
    def _val_scores(cls, v: Any) -> float:
        return _clamp_score(v)


class Top3Winner(BaseModel):
    rank: int = Field(..., ge=1, le=3)
    listing_id: str
    vehicle_name: str
    why_this_rank: str = Field(
        ...,
        description="Klare, konkrete Begründung im direkten Vergleich zu den anderen Finalisten.",
    )
    inspection_checklist: list[str] = Field(
        default_factory=list,
        description="3-4 konkrete Punkte, die man beim Autohaus vor Ort prüfen sollte.",
    )

    @field_validator("inspection_checklist", mode="before")
    @classmethod
    def _val_checklist(cls, v: Any) -> list[str]:
        return _coerce_str_list(v)


class FinalTop3Decision(BaseModel):
    top3: list[Top3Winner] = Field(..., min_length=3, max_length=3)
    runner_ups_rejected: list[str] = Field(
        default_factory=list,
        description="Kurze Begründung pro ausgeschiedenem Finalisten (Platz 4-6), warum er es nicht in die Top 3 geschafft hat.",
    )
    overall_recommendation: str = Field(
        ...,
        description="Abschließende Empfehlung für den Fahranfänger in 2-3 Sätzen.",
    )

    @field_validator("runner_ups_rejected", mode="before")
    @classmethod
    def _val_runners(cls, v: Any) -> list[str]:
        return _coerce_str_list(v)


def _safe_extract_json(text: str) -> dict[str, Any]:
    """Extrahiert JSON robust auch bei Reasoning-Text, Zeilenumbrüchen oder Trailing-Commas."""
    cleaned = text.strip()
    candidates: list[str] = []

    # 1. Alle Code-Fences (letzter Block zuerst — dort steht meist das finale JSON)
    for m in reversed(list(re.finditer(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL))):
        candidates.append(m.group(1).strip())

    # 2. Balancierte {...}-Blöcke von hinten nach vorne suchen
    depth = 0
    end_idx = -1
    for i in range(len(cleaned) - 1, -1, -1):
        ch = cleaned[i]
        if ch == "}":
            if depth == 0:
                end_idx = i
            depth += 1
        elif ch == "{":
            if depth > 0:
                depth -= 1
                if depth == 0 and end_idx != -1:
                    candidates.append(cleaned[i : end_idx + 1])
                    end_idx = -1

    # 3. Fallback: erster '{' bis letzter '}'
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        candidates.append(cleaned[start : end + 1])

    last_exc: Optional[Exception] = None
    for cand in candidates:
        for attempt_str in (cand, re.sub(r",\s*([}\]])", r"\1", cand)):
            try:
                parsed = json.loads(attempt_str, strict=False)
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError as exc:
                last_exc = exc

    if last_exc:
        raise last_exc
    return _extract_json_from_text(cleaned)


def compute_weighted_score(ev: CarDeepEvaluation) -> float:
    """Deterministische Gesamtpunktzahl 0.0 bis 100.0 in Python (kein LLM-Rechenfehler)."""
    total = 0.0
    for field_name, weight in WEIGHTS.items():
        total += float(getattr(ev, field_name)) * weight * 10.0
    return round(total, 2)


def sample_evenly(urls: list[str], max_count: int) -> list[str]:
    """Wählt Fotos gleichmäßig über die gesamte Galerie (Außen + Innenraum + Details)."""
    if len(urls) <= max_count:
        return list(urls)
    if max_count <= 1:
        return urls[:1]
    step = (len(urls) - 1) / (max_count - 1)
    indices = sorted({round(i * step) for i in range(max_count)})
    return [urls[i] for i in indices]


def format_price_blind_listing(item: dict[str, Any]) -> str:
    """Formatiert alle Fahrzeugdaten OHNE Preis, OHNE Preisbewertung."""
    attrs = item.get("attributes") or {}
    features = item.get("features") or []
    dealer = item.get("dealerDetails") or {}

    lines = [
        f"Inserat-ID: {item.get('id')}",
        f"Titel: {item.get('title') or 'k. A.'}",
        f"Marke / Modell: {item.get('brand') or ''} {item.get('model') or ''}".strip(),
        f"Kategorie: {item.get('category') or attrs.get('Category') or 'k. A.'}",
        f"Anbieter: Autohaus / Händler ({dealer.get('name') or 'Händler'}, {dealer.get('address') or 'DE'})",
        "",
        "--- Technische Daten & Attribute ---",
    ]
    for k, v in attrs.items():
        if any(bad in k.lower() for bad in ("price", "preis", "eur", "cost")):
            continue
        lines.append(f"- {k}: {v}")

    if features:
        lines.append("")
        lines.append("--- Ausstattung laut Inserat ---")
        lines.append(", ".join(str(f) for f in features))

    desc = (item.get("description") or "").strip()
    if desc:
        lines.append("")
        lines.append("--- Beschreibung (preisbereinigt) ---")
        lines.append(desc[:2500])

    return "\n".join(lines)


def build_phase1_system_prompt(tavily_enabled: bool) -> str:
    schema_json = json.dumps(CarDeepEvaluation.model_json_schema(), ensure_ascii=False)
    search_instruction = (
        "WEB-RECHERCHE (PFLICHT via `tavily_search` — nutze 2 bis 3 gezielte Anfragen):\n"
        "1. Motor/Baureihe/Baujahr: konkrete Schwachstellen, Roststellen, Zahnriemen vs. Steuerkette, Zuverlässigkeit.\n"
        "2. Sicherheit: Euro-NCAP-Sterne dieser Generation & ob ESP/Seitenairbags vorhanden sind.\n"
        "3. Teenager-Unterhalt: grobe Versicherungstypklasse (KH/TK) & Realverbrauch für Fahranfänger.\n"
        "WICHTIG: Suche NICHT nach Kaufpreisen oder Marktwerten!"
        if tavily_enabled
        else "Nutze dein tiefes Kfz-Fachwissen zu Motor-Schwachstellen, Euro-NCAP-Sicherheit und Fahranfänger-Versicherungstypklassen."
    )

    return f"""Du bist ein gnadenlos objektiver, kritischer deutscher Kfz-Gutachter und Berater für den **perfekten Erstwagen eines 18-jährigen Fahranfängers**.

STRIKTE GRUNDREGELN:
1. **KOMPLETT PREIS-BLIND:** Der Kaufpreis existiert für diese Bewertung NICHT. Schätze keinen Preis, erwähne keinen Preis und berücksichtige kein Preis-Leistungs-Verhältnis. Bewerte ausschließlich die **objektive Qualität des Fahrzeugs als Teenager-Erstwagen**.
2. **NUR AUTOHÄUSER:** Alle Fahrzeuge stammen von Autohäusern/Händlern. Eine Inserats-Seriositätsprüfung entfällt.
3. **KEINE NOTEN-INFLATION (HARTE SKALA 0–10):**
   Nutze die gesamte Skala (auch 0,5er-Schritte wie 6.5 oder 7.5 sind ausdrücklich erwünscht!), damit klare Unterschiede entstehen:
   - **9.0–10.0** = Herausragende Referenzklasse in diesem Feld (extrem selten!)
   - **7.5–8.5** = Klar überdurchschnittlich, echter Pluspunkt
   - **5.5–7.0** = Solider Durchschnitt für ein ~15–25 Jahre altes Auto (vollkommen normal!)
   - **3.5–5.0** = Deutliche Schwäche / spürbarer Nachteil für einen Fahranfänger
   - **0.0–3.0** = Massiver Mangel / praktisch ungeeignet in dieser Kategorie
4. **KRITIK ZUERST & BELEGPFLICHT:** Analysiere zuerst die Fotos und Fakten und nenne **mindestens 3 konkrete Schwächen**, bevor du die Scores vergibst. Erfinde keine Ausstattung, die weder im Text noch auf den Fotos sichtbar ist.

{search_instruction}

DIE 8 BEWERTUNGSDIMENSIONEN FÜR EINEN TEENAGER-ERSTWAGEN:
1. **design_sportiness_score (18 %)** — Optik, Form & „Stolz-Faktor“:
   - Gesucht: **schön kantig, sportlich geschnitten**, gute Proportionen, gepflegter Außenauftritt, Alufelgen, unverbastelt.
   - Abzug für: rundgelutschte/bieder-altbackene Formen, Mini-Van/Pampersbomber-Look, sichtbare Lackschäden/Dellen/Rost auf den Fotos, billiges Bastel-Tuning.
2. **size_practicality_score (14 %)** — Goldilocks-Größe & echte 4+ Sitze:
   - Gesucht: **nicht zu groß, nicht zu klein** (Kompaktklasse / handliche Limousine / kompakter Sportler), gut übersichtlich & einparkfreundlich, **echte 4–5 vollwertige Sitze** (Freunde mitnehmen!) + alltagstauglicher Kofferraum.
   - Klarer Abzug für: 2+2-Cabrios mit winziger Notsitz-Rückbank (z. B. 206 CC), oder riesige 4,70-m-Schiffe (z. B. Volvo V70), die für Fahranfänger unhandlich sind.
3. **interior_quality_score (14 %)** — Innenraum, Leder & Wohlfühlfaktor:
   - Gesucht: **schönes Leder** oder hochwertige Sportsitze, gepflegtes und möglichst modernes Cockpit, saubere Materialien.
   - Prüfe auf den Fotos genau: Zustand von Sitzwangen, Lenkrad, Schaltknauf, Mittelkonsole, Sauberkeit. Abzug für stark abgenutzten, altbackenen 90er-Plastik-Innenraum.
4. **equipment_modernity_score (12 %)** — Ausstattung & Moderne:
   - Gesucht: Klima/Klimaautomatik, Sitzheizung, Tempomat, Bordcomputer, Einparkhilfe/PDC, el. Fensterheber, Funk-ZV, Multifunktionslenkrad, Keyless, AUX/Bluetooth oder einfacher 2-DIN-Schacht zur leichten CarPlay/Android-Auto-Nachrüstung.
   - Abzug für karge Basis-Ausstattung („Kurbelfenster / Nullausstatter“).
5. **safety_beginner_score (14 %)** — Fahranfänger-Sicherheit:
   - Euro-NCAP-Sterne des Baujahrs, **ESP**, ABS, Anzahl Airbags (Front/Seite/Kopf), gutmütiges Frontantriebs-Fahrverhalten.
   - Neuere Generationen (ab ~2005–2010 mit 5 Sternen & ESP) schlagen objektiv alte 90er-Konstruktionen deutlich.
6. **reliability_condition_score (14 %)** — Motor, Rost, Wartung & Wintertauglichkeit:
   - Bewährter, langlebiger Saugmotor ohne teure Konstruktionsmacken; frischer TÜV (z. B. 2028); bereits erledigte große Wartung (Zahnriemen/Kupplung/Ölwechsel/Reifen); niedrige bis moderate km; rostfreie Substanz; **festes Dach** ist ganzjährig/wintertauglicher als alte elektrohydraulische Klappdächer (Dichtungen/Hydraulik-Risiko).
7. **running_costs_score (8 %)** — Laufende Teenager-Unterhaltskosten (NICHT Kaufpreis!):
   - Versicherungstypklasse für Fahranfänger (beliebte „Anfänger-Crash-Autos“ wie Golf/A3 sind oft teurer als z. B. Focus/Swift/Astra), Realverbrauch, Kfz-Steuer (Euro 4 besser als Euro 2/3), günstige Ersatzteile.
8. **driving_fun_score (6 %)** — Fahrspaß & Leistungs-Sweetspot:
   - Sweetspot ca. 95–140 PS (souverän auf der Autobahn, nicht überfordernd), knackige Schaltung, agiles Fahrwerk.

Antworte im finalen Schritt AUSSCHLIESSLICH auf Deutsch als ein einziges valides, kompaktes JSON-Objekt ohne Markdown-Text außerhalb des JSON gemäß diesem Schema.
WICHTIG FÜR VALIDES JSON:
- Halte jeden Stichpunkt kurz und knackig (3–4 Punkte pro Liste, je max. 15 Wörter).
- Verwende innerhalb von JSON-Strings KEINE doppelten Anführungszeichen `"` (nutze stattdessen einfache `'` oder `„...“` ohne doppelte ASCII-Quotes).
{schema_json}"""


def evaluate_single_car(
    item: dict[str, Any],
    api_key: str,
    tavily_api_key: str,
    model: str,
    api_base_url: str,
    max_images: int = 8,
    max_tool_rounds: int = 3,
    max_retries: int = 3,
) -> tuple[CarDeepEvaluation, list[str], int]:
    """Bewertet EIN Auto in einem komplett frischen Context Window."""
    lid = str(item.get("id"))
    title = str(item.get("title") or "")
    raw_urls = list(item.get("images") or [])
    sampled_urls = sample_evenly(raw_urls, max_images)
    downloaded_images = download_listing_images(sampled_urls, max_images=max_images)
    tavily_enabled = bool(tavily_api_key)

    logger.info(
        "Prüfe %s (%s) | Fotos: %d/%d geladen | Tavily=%s",
        lid,
        title[:55],
        len(downloaded_images),
        len(raw_urls),
        tavily_enabled,
    )

    system_prompt = build_phase1_system_prompt(tavily_enabled=tavily_enabled)
    listing_text = format_price_blind_listing(item)
    user_text = (
        "Bewerte das folgende Autohaus-Fahrzeug streng und objektiv als Erstwagen für einen Teenager "
        "(komplett preis-blind, anhand aller 8 Dimensionen und der beigefügten Fotos).\n\n"
        f"{listing_text}\n\n"
        f"Anzahl beigefügter Fotos: {len(downloaded_images)} (gleichmäßig aus der Galerie gewählt: Außen & Innen).\n"
        "Führe zuerst deine gezielten Websuchen durch und gib danach AUSSCHLIESSLICH das valide JSON-Objekt aus."
    )

    user_content: list[dict[str, Any]] = [{"type": "text", "text": user_text}]
    for img in downloaded_images:
        b64 = base64.b64encode(img.data).decode("ascii")
        user_content.append(
            {
                "type": "image_url",
                "image_url": {"url": f"data:{img.mime_type};base64,{b64}"},
            }
        )

    last_error: Optional[Exception] = None
    for attempt in range(1, max_retries + 1):
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ]
        search_queries: list[str] = []
        try:
            for round_idx in range(max_tool_rounds + 1):
                allow_tools = tavily_enabled and round_idx < max_tool_rounds
                payload: dict[str, Any] = {
                    "model": model,
                    "messages": messages,
                    "temperature": 0.15,
                    "max_tokens": 8192,
                }
                if allow_tools:
                    payload["tools"] = [_TAVILY_SEARCH_TOOL]
                    payload["tool_choice"] = "auto"

                data = _post_nvidia_chat(api_base_url, api_key, payload, timeout_sec=180)
                choices = data.get("choices") or []
                if not choices:
                    raise RuntimeError(f"Leere Antwort von NVIDIA NIM: {data}")
                msg = choices[0].get("message") or {}
                tool_calls = msg.get("tool_calls") or []

                if tool_calls and allow_tools:
                    messages.append(
                        {
                            "role": "assistant",
                            "content": msg.get("content") or "",
                            "tool_calls": tool_calls,
                        }
                    )
                    for tc in tool_calls:
                        fn = tc.get("function") or {}
                        fn_name = fn.get("name")
                        raw_args = fn.get("arguments") or "{}"
                        try:
                            parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                        except json.JSONDecodeError:
                            parsed_args = {}

                        if fn_name == "tavily_search":
                            query = str(parsed_args.get("query") or "").strip()
                            if query:
                                search_queries.append(query)
                                logger.info("  [Tavily] %s", query)
                                tool_result = _run_tavily_search(query, tavily_api_key)
                            else:
                                tool_result = "Fehler: Leere Suchanfrage."
                        else:
                            tool_result = f"Unbekanntes Tool: {fn_name}"

                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": tc.get("id") or f"call_{round_idx}",
                                "name": fn_name or "tavily_search",
                                "content": tool_result,
                            }
                        )

                    if round_idx + 1 == max_tool_rounds:
                        messages.append(
                            {
                                "role": "user",
                                "content": "Gib jetzt auf Basis aller Fotos, Fahrzeugdaten und Suchergebnisse ausschließlich das finale, kompakte und valide JSON-Objekt aus.",
                            }
                        )
                    continue

                raw_text = (msg.get("content") or "").strip() or (msg.get("reasoning_content") or "").strip()
                if not raw_text:
                    raise RuntimeError("Leerer Content von NVIDIA NIM.")

                # Direkt parsen; falls syntaktisch kaputt, 2x In-Context-Reparatur OHNE neue Tavily-Suchen
                parse_err: Optional[Exception] = None
                for repair_idx in range(3):
                    try:
                        parsed = _safe_extract_json(raw_text)
                        evaluation = CarDeepEvaluation.model_validate(parsed)
                        return evaluation, search_queries, len(downloaded_images)
                    except Exception as exc:  # noqa: BLE001
                        parse_err = exc
                        if repair_idx == 2:
                            raise
                        logger.warning(
                            "  JSON-Reparatur %d/2 für %s (%s) — korrigiere ohne neue Websuche ...",
                            repair_idx + 1,
                            lid,
                            str(exc)[:120],
                        )
                        messages.append({"role": "assistant", "content": raw_text[:3000]})
                        messages.append(
                            {
                                "role": "user",
                                "content": (
                                    f"Deine letzte Antwort war kein valides JSON ({str(exc)[:180]}). "
                                    "Gib jetzt AUSSCHLIESSLICH ein einziges, vollständiges, kompaktes, 100% valides JSON-Objekt "
                                    "gemäß Schema aus — KEIN Text davor oder danach, kurze Stichpunkte, keine doppelten Anführungszeichen im Text."
                                ),
                            }
                        )
                        rep_payload: dict[str, Any] = {
                            "model": model,
                            "messages": messages,
                            "temperature": 0.1,
                            "max_tokens": 8192,
                        }
                        rep_data = _post_nvidia_chat(api_base_url, api_key, rep_payload, timeout_sec=180)
                        rep_msg = (rep_data.get("choices") or [{}])[0].get("message") or {}
                        raw_text = (rep_msg.get("content") or "").strip() or (rep_msg.get("reasoning_content") or "").strip()
                        if not raw_text:
                            raise RuntimeError("Leerer Content bei JSON-Reparatur.")
                if parse_err:
                    raise parse_err

            raise RuntimeError("Max tool rounds erreicht ohne finales JSON.")
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            logger.warning("Versuch %d/%d für %s fehlgeschlagen: %s", attempt, max_retries, lid, exc)
            if attempt < max_retries:
                time.sleep(4 * attempt)

    raise RuntimeError(f"Bewertung für {lid} nach {max_retries} Versuchen fehlgeschlagen: {last_error}")


def run_phase2_final_jury(
    finalists: list[dict[str, Any]],
    api_key: str,
    model: str,
    api_base_url: str,
    max_retries: int = 3,
) -> FinalTop3Decision:
    """Phase 2: Frisches Context Window für den direkten Kopf-an-Kopf-Vergleich der Top-Finalisten -> Top 3."""
    schema_json = json.dumps(FinalTop3Decision.model_json_schema(), ensure_ascii=False)
    system_prompt = f"""Du bist der Chef-Gutachter einer unabhängigen Erstwagen-Jury für einen 18-jährigen Fahranfänger.
Du erhältst die vollständigen, preis-blinden Prüf-Dossiers der besten {len(finalists)} Autohaus-Fahrzeuge aus Phase 1.

DEINE AUFGABE:
Vergleiche diese {len(finalists)} Finalisten **direkt Kopf-an-Kopf** und küre die objektiv **beste Top 3 (Platz 1, Platz 2, Platz 3)** als Erstwagen für einen Teenager.

KRITERIEN-FOKUS FÜR DAS FINALE:
- Der Kaufpreis ist komplett irrelevant und darf nicht erwähnt werden.
- Idealer Erstwagen: nicht zu groß und nicht zu klein, schön kantig & sportlich geschnitten, echte 4–5 Sitze, gepflegter & wertiger Innenraum (gerne Leder / Sportsitze), moderne Ausstattung, hohe Fahranfänger-Sicherheit (ESP, Euro-NCAP), zuverlässige & ganzjährig robuste Technik, bezahlbarer Unterhalt.
- Du darfst von der reinen Punktreihenfolge aus Phase 1 leicht abweichen, wenn ein direkter Vergleich zeigt, dass ein Auto das rundere Gesamtpaket für einen Teenager ist — begründe das dann glasklar.
- Verwende exakt die vorgegebenen `listing_id`-Werte.

Antworte AUSSCHLIESSLICH auf Deutsch als ein einziges valides JSON-Objekt gemäß diesem Schema:
{schema_json}"""

    dossiers = []
    for idx, f in enumerate(finalists, 1):
        ev = f["evaluation"]
        dossiers.append(
            {
                "phase1_rank": idx,
                "listing_id": f["listing_id"],
                "weighted_score_100": f["weighted_score"],
                "dealer_name": f["dealer_name"],
                "identified_vehicle": ev["identified_vehicle"],
                "scores": {k: ev[k] for k in WEIGHTS},
                "strengths": ev["strengths"],
                "weaknesses_and_risks": ev["weaknesses_and_risks"],
                "photo_observations": ev["photo_observations"],
                "research_facts": ev["research_facts"],
                "verdict_summary": ev["verdict_summary"],
            }
        )

    user_prompt = (
        "Hier sind die preis-blinden Dossiers der Finalisten aus Phase 1. "
        "Küre jetzt objektiv die finale Top 3 (Platz 1, 2, 3) und erkläre für die ausgeschiedenen Plätze, warum sie knapp raus sind:\n\n"
        + json.dumps(dossiers, ensure_ascii=False, indent=2)
    )

    last_error: Optional[Exception] = None
    for attempt in range(1, max_retries + 1):
        try:
            payload: dict[str, Any] = {
                "model": model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": 0.15,
                "max_tokens": 8192,
            }
            data = _post_nvidia_chat(api_base_url, api_key, payload, timeout_sec=180)
            msg = (data.get("choices") or [{}])[0].get("message") or {}
            raw_text = (msg.get("content") or "").strip() or (msg.get("reasoning_content") or "").strip()
            if not raw_text:
                raise RuntimeError("Leere Antwort in Phase 2.")
            parsed = _safe_extract_json(raw_text)
            return FinalTop3Decision.model_validate(parsed)
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            logger.warning("Phase-2-Versuch %d/%d fehlgeschlagen: %s", attempt, max_retries, exc)
            if attempt < max_retries:
                time.sleep(4 * attempt)

    raise RuntimeError(f"Phase 2 Finale fehlgeschlagen: {last_error}")


def render_markdown_report(
    ranked_results: list[dict[str, Any]],
    final_decision: Optional[FinalTop3Decision],
    errors: list[dict[str, Any]],
    model: str,
) -> str:
    by_id = {r["listing_id"]: r for r in ranked_results}
    lines: list[str] = [
        "# 🏆 Erstwagen-Finale: Objektive Top 3 (Nur Autohäuser, Preis-Blind)",
        "",
        f"- **Modell:** `{model}` (Vision + Tavily-Websuche, jedes Auto im eigenen frischen Context Window)",
        f"- **Geprüfte Händler-Fahrzeuge:** {len(ranked_results)} erfolgreich | {len(errors)} Fehler",
        "- **Bewertungsmodus:** 100 % preis-blind, nur Autohäuser, 8 gewichtete Teenager-Erstwagen-Dimensionen (0–100 Punkte) + Phase-2-Jury-Finale",
        "",
    ]

    if final_decision:
        medals = {1: "🥇 Platz 1", 2: "🥈 Platz 2", 3: "🥉 Platz 3"}
        lines.append("## Finale Top 3 (Direktvergleich-Jury)")
        lines.append("")
        for w in sorted(final_decision.top3, key=lambda x: x.rank):
            rec = by_id.get(str(w.listing_id), {})
            url = rec.get("url", "")
            score = rec.get("weighted_score", "?")
            dealer = rec.get("dealer_name", "Autohaus")
            lines.append(f"### {medals.get(w.rank, f'Platz {w.rank}')}: {w.vehicle_name}")
            lines.append(f"- **Inserat:** [{w.listing_id}]({url}) | **Autohaus:** {dealer} | **Phase-1-Score:** **{score} / 100**")
            lines.append(f"- **Warum dieser Platz:** {w.why_this_rank}")
            if w.inspection_checklist:
                lines.append("- **Checkliste fürs Autohaus:**")
                for chk in w.inspection_checklist:
                    lines.append(f"  - {chk}")
            lines.append("")

        if final_decision.runner_ups_rejected:
            lines.append("### Knapp ausgeschieden (Plätze 4–6)")
            for rej in final_decision.runner_ups_rejected:
                lines.append(f"- {rej}")
            lines.append("")

        lines.append(f"> **Gesamtempfehlung:** {final_decision.overall_recommendation}")
        lines.append("")

    lines.append("## Vollständige Rangliste (Phase 1 — Einzel-Tiefenprüfung)")
    lines.append("")
    lines.append("| # | Punkte | Fahrzeug | Autohaus | Design | Größe | Innen | Ausst. | Sicherh. | Technik | Unterh. | Spaß | Link |")
    lines.append("|---:|:---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for idx, r in enumerate(ranked_results, 1):
        ev = r["evaluation"]
        lines.append(
            f"| {idx} | **{r['weighted_score']:.1f}** | {ev['identified_vehicle'][:65]} | {r['dealer_name'][:22]} "
            f"| {ev['design_sportiness_score']:.1f} | {ev['size_practicality_score']:.1f} "
            f"| {ev['interior_quality_score']:.1f} | {ev['equipment_modernity_score']:.1f} "
            f"| {ev['safety_beginner_score']:.1f} | {ev['reliability_condition_score']:.1f} "
            f"| {ev['running_costs_score']:.1f} | {ev['driving_fun_score']:.1f} "
            f"| [mobile.de]({r['url']}) |"
        )
    lines.append("")

    lines.append("## Detail-Dossiers aller geprüften Fahrzeuge")
    lines.append("")
    for idx, r in enumerate(ranked_results, 1):
        ev = r["evaluation"]
        lines.append(f"### {idx}. {ev['identified_vehicle']} — **{r['weighted_score']:.1f} / 100**")
        lines.append(f"- **Autohaus:** {r['dealer_name']} | **Fotos analysiert:** {r['images_analyzed']} | **Websuchen:** {len(r['search_queries'])} | [Zum Inserat]({r['url']})")
        lines.append(f"- **Fazit:** {ev['verdict_summary']}")
        if ev.get("strengths"):
            lines.append(f"- **Stärken:** {' · '.join(ev['strengths'])}")
        if ev.get("weaknesses_and_risks"):
            lines.append(f"- **Schwächen & Risiken:** {' · '.join(ev['weaknesses_and_risks'])}")
        lines.append("")

    if errors:
        lines.append("## Fehlerhafte Einträge")
        for err in errors:
            lines.append(f"- `{err['listing_id']}` ({err.get('title', '')}): {err['error']}")
        lines.append("")

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Einmaliger Preis-Blinder Top-20-Autohaus-Evaluator -> Top 3")
    parser.add_argument("--input", default="data/dataset_mobile_de_top20_dealers_noprice.json")
    parser.add_argument("--output-json", default="data/top3_dealer_final_report.json")
    parser.add_argument("--output-md", default="data/top3_dealer_final_report.md")
    parser.add_argument("--model", default=os.getenv("NVIDIA_MODEL", DEFAULT_MODEL))
    parser.add_argument("--api-base-url", default=os.getenv("NVIDIA_API_BASE_URL", DEFAULT_API_BASE_URL))
    parser.add_argument("--max-images", type=int, default=8)
    parser.add_argument("--max-tool-rounds", type=int, default=3)
    parser.add_argument("--finalists", type=int, default=6)
    parser.add_argument("--limit", type=int, default=20)
    args = parser.parse_args()

    nvidia_api_key = os.getenv("NVIDIA_API_KEY", "").strip()
    tavily_api_key = os.getenv("TAVILY_API_KEY", "").strip()
    if not nvidia_api_key:
        raise SystemExit("NVIDIA_API_KEY ist nicht gesetzt.")

    items = json.loads(Path(args.input).read_text(encoding="utf-8"))
    # Sicherheitsnetz: Nur Autohäuser durchlassen
    dealer_items = [
        x for x in items if str((x.get("dealerDetails") or {}).get("sellerType") or "").lower() == "dealer"
    ][: args.limit]
    logger.info("Geladen: %d Autohaus-Fahrzeuge aus %s (preis-blind).", len(dealer_items), args.input)

    results: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    out_json_path = Path(args.output_json)
    out_md_path = Path(args.output_md)

    for idx, item in enumerate(dealer_items, 1):
        lid = str(item.get("id"))
        dealer_name = (item.get("dealerDetails") or {}).get("name") or "Autohaus"
        logger.info("=== [%d/%d] Starte isolierte Prüfung für %s ===", idx, len(dealer_items), lid)
        try:
            ev, queries, img_count = evaluate_single_car(
                item=item,
                api_key=nvidia_api_key,
                tavily_api_key=tavily_api_key,
                model=args.model,
                api_base_url=args.api_base_url,
                max_images=args.max_images,
                max_tool_rounds=args.max_tool_rounds,
            )
            w_score = compute_weighted_score(ev)
            logger.info(
                "  -> ERGEBNIS %s | %s | Score=%.2f/100 (Des=%.1f Gr=%.1f Inn=%.1f Aus=%.1f Sich=%.1f Tech=%.1f Unt=%.1f Spaß=%.1f)",
                lid,
                ev.identified_vehicle[:45],
                w_score,
                ev.design_sportiness_score,
                ev.size_practicality_score,
                ev.interior_quality_score,
                ev.equipment_modernity_score,
                ev.safety_beginner_score,
                ev.reliability_condition_score,
                ev.running_costs_score,
                ev.driving_fun_score,
            )
            results.append(
                {
                    "listing_id": lid,
                    "url": item.get("url", ""),
                    "title": item.get("title", ""),
                    "dealer_name": dealer_name,
                    "images_analyzed": img_count,
                    "search_queries": queries,
                    "weighted_score": w_score,
                    "evaluation": ev.model_dump(),
                }
            )
        except Exception as exc:  # noqa: BLE001
            logger.error("Fehler bei %s: %s", lid, exc)
            errors.append({"listing_id": lid, "title": item.get("title", ""), "error": str(exc)})

        # Zwischenstand speichern
        sorted_partial = sorted(results, key=lambda r: r["weighted_score"], reverse=True)
        out_json_path.write_text(
            json.dumps(
                {"model": args.model, "weights": WEIGHTS, "results": sorted_partial, "errors": errors, "final_top3": None},
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        time.sleep(2)

    ranked = sorted(results, key=lambda r: r["weighted_score"], reverse=True)

    final_decision: Optional[FinalTop3Decision] = None
    if len(ranked) >= 3:
        top_n = ranked[: min(args.finalists, len(ranked))]
        logger.info("=== PHASE 2: Starte Direktvergleich-Finale mit Top %d Kandidaten ===", len(top_n))
        final_decision = run_phase2_final_jury(
            finalists=top_n,
            api_key=nvidia_api_key,
            model=args.model,
            api_base_url=args.api_base_url,
        )
        for w in sorted(final_decision.top3, key=lambda x: x.rank):
            logger.info("  🏆 Platz %d: %s (%s)", w.rank, w.vehicle_name, w.listing_id)

    payload_out = {
        "model": args.model,
        "weights": WEIGHTS,
        "results": ranked,
        "errors": errors,
        "final_top3": final_decision.model_dump() if final_decision else None,
    }
    out_json_path.write_text(json.dumps(payload_out, ensure_ascii=False, indent=2), encoding="utf-8")

    md_text = render_markdown_report(ranked, final_decision, errors, args.model)
    out_md_path.write_text(md_text, encoding="utf-8")
    logger.info("Report gespeichert unter %s und %s", out_json_path, out_md_path)

    gh_summary = os.getenv("GITHUB_STEP_SUMMARY")
    if gh_summary:
        with open(gh_summary, "a", encoding="utf-8") as f:
            f.write(md_text + "\n")
        logger.info("Markdown-Report auch in GITHUB_STEP_SUMMARY geschrieben.")


if __name__ == "__main__":
    main()
