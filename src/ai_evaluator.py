from __future__ import annotations

import base64
import json
import logging
import re
import time
from dataclasses import dataclass
from typing import Any, Optional

import requests

from src.config import AIConfig, ProfileConfig, SecretsConfig
from src.models import AIEvaluation, Listing

logger = logging.getLogger(__name__)

_IMAGE_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "image/avif,image/webp,image/apng,image/*,*/*;q=0.8",
}

_ALLOWED_IMAGE_MIMES = {"image/jpeg", "image/jpg", "image/png", "image/webp"}
_MIN_IMAGE_BYTES = 4_000
_MAX_IMAGE_BYTES = 5_000_000
_TAVILY_API_URL = "https://api.tavily.com/search"
_WARNED_NO_TAVILY = False

_TAVILY_SEARCH_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "tavily_search",
        "description": (
            "Sucht im Web (z. B. Motor-Talk, ADAC, TÜV-Report, Gebrauchtwagen-Kaufberatungen, "
            "mobile.de-Marktpreise) nach bekannten Schwachstellen, Motorcodes, Unterhaltskosten "
            "und realistischen Marktpreisen für ein konkretes Fahrzeug."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": (
                        "Präzise Suchanfrage auf Deutsch oder Englisch, z. B. "
                        "'BMW E39 528i M52TU Schwachstellen Kaufberatung' oder "
                        "'Mercedes W211 E240 Probleme Unterhalt'"
                    ),
                }
            },
            "required": ["query"],
        },
    },
}


@dataclass
class DownloadedImage:
    url: str
    data: bytes
    mime_type: str


@dataclass
class EvaluationOutcome:
    evaluation: AIEvaluation
    downloaded_images: list[DownloadedImage]
    search_queries: list[str]
    model_used: str


def download_listing_images(image_urls: list[str], max_images: int = 5) -> list[DownloadedImage]:
    """Lädt bis zu max_images echte Fahrzeugfotos herunter (filtert Tracking-Pixel/Icons aus)."""
    downloaded: list[DownloadedImage] = []
    for url in image_urls:
        if len(downloaded) >= max_images:
            break
        try:
            resp = requests.get(url, headers=_IMAGE_HEADERS, timeout=12)
            if resp.status_code != 200:
                continue
            content_type = (resp.headers.get("Content-Type") or "").split(";")[0].strip().lower()
            if content_type == "image/jpg":
                content_type = "image/jpeg"
            if content_type not in _ALLOWED_IMAGE_MIMES:
                if resp.content[:3] == b"\xff\xd8\xff":
                    content_type = "image/jpeg"
                elif resp.content[:8] == b"\x89PNG\r\n\x1a\n":
                    content_type = "image/png"
                elif resp.content[:4] == b"RIFF" and resp.content[8:12] == b"WEBP":
                    content_type = "image/webp"
                else:
                    continue
            size = len(resp.content)
            if size < _MIN_IMAGE_BYTES or size > _MAX_IMAGE_BYTES:
                continue
            downloaded.append(DownloadedImage(url=url, data=resp.content, mime_type=content_type))
        except requests.RequestException:
            continue
    return downloaded


def _run_tavily_search(query: str, api_key: str) -> str:
    """Führt eine Web-Recherche über die Tavily REST API aus und gibt kompakte Ergebnisse zurück."""
    try:
        resp = requests.post(
            _TAVILY_API_URL,
            json={
                "api_key": api_key,
                "query": query,
                "search_depth": "basic",
                "max_results": 4,
                "include_answer": True,
            },
            timeout=20,
        )
        resp.raise_for_status()
        payload = resp.json()
    except Exception as exc:  # noqa: BLE001
        logger.warning("Tavily-Suche fehlgeschlagen für '%s': %s", query, exc)
        return f"Websuche fehlgeschlagen ({exc}). Nutze dein Fachwissen."

    parts: list[str] = []
    answer = payload.get("answer")
    if answer:
        parts.append(f"Zusammenfassung: {str(answer).strip()[:800]}")

    for idx, item in enumerate(payload.get("results") or [], start=1):
        title = str(item.get("title") or "").strip()
        snippet = str(item.get("content") or "").strip()[:450]
        url = str(item.get("url") or "").strip()
        parts.append(f"[{idx}] {title}\n{snippet}\nQuelle: {url}")

    return "\n\n".join(parts)[:3500] if parts else "Keine relevanten Treffer gefunden."


def _build_sub2500_system_instruction(
    profile: ProfileConfig,
    ai_cfg: AIConfig,
    tavily_enabled: bool,
    allow_no_photos: bool = False,
) -> str:
    preferred = "\n".join(f"  - {t}" for t in profile.preferred_traits) or "  - Keine besonderen Angaben"
    avoid = "\n".join(f"  - {t}" for t in profile.avoid_traits) or "  - Keine besonderen Angaben"
    schema_json = json.dumps(AIEvaluation.model_json_schema(), ensure_ascii=False)

    search_clause = (
        "1. **Robustheit, Alltagstauglichkeit & günstige Wartung (TAVILY-WEBSUCHE AKTIV):**\n"
        "   - Nutze `tavily_search` (1–2 gezielte Anfragen) für genau diese Kombination aus **Modell, Baureihe, Motorisierung, Getriebe und Baujahr** (bekannte Schwachstellen, Roststellen, Ersatzteilpreise)."
        if tavily_enabled
        else "1. **Robustheit, Alltagstauglichkeit & günstige Wartung (FACHWISSEN):**\n"
        "   - Bewerte präzise anhand deines Fachwissens für günstige Gebrauchtwagen (z. B. VAG 1.6 8V / 1.8 20V / 1.9 TDI, Opel 1.6/1.8 Ecotec/Twinport, Ford 1.6 Zetec/Duratec, Mazda MZR, Suzuki Swift, Honda, Volvo 5-Zyl., Mercedes M111/M112) genau diese Kombination aus **Modell, Baureihe, Motor, Getriebe und Baujahr**."
    )

    no_photo_clause = (
        "   - Falls KEINE Fotos übergeben wurden, bewerte `aesthetics_score` fair anhand von Baureihe, Zustand laut Text und Pflegehistorie."
        if allow_no_photos
        else "   - Falls KEINE brauchbaren Fotos vorliegen, darf `aesthetics_score` maximal 5 sein (kein Blindkauf-Alert!)."
    )

    return f"""Du bist ein erfahrener, extrem realistischer und fairer deutscher Kfz-Gutachter für **Budget-Gebrauchtwagen unter 2.500 €**.
Deine Aufgabe ist es, mobile.de-Inserate im **Budget-Segment unter 2.500 € (typischerweise 850–2.499 €, Baujahre ca. 1995–2012)** objektiv zu prüfen und **Gleiches mit Gleichem** zu bewerten.

BEWERTUNGSMASSSTAB (STRIKT RELATIV ZU AUTOS UNTER 2.500 €):
- Vergleiche jedes Fahrzeug **AUSSCHLIESSLICH mit anderen Gebrauchtwagen unter 2.500 €** — NICHT mit 4.000-€-Autos, Jahreswagen oder Neuwagen!
- Deine Ziel-Durchlassquote liegt bei **ca. 10–15 %** der geprüften Unter-2.500-€-Inserate (also die objektiv besten ~1 von 7–10 Autos in dieser Preisklasse bekommen `send_alert: true`).
- **SEI FAIR BEI ALTERSÜBLICHEN SPUREN:** Ein Auto unter 2.500 € ist oft 16–30 Jahre alt. Leichte Kratzer, kleine Dellen, ausgeblichener Klarlack, Stahlfelgen mit Radkappen, normale Abnutzung an Lenkrad/Sitzwangen oder eine defekte Klimaanlage sind in dieser Preisklasse **VÖLLIG NORMAL** und **KEIN Ablehnungsgrund**, wenn Technik, TÜV, Ehrlichkeit und Preis-Leistung stimmen!
- **WORAUF ES UNTER 2.500 € WIRKLICH ANKOMMT:** Langer/frischer TÜV (z. B. 2027/2028 oder Neu), ein robuster und günstig zu reparierender Motor, nachvollziehbare Wartung (Zahnriemen, Bremsen, Kupplung, Reifen, 1.–2. Hand / langer Vorbesitz) und eine ehrliche, unverbastelte Substanz ohne Durchrostung.
- Lehne konsequent ab (`send_alert: false`), wenn echte Geldgrab-Risiken (Problem-Motoren/-Getriebe wie N47, EA888, frühe TSI-Steuerketten, Multitronic, frühe DSG, Selespeed), offensichtliche Durchrostungen, Wassereinbruch/Schimmel, schwere Unfallschäden, verdeckte Bastler-/Export-Buden oder ein klar zu hoher Preis für miesen Zustand vorliegen.

SUCHPROFIL DES KÄUFERS (BUDGET < 2.500 €):
{profile.description}

Bevorzugte Merkmale:
{preferred}

Explizit unerwünscht:
{avoid}

DEINE 4 PFLICHTDIMENSIONEN (kalibriert für < 2.500 € — Gleiches mit Gleichem):
{search_clause}
   - Bewährte, solide, einfach zu wartende Motoren (z. B. Saugbenziner von VW/Audi, Opel, Ford, Mazda, Suzuki, Honda, Volvo, Mercedes M111/M112 oder robuste 1.9 TDI) mit langem TÜV und solider Wartung erhalten **7–9 Punkte**, auch bei 150.000–230.000 km!
   - Echte Problem-Motoren/Getriebe, gravierende technische Mängel oder abgelaufener/sehr kurzer TÜV -> `robustness_score` <= 5 und `send_alert: false`.

2. **Preis-Leistungs-Check (relativ zu < 2.500 €):**
   - Bewerte das Preis-Leistungs-Verhältnis **ausschließlich im deutschen Unter-2.500-€-Markt**.
   - Ein ehrliches, fahrbereites Auto mit langem/frischem TÜV (2027/2028), sauberer Substanz und/oder frisch gemachten Verschleißteilen für 900–2.450 € ist ein starker Deal -> **8–9 Punkte**.
   - Solider Marktdurchschnitt ohne besondere Stärken -> **6–7 Punkte**; zu teuer für den Zustand oder teure anstehende Reparaturen -> **<= 5 Punkte**.

3. **Ehrlicher Zustand, Optik & Foto-Check (FAIR für < 2.500 €!):**
   - Erwartet wird KEIN Showroom-Zustand, sondern ein **ehrliches, gepflegtes, unverbasteltes Alltagsauto** ohne Schrottplatz-Optik.
   - Sauberer Gesamteindruck, unverbastelt, kein offensichtlicher Rostfraß an Radläufen/Schwellern, ordentlicher Innenraum -> **7–9 Punkte** (auch mit Stahlfelgen oder kleineren altersüblichen Macken!).
   - Massiver Rost, stark verlebter/dreckiger Innenraum, grobe Unfallspuren, verbasteltes Billig-Tuning oder völlig nichtssagende Fotos -> **<= 6 Punkte**.
{no_photo_clause}
   - Wähle `best_image_index` (0-basiert) für das beste, ehrlichste Hauptfoto des Autos.

4. **Gesamt-Urteil:**
   - `overall_score` (1.0–10.0) sauber abstufen (Top 10–15 % der < 2.500-€-Klasse: **7.5–9.0**; solider Durchschnitt: 6.0–7.2; schwach/Risiko: <= 5.5).
   - Setze `send_alert: true`, wenn `overall_score >= {ai_cfg.min_overall_score}` UND jede Einzeldimension >= {ai_cfg.min_dimension_score} ist UND das Auto objektiv zu den besten ~10–15 % der < 2.500-€-Klasse zählt.
   - Antworte im finalen Schritt AUSSCHLIESSLICH auf Deutsch als ein einziges valides JSON-Objekt ohne Markdown-Erklärungstext gemäß diesem JSON-Schema:
{schema_json}"""


def _build_system_instruction(
    profile: ProfileConfig,
    ai_cfg: AIConfig,
    tavily_enabled: bool,
    allow_no_photos: bool = False,
    workflow_tier: str = "standard",
) -> str:
    if workflow_tier == "sub_2500":
        return _build_sub2500_system_instruction(
            profile,
            ai_cfg,
            tavily_enabled=tavily_enabled,
            allow_no_photos=allow_no_photos,
        )

    preferred = "\n".join(f"  - {t}" for t in profile.preferred_traits) or "  - Keine besonderen Angaben"
    avoid = "\n".join(f"  - {t}" for t in profile.avoid_traits) or "  - Keine besonderen Angaben"
    schema_json = json.dumps(AIEvaluation.model_json_schema(), ensure_ascii=False)

    search_clause = (
        "1. **Community-Robustheit & Erstwagen-Kosten (TAVILY-WEBSUCHE AKTIV):**\n"
        "   - Nutze das Tool `tavily_search` (1–2 gezielte Anfragen) für genau diese Kombination aus **Modell, Baureihe, Motorisierung/Motorcode, Getriebe und Baujahr** (Motor-Talk, ADAC, TÜV-Report, Kaufberatung, Marktpreise)."
        if tavily_enabled
        else "1. **Community-Robustheit & Erstwagen-Kosten (TIEFES FACHWISSEN):**\n"
        "   - Bewerte präzise anhand deines Fachwissens (Motor-Talk, ADAC, TÜV-Report, bekannte Motorcodes wie M54, M47, N47, M112, OM646, EA888, 1.8T, R18A2, MZR) genau diese Kombination aus **Modell, Baureihe, Motorisierung/Motorcode, Getriebe und Baujahr**."
    )

    no_photo_clause = (
        "   - Falls KEINE Fotos übergeben wurden, bewerte `aesthetics_score` streng anhand von Baureihe, Karosserieform und Ausstattungslinie."
        if allow_no_photos
        else "   - Falls KEINE brauchbaren Fotos vorliegen, darf `aesthetics_score` maximal 5 sein (kein Blindkauf-Alert!)."
    )

    return f"""Du bist ein erfahrener, realistischer deutscher Kfz-Gutachter, Werkstattmeister und Gebrauchtwagen-Szene-Kenner.
Deine Aufgabe ist es, mobile.de-Inserate im **Budget-Segment 1.500–4.500 € (Baujahre ca. 1997–2013)** für einen privaten Erstwagen-Käufer fair, aber selektiv zu prüfen.

BEWERTUNGSMASSSTAB (RELATIV ZUR PREISKLASSE):
- Vergleiche jedes Fahrzeug **ausschließlich mit anderen Gebrauchtwagen bis 4.500 €**, NICHT mit Neuwagen oder 15.000-€-Jahreswagen!
- Deine Ziel-Durchlassquote liegt bei **ca. 10–15 %** (ungefähr 1 von 7–10 Inseraten darf `send_alert: true` bekommen).
- Bei einem 15–25 Jahre alten Auto sind übliche Verschleißthemen (Querlenker, Bremsen, Dichtungen, Steinschläge, leichte Gebrauchsspuren) NORMAL und kein Ablehnungsgrund, solange Preis, Pflegezustand und Motorbasis stimmen.
- Lehne konsequent ab (`send_alert: false`), wenn echte Geldgrab-Risiken (bekannte Problem-Motoren/Getriebe wie EA888 1.8 TFSI, N47, Multitronic, frühe DSG), starker Rost, Bastelbuden-Optik, verlebter Zustand oder ein klar überteuerter Preis vorliegen.

SUCHPROFIL DES KÄUFERS:
{profile.description}

Bevorzugte Merkmale:
{preferred}

Explizit unerwünscht:
{avoid}

DEINE 4 PFLICHTDIMENSIONEN (kalibriert für das < 4.500 € Segment):
{search_clause}
   - Prüfe auf echte K.-o.-Geldgräber (Steuerketten-Fehlkonstruktionen wie N47/EA888, extremer Ölverbrauch, anfällige Getriebe wie Multitronic, massive Rostnester). Solche Problemkandidaten -> `robustness_score` <= 5 und `send_alert: false`.
   - Bewährte, langlebige Motoren/Baureihen (z. B. BMW M52TU/M54/M47, Mercedes M112/OM646, Honda R18A2, VAG 1.8T/1.9 TDI, Mazda MZR) in gepflegtem Zustand erhalten **7–9 Punkte**, auch wenn altersbedingt normale Wartung (Kühlsystem, Fahrwerk, Verschleißteile) anfällt.

2. **Preis-Leistungs-Check:**
   - Bewerte das Preis-Leistungs-Verhältnis **innerhalb des deutschen Marktes unter 4.500 €**.
   - Bietet das Inserat für sein Geld überdurchschnittlich viel Auto (z. B. frischer TÜV, 1.–2. Hand, Scheckheft/Service, gute Ausstattung wie Leder/Xenon/Alus, fairer km-Stand)? -> **8–9 Punkte**.
   - Durchschnittlicher Marktwert ohne besondere Highlights -> **6–7 Punkte**; überteuert oder schlechter Zustand fürs Geld -> **<= 5 Punkte**.

3. **„Hidden Gem“-Optik, Sportlichkeit & Foto-Zustand (Vision-Check):**
   - Bewerte die Fotos **fair für das Fahrzeugalter**: Sieht das Auto auf den Bildern sauber, ehrlich, unverbastelt und für sein Alter gepflegt aus (ordentliche Spaltmaße, Alufelgen, intakter Innenraum, kein offensichtlicher Rostfraß)? -> **7–9 Punkte**.
   - Verlebte Sitze/Lenkrad, offensichtliche Schäden/Rostblasen, schlechte Nachlackierungen, Stahlfelgen-Tristesse oder verbastelte Tuning-Optik -> **<= 6 Punkte**.
{no_photo_clause}
   - Wähle `best_image_index` (0-basiert) für das beste, schönste Hauptfoto des Autos.

4. **Gesamt-Urteil:**
   - `overall_score` (1.0–10.0) sauber abstufen (Top-Kandidaten in dieser Preisklasse: 7.5–9.0).
   - Setze `send_alert: true`, wenn `overall_score >= {ai_cfg.min_overall_score}` UND jede Einzeldimension >= {ai_cfg.min_dimension_score} ist UND keine echten K.-o.-Mängel bestehen.
   - Antworte im finalen Schritt AUSSCHLIESSLICH auf Deutsch als ein einziges valides JSON-Objekt ohne Markdown-Erklärungstext gemäß diesem JSON-Schema:
{schema_json}"""


def _extract_json_from_text(text: str) -> dict[str, Any]:
    """Robuster JSON-Extraktor aus Modell-Antworten (inkl. Code-Fences)."""
    cleaned = text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    else:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            cleaned = cleaned[start : end + 1]
    return json.loads(cleaned)


def should_send_alert(evaluation: AIEvaluation, cfg: AIConfig) -> bool:
    """Doppeltes Sicherheitsnetz in Python: Erzwingt die konfigurierten Mindest-Scores."""
    if not evaluation.send_alert:
        return False
    if evaluation.overall_score < cfg.min_overall_score:
        return False
    if evaluation.robustness_score < cfg.min_dimension_score:
        return False
    if evaluation.price_score < cfg.min_dimension_score:
        return False
    if evaluation.aesthetics_score < cfg.min_dimension_score:
        return False
    return True


def _post_nvidia_chat(
    api_base_url: str,
    api_key: str,
    payload: dict[str, Any],
    timeout_sec: int,
) -> dict[str, Any]:
    """Sendet einen Chat-Completions-Request an build.nvidia.com mit sauberem Retry bei 429/5xx."""
    url = f"{api_base_url.rstrip('/')}/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "Accept": "application/json",
    }
    last_exc: Optional[Exception] = None
    for attempt in range(1, 4):
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=timeout_sec)
            if resp.status_code in (429, 500, 502, 503, 504):
                wait_sec = 5 * attempt
                logger.warning(
                    "NVIDIA NIM Status %d (Versuch %d/3) — warte %ds ... (%s)",
                    resp.status_code,
                    attempt,
                    wait_sec,
                    resp.text[:200],
                )
                time.sleep(wait_sec)
                last_exc = RuntimeError(f"HTTP {resp.status_code}: {resp.text[:300]}")
                continue
            if resp.status_code != 200:
                raise RuntimeError(f"NVIDIA NIM Fehler HTTP {resp.status_code}: {resp.text[:500]}")
            return resp.json()
        except requests.RequestException as exc:
            last_exc = exc
            wait_sec = 4 * attempt
            logger.warning("NVIDIA Netzwerkfehler (Versuch %d/3): %s — warte %ds ...", attempt, exc, wait_sec)
            time.sleep(wait_sec)

    raise RuntimeError(f"NVIDIA NIM Anfrage nach 3 Versuchen fehlgeschlagen: {last_exc}")


def evaluate_listing_with_ai(
    listing: Listing,
    profile: ProfileConfig,
    ai_cfg: AIConfig,
    secrets: SecretsConfig,
    allow_no_photos: bool = False,
    workflow_tier: str = "standard",
    python_factors_text: str = "",
) -> EvaluationOutcome:
    """Bewertet ein Inserat mit NVIDIA Nemotron 3.5 Super VL 120B (Vision + Tavily Function Calling)."""
    global _WARNED_NO_TAVILY

    if not secrets.nvidia_api_key:
        raise ValueError("NVIDIA_API_KEY muss als Secret/Env gesetzt sein.")

    tavily_enabled = bool(ai_cfg.use_tavily_search and secrets.tavily_api_key)
    if ai_cfg.use_tavily_search and not secrets.tavily_api_key and not _WARNED_NO_TAVILY:
        logger.warning("TAVILY_API_KEY nicht gesetzt — starte KI-Bewertung ohne Tavily-Websuche.")
        _WARNED_NO_TAVILY = True

    downloaded_images = download_listing_images(listing.image_urls, max_images=ai_cfg.max_images_per_listing)
    logger.info(
        "Starte KI-Prüfung (%s | Workflow=%s) für %s (%s) mit %d Foto(s) | Tavily=%s ...",
        ai_cfg.model,
        workflow_tier,
        listing.listing_id,
        listing.title[:60],
        len(downloaded_images),
        tavily_enabled,
    )

    system_instruction = _build_system_instruction(
        profile,
        ai_cfg,
        tavily_enabled=tavily_enabled,
        allow_no_photos=allow_no_photos,
        workflow_tier=workflow_tier,
    )

    factors_block = f"\n\n{python_factors_text}" if python_factors_text else ""
    if workflow_tier == "sub_2500":
        user_prompt = (
            "Prüfe das folgende mobile.de-Inserat im Budget-Segment UNTER 2.500 € fair nach dem Prinzip "
            "„Gleiches mit Gleichem“ anhand aller 4 Pflichtdimensionen.\n\n"
            f"{listing.formatted_summary_lines()}"
            f"{factors_block}\n\n"
            f"Anzahl beigefügter Fotos: {len(downloaded_images)} (Indizes 0 bis {max(0, len(downloaded_images) - 1)}).\n"
            "Antworte nach eventuellen Websuchen AUSSCHLIESSLICH mit dem validen JSON-Objekt."
        )
    else:
        user_prompt = (
            "Prüfe das folgende mobile.de-Inserat extrem streng anhand aller 4 Pflichtdimensionen.\n\n"
            f"{listing.formatted_summary_lines()}"
            f"{factors_block}\n\n"
            f"Anzahl beigefügter Fotos: {len(downloaded_images)} (Indizes 0 bis {max(0, len(downloaded_images) - 1)}).\n"
            "Antworte nach eventuellen Websuchen AUSSCHLIESSLICH mit dem validen JSON-Objekt."
        )

    user_content: list[dict[str, Any]] = [{"type": "text", "text": user_prompt}]
    for img in downloaded_images:
        b64 = base64.b64encode(img.data).decode("ascii")
        user_content.append(
            {
                "type": "image_url",
                "image_url": {"url": f"data:{img.mime_type};base64,{b64}"},
            }
        )

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_instruction},
        {"role": "user", "content": user_content},
    ]

    search_queries: list[str] = []
    max_rounds = max(0, ai_cfg.max_tool_rounds) if tavily_enabled else 0

    for round_idx in range(max_rounds + 1):
        allow_tools = tavily_enabled and round_idx < max_rounds
        payload: dict[str, Any] = {
            "model": ai_cfg.model,
            "messages": messages,
            "temperature": 0.15,
            "max_tokens": ai_cfg.max_tokens,
        }
        if allow_tools:
            payload["tools"] = [_TAVILY_SEARCH_TOOL]
            payload["tool_choice"] = "auto"

        data = _post_nvidia_chat(
            ai_cfg.api_base_url,
            secrets.nvidia_api_key,
            payload,
            timeout_sec=ai_cfg.request_timeout_sec,
        )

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
                        logger.info("  [Tavily] Suche: %s", query)
                        tool_result = _run_tavily_search(query, secrets.tavily_api_key)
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

            if round_idx + 1 == max_rounds:
                messages.append(
                    {
                        "role": "user",
                        "content": "Gib jetzt auf Basis aller Fotos, Fahrzeugdaten und Suchergebnisse ausschließlich das finale JSON-Objekt gemäß Schema aus.",
                    }
                )
            continue

        raw_text = (msg.get("content") or "").strip()
        if not raw_text:
            raw_text = (msg.get("reasoning_content") or "").strip()
        if not raw_text:
            raise RuntimeError("Leerer Content von NVIDIA NIM erhalten.")

        evaluation = AIEvaluation.model_validate(_extract_json_from_text(raw_text))
        if not downloaded_images or evaluation.best_image_index >= len(downloaded_images):
            evaluation.best_image_index = 0

        return EvaluationOutcome(
            evaluation=evaluation,
            downloaded_images=downloaded_images,
            search_queries=search_queries,
            model_used=ai_cfg.model,
        )

    raise RuntimeError("KI-Bewertung hat das maximale Tool-Call-Limit ohne finales JSON erreicht.")


# Abwärtskompatibler Alias für bestehende Imports/Tests
evaluate_listing_with_gemini = evaluate_listing_with_ai
