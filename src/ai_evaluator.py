from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass
from typing import Optional

import requests
from google import genai
from google.genai import types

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
_UNAVAILABLE_MODELS: set[str] = set()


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
            resp = requests.get(url, headers=_IMAGE_HEADERS, timeout=10)
            if resp.status_code != 200:
                continue
            content_type = (resp.headers.get("Content-Type") or "").split(";")[0].strip().lower()
            if content_type == "image/jpg":
                content_type = "image/jpeg"
            if content_type not in _ALLOWED_IMAGE_MIMES:
                # Fallback anhand Magic Bytes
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


def _build_system_instruction(
    profile: ProfileConfig,
    ai_cfg: AIConfig,
    allow_no_photos: bool = False,
) -> str:
    preferred = "\n".join(f"  - {t}" for t in profile.preferred_traits) or "  - Keine besonderen Angaben"
    avoid = "\n".join(f"  - {t}" for t in profile.avoid_traits) or "  - Keine besonderen Angaben"

    search_clause = (
        "1. **Community-Robustheit & Erstwagen-Kosten (AKTIVE GOOGLE-SUCHE PFLICHT):**\n"
        "   - Recherchiere per Google-Suche gezielt nach genau dieser Kombination aus **Modell, Baureihe, Motorisierung/Motorcode, Getriebe und Baujahr** (Foren wie Motor-Talk, ADAC, TÜV-Report, Gebrauchtwagen-Erfahrungsberichte)."
        if ai_cfg.use_google_search
        else "1. **Community-Robustheit & Erstwagen-Kosten (TIEFES FACHWISSEN):**\n"
        "   - Bewerte präzise anhand deines Fachwissens (Motor-Talk, ADAC, TÜV-Report, bekannte Motorcodes wie M54, M47, N47, M112, OM646, EA888, 1.8T, R18A2, MZR) genau diese Kombination aus **Modell, Baureihe, Motorisierung/Motorcode, Getriebe und Baujahr**."
    )

    no_photo_clause = (
        "   - Falls KEINE Fotos übergeben wurden (z. B. reiner URL-Testlauf ohne Scraper-Zugang), bewerte `aesthetics_score` streng anhand von Baureihe, Karosserieform (z. B. Coupé, Roadster, Cabrio, Limousine, Kombi), Ausstattungslinie (Avantgarde, S-Line, Highline, Exclusive Sport, Leder, Xenon, Alufelgen) und Pflege-Signalen im Titel (z. B. 1. Hand, TÜV neu, scheckheftgepflegt). Halte trotzdem die Ziel-Durchlassquote von ca. 5 % strikt ein!"
        if allow_no_photos
        else "   - Falls KEINE brauchbaren Fotos vorliegen, darf `aesthetics_score` maximal 5 sein (kein Blindkauf-Alert!)."
    )

    return f"""Du bist ein extrem kritischer, unbestechlicher deutscher Kfz-Gutachter, Werkstattmeister und Gebrauchtwagen-Szene-Kenner.
Deine Aufgabe ist es, mobile.de-Inserate für einen privaten Erstwagen-Käufer gnadenlos zu prüfen.

GOLDENE REGEL (ULTRA-PINGELIG):
- Deine Ziel-Durchlassquote liegt bei ca. 5 % (nur ungefähr 1 von 20 Inseraten darf `send_alert: true` bekommen!).
- Durchschnittliche, mittelmäßige, überteuerte, langweilige oder riskante Autos MÜSSEN abgelehnt werden (`send_alert: false`).
- Im Zweifel IMMER ablehnen. Nur echte Ausnahme-Deals („Hidden Gems“), bei denen ALLE 4 Dimensionen gleichzeitig überzeugen, kommen durch.

SUCHPROFIL DES KÄUFERS:
{profile.description}

Bevorzugte Merkmale:
{preferred}

Explizit unerwünscht:
{avoid}

DEINE 4 PFLICHTDIMENSIONEN (alle müssen streng bewertet werden):
{search_clause}
   - Prüfe konkret auf bekannte Geldgrab-Probleme: Steuerkettenlängung, hoher Ölverbrauch, Rostnester (Schweller, Hinterachse, Radläufe), anfällige Automatik-/DSG-Getriebe, Elektronik- oder Turbo-Probleme.
   - Bewerte realistisch die Wartungs-, Ersatzteil-, Versicherungs- und Reparaturkosten für einen Erstwagen.
   - Bekannter Problem-Motor oder teures Geldgrab -> `robustness_score` <= 5 und SOFORT `send_alert: false`.

2. **Preis-Leistungs-Check:**
   - Vergleiche den aufgerufenen Preis (bzw. das Budget-Segment bis 4.500 €, falls der exakte Preis nicht übertragen wurde) realistisch mit dem deutschen Gebrauchtwagenmarkt für dieses Baujahr, diese Laufleistung, Motorisierung, Ausstattung und Zustand.
   - Marktüblicher Durchschnittspreis -> maximal `price_score` 6–7 (kein Alert!).
   - Nur ein echter, nachvollziehbarer Preis-Leistungs-Deal bekommt `price_score` >= 8.

3. **„Hidden Gem“-Optik, Sportlichkeit & Foto-Zustand (Vision-Check):**
   - Prüfe die beigefügten Fotos kritisch auf: Spaltmaße, Farbunterschiede (Nachlackierung/Unfall), Rostansätze, Zustand von Felgen/Reifen/Scheinwerfern, abgegriffenes Lenkrad/Sitze, Seriosität der Fotolocation.
   - Prüfe die Ästhetik: Sieht das Auto sportlich, gepflegt, zeitlos schick und nach „Hidden Gem“ aus? Langweilige Basis-Optik, hässliche Stahlfelgen/Radkappen-Tristesse oder verbastelte Tuning-Buden -> `aesthetics_score` <= 6.
{no_photo_clause}
   - Wähle `best_image_index` (0-basiert) für das beste, schönste Hauptfoto des Autos.

4. **Gesamt-Urteil:**
   - `overall_score` (1.0–10.0) streng vergeben.
   - Setze `send_alert: true` AUSSCHLIESSLICH dann, wenn `overall_score >= {ai_cfg.min_overall_score}` UND jede Einzeldimension >= {ai_cfg.min_dimension_score} ist UND keine versteckten Red Flags bestehen.
   - Antworte ausschließlich auf Deutsch und präzise ohne Füllwörter."""


def _extract_json_from_text(text: str) -> dict:
    """Robuster JSON-Extraktor für den Fallback-Modus ohne response_mime_type."""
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


def evaluate_listing_with_gemini(
    listing: Listing,
    profile: ProfileConfig,
    ai_cfg: AIConfig,
    secrets: SecretsConfig,
    allow_no_photos: bool = False,
) -> EvaluationOutcome:
    """Bewertet ein Inserat mit Gemini Vision (+ optional Google Search Grounding) + strukturiertem JSON."""
    if not secrets.gemini_api_key:
        raise ValueError("GEMINI_API_KEY muss als Secret/Env gesetzt sein.")

    downloaded_images = download_listing_images(listing.image_urls, max_images=ai_cfg.max_images_per_listing)
    logger.info(
        "Starte KI-Prüfung für %s (%s) mit %d geladenen Foto(s) ...",
        listing.listing_id,
        listing.title[:60],
        len(downloaded_images),
    )

    client = genai.Client(api_key=secrets.gemini_api_key)
    system_instruction = _build_system_instruction(profile, ai_cfg, allow_no_photos=allow_no_photos)

    user_prompt = (
        "Prüfe das folgende mobile.de-Inserat extrem streng anhand aller 4 Pflichtdimensionen.\n\n"
        f"{listing.formatted_summary_lines()}\n\n"
        f"Anzahl beigefügter Fotos: {len(downloaded_images)} (Indizes 0 bis {max(0, len(downloaded_images) - 1)})."
    )

    contents: list = [user_prompt]
    for img in downloaded_images:
        contents.append(types.Part.from_bytes(data=img.data, mime_type=img.mime_type))

    models_to_try = [m for m in [ai_cfg.model, ai_cfg.fallback_model] if m]
    models_to_try = list(dict.fromkeys(models_to_try))
    available_models = [m for m in models_to_try if m not in _UNAVAILABLE_MODELS]
    if available_models:
        models_to_try = available_models

    last_error: Optional[Exception] = None

    for model_name in models_to_try:
        model_unavailable = False
        # Erst Versuch mit Search Grounding + Structured Output; falls API das ablehnt, Fallback auf Search + JSON-Prompt
        for use_structured_mime in (True, False):
            if model_unavailable:
                break
            prompt_contents = contents
            if not use_structured_mime:
                schema_hint = json.dumps(AIEvaluation.model_json_schema(), ensure_ascii=False)
                prompt_contents = [
                    user_prompt
                    + f"\n\nAntworte AUSSCHLIESSLICH mit einem validen JSON-Objekt gemäß diesem Schema:\n{schema_hint}",
                    *contents[1:],
                ]

            config_kwargs: dict = {
                "system_instruction": system_instruction,
                "temperature": 0.15,
            }
            if ai_cfg.use_google_search:
                config_kwargs["tools"] = [types.Tool(google_search=types.GoogleSearch())]
            if use_structured_mime:
                config_kwargs["response_mime_type"] = "application/json"
                config_kwargs["response_schema"] = AIEvaluation

            config = types.GenerateContentConfig(**config_kwargs)

            rate_limited_attempts = 0
            for attempt in range(1, 4):
                try:
                    response = client.models.generate_content(
                        model=model_name,
                        contents=prompt_contents,
                        config=config,
                    )

                    evaluation: Optional[AIEvaluation] = None
                    if use_structured_mime and getattr(response, "parsed", None) is not None:
                        parsed = response.parsed
                        evaluation = parsed if isinstance(parsed, AIEvaluation) else AIEvaluation.model_validate(parsed)
                    elif response.text:
                        evaluation = AIEvaluation.model_validate(_extract_json_from_text(response.text))

                    if evaluation is None:
                        raise RuntimeError("Leere oder unparsebare Antwort von Gemini erhalten.")

                    # Index-Absicherung
                    if not downloaded_images or evaluation.best_image_index >= len(downloaded_images):
                        evaluation.best_image_index = 0

                    # Suchanfragen aus Grounding-Metadaten für Logging extrahieren
                    search_queries: list[str] = []
                    if response.candidates:
                        gm = getattr(response.candidates[0], "grounding_metadata", None)
                        if gm and getattr(gm, "web_search_queries", None):
                            search_queries = list(gm.web_search_queries)

                    return EvaluationOutcome(
                        evaluation=evaluation,
                        downloaded_images=downloaded_images,
                        search_queries=search_queries,
                        model_used=model_name,
                    )
                except Exception as exc:  # noqa: BLE001
                    last_error = exc
                    msg = str(exc).lower()
                    # Bei 404 (Modell eingestellt/nicht verfügbar) sofort zum Fallback wechseln
                    if "404" in msg or "not_found" in msg or "no longer available" in msg:
                        logger.warning("Gemini-Modell %s nicht verfügbar (404) — wechsle direkt zum Fallback.", model_name)
                        _UNAVAILABLE_MODELS.add(model_name)
                        model_unavailable = True
                        break
                    # Bei 429/Resource Exhausted/503 kurz warten und retry; nach 3x sofort zum Fallback-Modell
                    if any(code in msg for code in ("429", "resource_exhausted", "quota", "503", "overloaded")):
                        rate_limited_attempts += 1
                        wait_sec = 5 * attempt
                        logger.warning(
                            "Gemini Rate-Limit/Überlastung (%s, Versuch %d/3) — warte %ds ...",
                            model_name,
                            attempt,
                            wait_sec,
                        )
                        time.sleep(wait_sec)
                        if rate_limited_attempts >= 3:
                            model_unavailable = True
                        continue
                    # Bei 400 (z. B. structured mime + search nicht kombiniert unterstützt) direkt Fallback testen
                    if use_structured_mime and ("400" in msg or "invalid_argument" in msg or "mime" in msg):
                        logger.info("Kombination Search+JSON-MIME auf %s abgelehnt — nutze JSON-Text-Fallback.", model_name)
                        break
                    logger.warning("Gemini-Fehler (%s, Versuch %d/3): %s", model_name, attempt, exc)
                    time.sleep(2)

    raise RuntimeError(f"KI-Bewertung nach allen Versuchen fehlgeschlagen: {last_error}")
