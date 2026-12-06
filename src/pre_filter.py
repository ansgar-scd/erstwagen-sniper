from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal

from src.config import AppConfig, FilterConfig
from src.models import Listing, PreFilterResult

WorkflowTier = Literal["standard", "sub_2500"]
WORKFLOW_STANDARD: WorkflowTier = "standard"
WORKFLOW_SUB_2500: WorkflowTier = "sub_2500"

_NEGATION_PREFIX_RE = re.compile(r"(?:kein|keine|keinen|keiner|ohne|nicht|weder)\s+$", re.IGNORECASE)
_SELF_NEGATED_PREFIXES = ("kein ", "keine ", "ohne ", "nicht ")

_POSITIVE_MAINTENANCE_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("Zahnriemen/Steuerkette erneuert", re.compile(r"(?:zahnriemen|steuerkette)\w*\s*(?:ist\s*|wurde\s*)?(?:neu|erneuert|gemacht|gewechselt)", re.IGNORECASE)),
    ("Kupplung erneuert", re.compile(r"kupplung\s*(?:ist\s*|wurde\s*)?(?:neu|erneuert|gemacht|gewechselt)", re.IGNORECASE)),
    ("Bremsen erneuert", re.compile(r"brems(?:en|scheiben|beläge)\w*\s*(?:sind\s*|wurden\s*)?(?:neu|erneuert|gemacht|gewechselt)", re.IGNORECASE)),
    ("Frischer Service / Inspektion", re.compile(r"(?:inspektion|service|ölwechsel)\s*(?:ist\s*|wurde\s*)?(?:neu|frisch|gemacht|durchgeführt)", re.IGNORECASE)),
    ("Scheckheftgepflegt", re.compile(r"scheckheft", re.IGNORECASE)),
    ("1.–2. Hand / Langzeitbesitz", re.compile(r"(?:1\.?\s*hand|2\.?\s*hand|erste\s+hand|zweite\s+hand|rentner|seit\s+\d+\s+jahren)", re.IGNORECASE)),
    ("8-fach bereift / gute Reifen", re.compile(r"(?:8[- ]?fach\s*bereift|allwetterreifen\s*neu|ganzjahresreifen\s*neu|neue\s*(?:sommer|winter|allwetter)?reifen)", re.IGNORECASE)),
]

_MINOR_BUDGET_NOTES_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("Klimaanlage defekt/ohne Funktion", re.compile(r"klima(?:anlage)?\s*(?:ist\s*)?(?:defekt|ohne\s+funktion|kühlt\s+nicht|muss\s+befüllt)", re.IGNORECASE)),
    ("Kleine optische Mängel (Dellen/Kratzer)", re.compile(r"\b(?:dellen|kratzer|beule|gebrauchsspuren|klarlack|roststellen?)\b", re.IGNORECASE)),
    ("Hagelschaden (optisch)", re.compile(r"hagelschaden", re.IGNORECASE)),
    ("Kleinere Reparatur erwähnt", re.compile(r"(?:reparaturbedürftig|auspuff\s*(?:undicht|loch)|fensterheber\s*defekt)", re.IGNORECASE)),
]

_FRESH_TUV_RE = re.compile(r"(?:tüv|hu(?:/au)?)\s*(?:ist\s*)?(?:neu|frisch)", re.IGNORECASE)
_TUV_DATE_RE = re.compile(r"(?:0?[1-9]|1[0-2])\s*/\s*(20\d{2}|\d{2})")


@dataclass
class Sub2500PythonFactors:
    """Objektive Python-Voranalyse für den Budget-Workflow (< 2.500 €)."""

    price_segment: str
    tuv_assessment: str
    mileage_assessment: str
    positive_signals: list[str] = field(default_factory=list)
    minor_notes: list[str] = field(default_factory=list)

    def format_for_prompt(self) -> str:
        lines = [
            "PYTHON-FAKTOREN (OBJ. VORANALYSE FÜR DIE KLASSE < 2.500 €):",
            f"- Preis-Stufe: {self.price_segment}",
            f"- TÜV/HU-Einschätzung: {self.tuv_assessment}",
            f"- Laufleistung (relativ zu < 2.500 €): {self.mileage_assessment}",
            f"- Erkannte Pluspunkte: {', '.join(self.positive_signals) if self.positive_signals else 'keine expliziten Wartungs-Schlagworte erkannt'}",
        ]
        if self.minor_notes:
            lines.append(f"- Altersübliche Hinweise (kein automatisches K.O.): {', '.join(self.minor_notes)}")
        return "\n".join(lines)


def detect_workflow_tier(listing: Listing, cfg: AppConfig) -> WorkflowTier:
    """
    Preis-Detektor: Ordnet jedes Inserat automatisch dem passenden Workflow zu.
    - Preis < price_threshold_eur (Standard: 2.500 €) -> 'sub_2500' (Budget-Workflow + Bot 2)
    - Preis >= price_threshold_eur oder unbekannt      -> 'standard' (Normaler Workflow + Bot 1)
    """
    if (
        cfg.sub_2500.enabled
        and listing.price_eur is not None
        and listing.price_eur < cfg.sub_2500.price_threshold_eur
    ):
        return WORKFLOW_SUB_2500
    return WORKFLOW_STANDARD


def _assess_tuv_for_sub2500(listing: Listing) -> str:
    """Bewertet die TÜV/HU-Restlaufzeit objektiv für die Budget-Klasse (< 2.500 €)."""
    now_year = datetime.now().year
    hu_str = (listing.hu_until or "").strip()
    combined = listing.combined_text()

    if hu_str.lower() in ("neu", "new") or _FRESH_TUV_RE.search(combined):
        return f"Stark (HU/TÜV frisch/neu{f' — {hu_str}' if hu_str and hu_str.lower() != 'neu' else ''})"

    match = _TUV_DATE_RE.search(hu_str) if hu_str else None
    if match:
        year_raw = match.group(1)
        hu_year = int(year_raw) if len(year_raw) == 4 else 2000 + int(year_raw)
        if hu_year >= now_year + 1:
            return f"Stark (langer TÜV bis {hu_str})"
        if hu_year == now_year:
            return f"Mittel (TÜV läuft {hu_str} ab — Restlaufzeit prüfen)"
        return f"Schwach (TÜV vermutlich abgelaufen: {hu_str})"

    return "Unbekannt (im Text/Inserat prüfen)"


def analyze_sub2500_factors(listing: Listing) -> Sub2500PythonFactors:
    """Berechnet objektive, faire Python-Faktoren für Autos unter 2.500 €."""
    price = listing.price_eur
    if price is None:
        price_segment = "Unbekannt"
    elif price < 1500:
        price_segment = f"Ultra-Budget ({price:,} € < 1.500 € — maximale Fairness bei Optik/Alter)".replace(",", ".")
    else:
        price_segment = f"Budget-Kern ({price:,} € in 1.500–2.499 €)".replace(",", ".")

    km = listing.mileage_km
    if km is None:
        mileage_assessment = "Unbekannt"
    elif km <= 145_000:
        mileage_assessment = f"Sehr niedrig für < 2.500 € ({km:,} km)".replace(",", ".")
    elif km <= 195_000:
        mileage_assessment = f"Solide / absolut normal für < 2.500 € ({km:,} km)".replace(",", ".")
    elif km <= 240_000:
        mileage_assessment = f"Erhöht, aber bei gutem Motor & TÜV okay ({km:,} km)".replace(",", ".")
    else:
        mileage_assessment = f"Sehr hoch ({km:,} km — nur bei Top-Langläufer & frischem TÜV stark)".replace(",", ".")

    combined = listing.combined_text()
    positive_signals = [label for label, pat in _POSITIVE_MAINTENANCE_PATTERNS if pat.search(combined)]
    minor_notes = [label for label, pat in _MINOR_BUDGET_NOTES_PATTERNS if pat.search(combined)]

    return Sub2500PythonFactors(
        price_segment=price_segment,
        tuv_assessment=_assess_tuv_for_sub2500(listing),
        mileage_assessment=mileage_assessment,
        positive_signals=positive_signals,
        minor_notes=minor_notes,
    )


def _contains_red_flag(text_lower: str, keyword: str) -> bool:
    """Prüft auf Red-Flag-Stichwort, ignoriert aber offensichtliche Verneinungen wie 'kein Export'."""
    start = 0
    is_self_negated = keyword.startswith(_SELF_NEGATED_PREFIXES)
    while True:
        idx = text_lower.find(keyword, start)
        if idx == -1:
            return False
        if not is_self_negated:
            prefix = text_lower[max(0, idx - 16) : idx]
            if _NEGATION_PREFIX_RE.search(prefix):
                start = idx + len(keyword)
                continue
        return True


def run_pre_filter(listing: Listing, cfg: FilterConfig) -> PreFilterResult:
    """
    Schneller, kostenloser Vorfilter in Python (0 API-Kosten).
    Sortiert Preis-/km-/Baujahr-/PS-Ausreißer, Blacklist-Modelle und Red-Flag-Schrott sofort aus.
    """
    # 1. Preis-Check
    if listing.price_eur is not None:
        if cfg.min_price_eur is not None and listing.price_eur < cfg.min_price_eur:
            return PreFilterResult(False, f"Preis zu niedrig ({listing.price_eur} € < {cfg.min_price_eur} €)")
        if cfg.max_price_eur is not None and listing.price_eur > cfg.max_price_eur:
            return PreFilterResult(False, f"Preis über Budget ({listing.price_eur} € > {cfg.max_price_eur} €)")

    # 2. Kilometerstand
    if listing.mileage_km is not None and cfg.max_km is not None:
        if listing.mileage_km > cfg.max_km:
            return PreFilterResult(False, f"Zu viele Kilometer ({listing.mileage_km} km > {cfg.max_km} km)")

    # 3. Baujahr / Erstzulassung
    if listing.registration_year is not None:
        if cfg.min_year is not None and listing.registration_year < cfg.min_year:
            return PreFilterResult(False, f"Zu alt (EZ {listing.registration_year} < {cfg.min_year})")
        if cfg.max_year is not None and listing.registration_year > cfg.max_year:
            return PreFilterResult(False, f"Zu neu (EZ {listing.registration_year} > {cfg.max_year})")

    # 4. Leistung (PS)
    if listing.power_ps is not None:
        if cfg.min_ps is not None and listing.power_ps < cfg.min_ps:
            return PreFilterResult(False, f"Zu wenig Leistung ({listing.power_ps} PS < {cfg.min_ps} PS)")
        if cfg.max_ps is not None and listing.power_ps > cfg.max_ps:
            return PreFilterResult(False, f"Zu viel Leistung ({listing.power_ps} PS > {cfg.max_ps} PS)")

    # 5. Blacklist-Modelle (im Titel)
    title_lower = listing.title.lower()
    for blocked in cfg.blacklisted_models:
        if blocked and blocked in title_lower:
            return PreFilterResult(False, f"Blacklist-Modell: '{blocked}'")

    # 6. Ausgeschlossene Kraftstoffe
    if listing.fuel:
        fuel_lower = listing.fuel.lower()
        for excluded_fuel in cfg.excluded_fuels:
            if excluded_fuel and excluded_fuel in fuel_lower:
                return PreFilterResult(False, f"Ausgeschlossener Kraftstoff: '{listing.fuel}'")

    # 7. Ausgeschlossene Getriebe
    if listing.transmission:
        trans_lower = listing.transmission.lower()
        for excluded_trans in cfg.excluded_transmissions:
            if excluded_trans and excluded_trans in trans_lower:
                return PreFilterResult(False, f"Ausgeschlossenes Getriebe: '{listing.transmission}'")

    # 8. Red-Flag-Keywords (Motorschaden, Bastler, Export, Unfallwagen etc.)
    combined_lower = listing.combined_text().lower()
    for kw in cfg.red_flag_keywords:
        if kw and _contains_red_flag(combined_lower, kw):
            return PreFilterResult(False, f"Red-Flag erkannt: '{kw}'")

    return PreFilterResult(True, "OK")
