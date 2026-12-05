from __future__ import annotations

import re

from src.config import FilterConfig
from src.models import Listing, PreFilterResult

_NEGATION_PREFIX_RE = re.compile(r"(?:kein|keine|keinen|keiner|ohne|nicht|weder)\s+$", re.IGNORECASE)
_SELF_NEGATED_PREFIXES = ("kein ", "keine ", "ohne ", "nicht ")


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
