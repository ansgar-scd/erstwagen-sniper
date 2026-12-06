from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from pydantic import BaseModel, Field


@dataclass
class Listing:
    """Normalisiertes mobile.de-Inserat (aus E-Mail und optionalem Seitenabruf)."""

    listing_id: str
    url: str
    title: str
    price_eur: Optional[int] = None
    mileage_km: Optional[int] = None
    first_registration: Optional[str] = None  # z. B. "05/2014" oder "2014"
    registration_year: Optional[int] = None
    power_ps: Optional[int] = None
    power_kw: Optional[int] = None
    fuel: Optional[str] = None
    transmission: Optional[str] = None
    location: Optional[str] = None
    seller_type: Optional[str] = None  # z. B. "Privat" oder "Händler"
    hu_until: Optional[str] = None  # z. B. "08/2027"
    description: str = ""
    raw_snippet: str = ""
    image_urls: list[str] = field(default_factory=list)
    enriched_from_web: bool = False
    email_subject: str = ""

    def combined_text(self) -> str:
        """Alle relevanten Textfelder für Vorfilter und KI zusammengeführt."""
        parts = [
            self.title,
            self.description,
            self.raw_snippet,
            self.fuel or "",
            self.transmission or "",
        ]
        return "\n".join(p for p in parts if p).strip()

    def formatted_summary_lines(self) -> str:
        """Kompakte strukturierte Faktenübersicht für den KI-Prompt."""
        lines = [
            f"Titel: {self.title}",
            f"Preis: {self.price_eur:,} €".replace(",", ".") if self.price_eur is not None else "Preis: unbekannt",
            f"Kilometerstand: {self.mileage_km:,} km".replace(",", ".") if self.mileage_km is not None else "Kilometerstand: unbekannt",
            f"Erstzulassung: {self.first_registration or (str(self.registration_year) if self.registration_year else 'unbekannt')}",
            f"Leistung: {self.power_ps} PS" + (f" ({self.power_kw} kW)" if self.power_kw else "")
            if self.power_ps is not None
            else (f"Leistung: {self.power_kw} kW" if self.power_kw is not None else "Leistung: unbekannt"),
            f"Kraftstoff: {self.fuel or 'unbekannt'}",
            f"Getriebe: {self.transmission or 'unbekannt'}",
            f"Standort: {self.location or 'unbekannt'}",
            f"Anbieter: {self.seller_type or 'unbekannt'}",
            f"HU/TÜV: {self.hu_until or 'unbekannt'}",
            f"Datenquelle: {'mobile.de Detailseite + E-Mail' if self.enriched_from_web else 'Nur E-Mail (Detailseite nicht abrufbar)'}",
            f"Inserats-URL: {self.url}",
        ]
        if self.description:
            lines.append(f"\nBeschreibung:\n{self.description[:3500]}")
        elif self.raw_snippet:
            lines.append(f"\nE-Mail-Auszug:\n{self.raw_snippet[:1500]}")
        return "\n".join(lines)


@dataclass
class PreFilterResult:
    """Ergebnis des kostenlosen Python-Vorfilters."""

    passed: bool
    reason: str = ""


class AIEvaluation(BaseModel):
    """Strukturiertes Urteil des KI-Gutachters (4 Pflichtdimensionen)."""

    identified_vehicle: str = Field(
        description="Konkret identifiziertes Fahrzeug inkl. Baureihe, Motorisierung/Motorcode (falls bestimmbar), Getriebe und Baujahr."
    )
    robustness_score: int = Field(
        ge=1,
        le=10,
        description="Score 1-10 für Community-Robustheit, Langzeithaltbarkeit und niedrige Erstwagen-Wartungs-/Haltungskosten.",
    )
    robustness_summary: str = Field(
        description="Kompaktes Ergebnis (2-3 Sätze, deutsch) der Web-/Community-Recherche zu genau diesem Motor/Getriebe/Baujahr inkl. typischer Schwachstellen & Unterhaltskosten."
    )
    known_issues: list[str] = Field(
        default_factory=list,
        description="Stichpunkte bekannter Schwachstellen oder Risiken dieses Modells/Motors (leer wenn sehr unauffällig).",
    )
    price_score: int = Field(
        ge=1,
        le=10,
        description="Score 1-10 für Preis-Leistung. 8-10 nur bei echtem Deal deutlich unter Marktdurchschnitt für diesen Zustand.",
    )
    price_verdict: str = Field(
        description="Kurzes, realistisches Preis-Urteil (1-2 Sätze, deutsch): Warum es ein echter Deal ist oder warum zu teuer/durchschnittlich."
    )
    aesthetics_score: int = Field(
        ge=1,
        le=10,
        description="Score 1-10 für Hidden-Gem-Optik, Sportlichkeit, Pflegezustand und Seriosität auf den Fotos.",
    )
    aesthetics_verdict: str = Field(
        description="Kurzer Foto-Befund (1-2 Sätze, deutsch): Was bei Optik, Sportlichkeit, Karosserie/Spaltmaßen, Rost, Innenraum & Fotoqualität auffällt."
    )
    best_image_index: int = Field(
        default=0,
        ge=0,
        description="0-basierter Index des besten/aussagekräftigsten Fotos aus den übergebenen Bildern für die Telegram-Nachricht.",
    )
    overall_score: float = Field(
        ge=1.0,
        le=10.0,
        description="Realistischer Gesamt-Score (1.0-10.0) relativ zum 1.500-4.500-€-Erstwagensegment. Gute Hidden-Gem-Kandidaten liegen bei 7.5-9.0.",
    )
    send_alert: bool = Field(
        description="true, wenn alle Dimensionen überzeugen und das Auto zu den besten ~10-15% der Klasse bis 4.500 € gehört; bei echten Mängeln oder Geldgrab-Risiko false."
    )
    rejection_reason: str = Field(
        default="",
        description="Kurzer Ablehnungsgrund (falls send_alert=false), sonst leer.",
    )
