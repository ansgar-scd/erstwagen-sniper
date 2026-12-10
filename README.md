# Erstwagen-Sniper (Gmail IMAP + Tavily + NVIDIA Nemotron 3.5 → Telegram)

Autonomer, kostenloser Erstwagen-Sniper für **mobile.de**:
Liest alle 5 Minuten neue mobile.de-Suchauftrags-E-Mails per **Gmail IMAP**, recherchiert typische Schwachstellen & Marktpreise über **Tavily Web Search**, lässt **NVIDIA Nemotron 3.5 VL** jedes neue Auto ehrlich bewerten (Lohnt es sich? Mögliche Mängel? Worauf achten? Seriös?) und sendet für jedes neue Fahrzeug eine übersichtliche Nachricht an deinen **Telegram-Bot**.

## Architektur

1. **Gmail IMAP (`src/erstwagen_sniper/gmail_fetcher.py`)**: Extrahiert jedes neue Inserat inkl. Foto, Preis, km, EZ, Leistung, Kraftstoff, Getriebe, HU, Standort und Direktlink aus deinen mobile.de-Suchauftrags-Mails.
2. **Duplikatschutz (`data/seen_listings.json`)**: Merkt sich jedes gemeldete Fahrzeug dauerhaft.
3. **Tavily Web-Search (`src/erstwagen_sniper/tavily_client.py`)**: Recherchiert bekannte Modell-/Automatik-Schwachstellen, Unterhaltskosten und Erfahrungswerte.
4. **NVIDIA Nemotron 3.5 VL (`src/erstwagen_sniper/ai_analyzer.py`)**: Bewertet Foto(s), Eckdaten und Web-Recherche und erstellt eine kompakte Kaufberatung (Score 1–10, Badge, Lohnt es sich?, Mängel, Worauf achten?, Seriositäts-Check).
5. **Telegram-Bot (`src/erstwagen_sniper/telegram_bot.py`)**: Sendet jede Bewertung direkt in deinen Chat und beantwortet live den Befehl `/waskannstdu`.

## Benötigte Secrets (GitHub Actions & optional lokal `.env`)

- `GMAIL_ADDRESS`
- `GMAIL_APP_PASSWORD`
- `NVIDIA_API_KEY`
- `TAVILY_API_KEY`
- `TELEGRAM_BOT_TOKEN`
- `TELEGRAM_CHAT_ID`

## Befehle

```bash
# Einmaliger Lauf (wie in GitHub Actions):
python -m erstwagen_sniper.main --once

# Live-Vorschau mit Tavily + NVIDIA Nemotron 3.5 an Telegram senden:
python -m erstwagen_sniper.main --preview

# Telegram-Verbindung testen:
python -m erstwagen_sniper.main --test-telegram

# Dauerhafter 24/7-Betrieb (inkl. /waskannstdu Listener):
python -m erstwagen_sniper.main --config config.yaml
```
