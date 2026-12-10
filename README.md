# Erstwagen-Sniper (mobile.de JSON-Poller)

Schlanker, 100 % kostenloser 24/7-Poller für **mobile.de** ohne KI, ohne Web-Search und ohne Gmail.
Fragt alle 5 Minuten direkt den mobile.de JSON-Endpunkt (`m.mobile.de/svc/s/`) ab, erkennt neue Inserate per lokaler SQLite-Datenbank und sendet sie sofort inklusive Foto und Eckdaten an deinen Telegram-Bot.

## Architektur

1. **Direktes JSON-Polling (`src/erstwagen_sniper/mobile_client.py`)**:
   - Wandelt deine mobile.de Such-URL aus `config.yaml` automatisch auf den JSON-Endpunkt `https://m.mobile.de/svc/s/` um.
   - Nutzt `curl_cffi` mit Browser-TLS-Fingerprinting (`chrome`), Session-Recycling, Jitter und exponentiellem Backoff bei `401/403/429`.
2. **Lokale Deduplizierung (`src/erstwagen_sniper/storage.py`)**:
   - Speichert jedes gesehene Inserat dauerhaft in `data/erstwagen_sniper.db` (SQLite), sodass jedes neue Auto genau einmal gemeldet wird.
3. **Telegram-Alerts (`src/erstwagen_sniper/telegram_bot.py`)**:
   - Sendet für jedes neue Fahrzeug sofort eine kompakte HTML-Nachricht (mit Vorschaubild, Preis, Kilometerstand, Erstzulassung, Leistung, Kraftstoff, Getriebe, HU, Standort/Händler und Direktlink).

## Schnellstart

```bash
python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# Linux / Termux Debian:
# source .venv/bin/activate

pip install -r requirements.txt
pip install -e ".[dev]"
```

Secrets in `.env` eintragen (siehe `.env.example`):
- `TELEGRAM_BOT_TOKEN`
- `TELEGRAM_CHAT_ID`

### Befehle

```bash
# Bestehende Treffer als gesehen markieren (empfohlen vor dem ersten 24/7-Start):
python -m erstwagen_sniper.main --seed-only

# Einmaliger Testlauf ohne Telegram-Versand:
python -m erstwagen_sniper.main --once --dry-run

# Telegram-Verbindung testen:
python -m erstwagen_sniper.main --test-telegram

# Dauerhafter 24/7-Betrieb (alle 5 Minuten):
python -m erstwagen_sniper.main --config config.yaml
```

## Tests ausführen

```bash
pytest -v
```
