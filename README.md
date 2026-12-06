# Erstwagen-Sniper

Autonomes, **100 % kostenloses** System auf Basis von GitHub Actions, Gmail IMAP, Google Gemini (Vision + Google Search Grounding) und Telegram.

## Funktionsweise
1. **Gmail IMAP (`src/gmail_fetcher.py`)**: Liest mobile.de-Suchauftrags-Mails aus deinem Gmail-Postfach, extrahiert Links, Eckdaten und Fotos.
2. **Duplikatschutz (`data/seen_listings.json`)**: Merkt sich jedes geprüfte Inserat dauerhaft im Repository.
3. **Kostenloser Vorfilter (`src/pre_filter.py`)**: Sortiert Preis-/km-/Baujahr-/PS-Ausreißer, Blacklist-Modelle und Red-Flag-Schrott (Motorschaden, Bastler, Export, Unfallwagen etc.) sofort aus.
4. **Best-Effort-Anreicherung (`src/mobile_scraper.py`)**: Holt optional Detailbeschreibung & hochauflösende Fotos von mobile.de — bei Blockierung automatischer, absturzfreier Fallback auf die E-Mail-Daten.
5. **Ultra-pingeliges KI-Gehirn (`src/ai_evaluator.py`)**: Bewertet mit `gemini-2.5-flash` (Vision + aktive Google-Suche) Community-Robustheit/Wartungskosten, Preis-Leistung und „Hidden Gem“-Optik (~5 % Durchlassquote).
6. **Telegram-Alert (`src/telegram_notifier.py`)**: Sendet ausschließlich echte Top-Treffer inkl. bestem Foto und Direktlink.

## Konfiguration
Passe dein Budget, max. km, Blacklist, Suchprofil und Strenge zentral in [`config.yaml`](config.yaml) an.

## Benötigte GitHub Secrets
Unter **Settings → Secrets and variables → Actions → New repository secret**:
- `GMAIL_ADDRESS` (deine Gmail-Adresse für mobile.de-Suchaufträge)
- `GMAIL_APP_PASSWORD` (16-stelliges Google App-Passwort, keine normale Login-Passwort!)
- `GEMINI_API_KEY` (kostenloser Key aus Google AI Studio)
- `TELEGRAM_BOT_TOKEN` (von `@BotFather`)
- `TELEGRAM_CHAT_ID` (deine persönliche Chat-ID, z. B. über `@userinfobot`)

## Lokaler Test
```bash
pip install -r requirements.txt
pytest
python -m src.main --dry-run
```
