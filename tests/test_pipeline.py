from unittest.mock import patch

from src.ai_evaluator import DownloadedImage, EvaluationOutcome, evaluate_listing_with_ai, should_send_alert
from src.config import AIConfig, ProfileConfig, SecretsConfig, load_config
from src.main import load_listings_from_apify_json, load_listings_from_urls_file, run_pipeline
from src.models import AIEvaluation, Listing
from src.telegram_notifier import format_telegram_message


def test_double_gate_strictness():
    cfg = AIConfig(min_overall_score=8.5, min_dimension_score=8)

    gem = AIEvaluation(
        identified_vehicle="Mazda 3 BM 2.0 Skyactiv-G 120 PS (2015)",
        robustness_score=9,
        robustness_summary="Sehr robuster Saugmotor ohne Steuerketten- oder Ölverbrauchsprobleme.",
        price_score=9,
        price_verdict="Ca. 1.800 € unter vergleichbaren gepflegten Exemplaren.",
        aesthetics_score=8,
        aesthetics_verdict="Saubere Spaltmaße, sportliche OEM-Alus, gepflegter Innenraum.",
        best_image_index=0,
        overall_score=8.8,
        send_alert=True,
    )
    assert should_send_alert(gem, cfg) is True

    # Eine Dimension unter 8 -> geblockt, selbst wenn KI send_alert=True setzt
    weak_optics = gem.model_copy(update={"aesthetics_score": 7})
    assert should_send_alert(weak_optics, cfg) is False

    # Gesamtscore unter 8.5 -> geblockt
    low_overall = gem.model_copy(update={"overall_score": 8.2})
    assert should_send_alert(low_overall, cfg) is False


def test_format_telegram_message_escapes_html():
    listing = Listing(
        listing_id="555",
        url="https://suchen.mobile.de/fahrzeuge/details.html?id=555",
        title="Mazda 3 <Top> & Co",
        price_eur=8500,
        mileage_km=95000,
        first_registration="05/2015",
        power_ps=120,
        fuel="Benzin",
        transmission="Schaltgetriebe",
        location="50667 Köln",
    )
    ev = AIEvaluation(
        identified_vehicle="Mazda 3 BM 2.0 Skyactiv-G <120 PS>",
        robustness_score=9,
        robustness_summary="Sehr robust & günstig im Unterhalt.",
        price_score=9,
        price_verdict="Echter Deal < Marktpreis.",
        aesthetics_score=9,
        aesthetics_verdict="Sportlich & sauber.",
        overall_score=9.0,
        send_alert=True,
    )
    msg = format_telegram_message(listing, ev)
    assert "&lt;120 PS&gt;" in msg
    assert "&amp; günstig" in msg
    assert "8.500 €" in msg
    assert "95.000 km" in msg
    assert 'href="https://suchen.mobile.de/fahrzeuge/details.html?id=555"' in msg


def test_end_to_end_pipeline_mocked(tmp_path):
    cfg = load_config("config.yaml")
    # Unabhängige Test-Filter, damit persönliche Anpassungen in config.yaml die Tests nicht brechen
    cfg.filters.min_price_eur = 1500
    cfg.filters.max_price_eur = 10000
    cfg.filters.max_km = 165000
    cfg.filters.min_year = 2006
    cfg.filters.max_year = 2026
    cfg.filters.min_ps = 85
    cfg.filters.max_ps = 230
    cfg.filters.red_flag_keywords = ["motorschaden", "bastler"]
    cfg.state.file_path = str(tmp_path / "seen.json")
    cfg.ai.delay_between_calls_sec = 0
    cfg.scraper.enabled = False

    listings = [
        Listing(
            listing_id="111",
            url="https://suchen.mobile.de/fahrzeuge/details.html?id=111",
            title="VW Golf V Motorschaden Bastler",
            price_eur=1900,
            mileage_km=140000,
            registration_year=2008,
            power_ps=102,
        ),
        Listing(
            listing_id="222",
            url="https://suchen.mobile.de/fahrzeuge/details.html?id=222",
            title="Honda Civic 1.8 i-VTEC Sport",
            price_eur=7400,
            mileage_km=98000,
            registration_year=2014,
            first_registration="04/2014",
            power_ps=142,
            fuel="Benzin",
            transmission="Schaltgetriebe",
        ),
        Listing(
            listing_id="333",
            url="https://suchen.mobile.de/fahrzeuge/details.html?id=333",
            title="Opel Astra J 1.4",
            price_eur=6900,
            mileage_km=115000,
            registration_year=2013,
            power_ps=100,
            fuel="Benzin",
        ),
    ]

    def fake_eval(listing, profile, ai_cfg, secrets):
        if listing.listing_id == "222":
            ev = AIEvaluation(
                identified_vehicle="Honda Civic IX 1.8 i-VTEC (2014)",
                robustness_score=9,
                robustness_summary="Extrem zuverlässiger Saugmotor, wartungsarm.",
                price_score=9,
                price_verdict="Deutlich unter Marktwert.",
                aesthetics_score=8,
                aesthetics_verdict="Gepflegte sportliche Optik.",
                overall_score=8.9,
                send_alert=True,
            )
        else:
            ev = AIEvaluation(
                identified_vehicle="Opel Astra J 1.4 (2013)",
                robustness_score=7,
                robustness_summary="Solide, aber M32-Getriebe Risiko.",
                price_score=6,
                price_verdict="Nur Marktpreis.",
                aesthetics_score=6,
                aesthetics_verdict="Standard-Optik.",
                overall_score=6.3,
                send_alert=False,
                rejection_reason="Nur Durchschnitt, kein Hidden Gem.",
            )
        return EvaluationOutcome(
            evaluation=ev,
            downloaded_images=[DownloadedImage(url="https://example.com/1.jpg", data=b"\xff\xd8\xff" + b"0" * 5000, mime_type="image/jpeg")],
            search_queries=["Honda Civic 1.8 i-VTEC Probleme"],
            model_used="gemini-2.5-flash",
        )

    with (
        patch("src.main.fetch_listings_from_gmail", return_value=listings),
        patch("src.main.evaluate_listing_with_gemini", side_effect=fake_eval),
        patch("src.main.send_telegram_alert") as mock_tg,
    ):
        stats = run_pipeline(cfg, dry_run=False)
        assert stats.total_fetched == 3
        assert stats.prefilter_rejected == 1
        assert stats.ai_evaluated == 2
        assert stats.ai_rejected == 1
        assert stats.alerts_sent == 1
        assert mock_tg.call_count == 1

        # Zweiter Lauf mit denselben Inseraten -> alle als Duplikat übersprungen (0 API-Calls!)
        stats2 = run_pipeline(cfg, dry_run=False)
        assert stats2.skipped_seen == 3
        assert stats2.ai_evaluated == 0
        assert stats2.alerts_sent == 0


def test_load_49_test_urls_file():
    listings = load_listings_from_urls_file("data/test_urls_49.txt")
    assert len(listings) == 49
    assert all(l.listing_id.isdigit() for l in listings)
    assert any("Golf Plus" in l.title for l in listings)


def test_load_apify_json_dataset():
    listings = load_listings_from_apify_json("data/dataset_mobile_de_48.json")
    assert len(listings) == 48
    assert all(l.enriched_from_web for l in listings)
    assert sum(1 for l in listings if l.price_eur is not None) >= 45
    assert sum(1 for l in listings if len(l.image_urls) > 0) >= 45
    assert all("mo-1024.jpg" in u for l in listings for u in l.image_urls[:1] if "rule=mo-" in u)


def test_nvidia_nemotron_tavily_tool_calling_mocked():
    listing = Listing(
        listing_id="446831249",
        url="https://suchen.mobile.de/fahrzeuge/details.html?id=446831249",
        title="BMW 528iA",
        price_eur=3499,
        mileage_km=239874,
        first_registration="11/2000",
        registration_year=2000,
        power_ps=193,
        fuel="Benzin",
        transmission="Automatik",
        image_urls=["https://img.classistatic.de/test.jpg"],
        enriched_from_web=True,
    )
    fake_img = [DownloadedImage(url="https://img.classistatic.de/test.jpg", data=b"\xff\xd8\xff" + b"0" * 5000, mime_type="image/jpeg")]
    responses = [
        {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "tavily_search", "arguments": '{"query": "BMW E39 528i M52TU Probleme"}'},
                            }
                        ],
                    }
                }
            ]
        },
        {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": '{"identified_vehicle":"BMW E39 528iA M52TU (2000)","robustness_score":8,"robustness_summary":"Robuster M52TU Reihensechszylinder, Kühlsystem und Rost prüfen.","known_issues":["Kühlsystem","Rost Wagenheberaufnahmen"],"price_score":9,"price_verdict":"Sehr fairer Preis für 2. Hand mit neuem TÜV.","aesthetics_score":8,"aesthetics_verdict":"Gepflegtes Blau-Metallic mit schwarzem Leder.","best_image_index":0,"overall_score":8.6,"send_alert":true,"rejection_reason":""}',
                    }
                }
            ]
        },
    ]

    with (
        patch("src.ai_evaluator.download_listing_images", return_value=fake_img),
        patch("src.ai_evaluator._post_nvidia_chat", side_effect=responses),
        patch("src.ai_evaluator._run_tavily_search", return_value="M52TU gilt als sehr langlebig."),
    ):
        outcome = evaluate_listing_with_ai(
            listing,
            ProfileConfig(description="Erstwagen bis 4500 EUR"),
            AIConfig(),
            SecretsConfig(nvidia_api_key="nvapi-test", tavily_api_key="tvly-test"),
        )
        assert outcome.model_used == "nvidia/nemotron-3.5-super-vl-120b-a12b"
        assert outcome.search_queries == ["BMW E39 528i M52TU Probleme"]
        assert outcome.evaluation.overall_score == 8.6
        assert outcome.evaluation.send_alert is True
