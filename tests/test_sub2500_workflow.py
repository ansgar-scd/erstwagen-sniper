from unittest.mock import patch

import pytest

from src.ai_evaluator import DownloadedImage, EvaluationOutcome, _build_system_instruction
from src.config import SecretsConfig, load_config
from src.main import load_listings_from_apify_json, run_pipeline
from src.models import AIEvaluation, Listing
from src.pre_filter import (
    WORKFLOW_STANDARD,
    WORKFLOW_SUB_2500,
    analyze_sub2500_factors,
    detect_workflow_tier,
    run_pre_filter,
)
from src.telegram_notifier import format_telegram_message, send_telegram_alert


def test_price_detector_boundary():
    cfg = load_config("config.yaml")
    assert detect_workflow_tier(Listing(listing_id="1", url="u", title="t", price_eur=2499), cfg) == WORKFLOW_SUB_2500
    assert detect_workflow_tier(Listing(listing_id="2", url="u", title="t", price_eur=860), cfg) == WORKFLOW_SUB_2500
    assert detect_workflow_tier(Listing(listing_id="3", url="u", title="t", price_eur=2500), cfg) == WORKFLOW_STANDARD
    assert detect_workflow_tier(Listing(listing_id="4", url="u", title="t", price_eur=3900), cfg) == WORKFLOW_STANDARD
    assert detect_workflow_tier(Listing(listing_id="5", url="u", title="t", price_eur=None), cfg) == WORKFLOW_STANDARD


def test_sub2500_python_factors_and_prompt():
    cfg = load_config("config.yaml")
    listing = Listing(
        listing_id="901",
        url="https://suchen.mobile.de/fahrzeuge/details.html?id=901",
        title="Audi A3 1.6 TÜV NEU 1. Hand",
        price_eur=1450,
        mileage_km=138000,
        registration_year=2002,
        hu_until="11/2028",
        description="Zahnriemen neu, Bremsen erneuert, 1. Hand, Klimaanlage defekt, kleine Kratzer.",
    )
    factors = analyze_sub2500_factors(listing)
    text = factors.format_for_prompt()
    assert "Ultra-Budget" in text
    assert "Stark" in text
    assert "Sehr niedrig für < 2.500 €" in text
    assert "Zahnriemen/Steuerkette erneuert" in text
    assert "Bremsen erneuert" in text
    assert "1.–2. Hand / Langzeitbesitz" in text
    assert "Klimaanlage defekt/ohne Funktion" in text

    sys_sub = _build_system_instruction(
        cfg.sub_2500.profile,
        cfg.sub_2500.build_ai_config(cfg.ai),
        tavily_enabled=True,
        workflow_tier=WORKFLOW_SUB_2500,
    )
    sys_std = _build_system_instruction(
        cfg.profile,
        cfg.ai,
        tavily_enabled=True,
        workflow_tier=WORKFLOW_STANDARD,
    )
    assert "Gleiches mit Gleichem" in sys_sub
    assert "unter 2.500 €" in sys_sub
    assert "1.500–4.500 €" in sys_std
    assert sys_sub != sys_std


def test_telegram_bot2_routing_and_badge():
    listing = Listing(
        listing_id="777",
        url="https://suchen.mobile.de/fahrzeuge/details.html?id=777",
        title="Opel Astra H 1.6 Twinport",
        price_eur=2222,
        mileage_km=145217,
        first_registration="06/2006",
        power_ps=105,
        fuel="Benzin",
        transmission="Schaltgetriebe",
    )
    ev = AIEvaluation(
        identified_vehicle="Opel Astra H 1.6 Twinport (2006)",
        robustness_score=8,
        robustness_summary="Robuster Saugmotor, günstiger Unterhalt.",
        price_score=8,
        price_verdict="Sehr fair für 2.222 € mit TÜV 2028.",
        aesthetics_score=8,
        aesthetics_verdict="Ehrlicher, sauberer Alltagszustand.",
        overall_score=8.1,
        send_alert=True,
    )
    msg_sub = format_telegram_message(listing, ev, workflow_tier=WORKFLOW_SUB_2500)
    assert "BUDGET-TREFFER &lt; 2.500 €" in msg_sub

    secrets = SecretsConfig(
        telegram_bot_token="TOKEN_BOT_1",
        telegram_bot_token_2="TOKEN_BOT_2",
        telegram_chat_id="CHAT_123",
    )
    with patch("src.telegram_notifier._post_telegram", return_value={"ok": True}) as mock_post:
        send_telegram_alert(listing, ev, secrets, workflow_tier=WORKFLOW_SUB_2500)
        assert mock_post.call_count == 1
        assert mock_post.call_args.args[0] == "TOKEN_BOT_2"

        send_telegram_alert(listing, ev, secrets, workflow_tier=WORKFLOW_STANDARD)
        assert mock_post.call_count == 2
        assert mock_post.call_args.args[0] == "TOKEN_BOT_1"

    # Fehlender TELEGRAM_BOT_TOKEN_2 im sub_2500-Workflow -> klare Fehlermeldung
    with pytest.raises(ValueError, match="TELEGRAM_BOT_TOKEN_2"):
        send_telegram_alert(
            listing,
            ev,
            SecretsConfig(telegram_bot_token="TOKEN_BOT_1", telegram_chat_id="CHAT_123"),
            workflow_tier=WORKFLOW_SUB_2500,
        )


def test_mixed_pipeline_routes_sub2500_and_standard_separately(tmp_path):
    cfg = load_config("config.yaml")
    cfg.state.file_path = str(tmp_path / "seen.json")
    cfg.ai.delay_between_calls_sec = 0
    cfg.scraper.enabled = False
    cfg.secrets = SecretsConfig(
        nvidia_api_key="nv-test",
        telegram_bot_token="BOT_1_TOKEN",
        telegram_bot_token_2="BOT_2_TOKEN",
        telegram_chat_id="CHAT_1",
    )

    listings = [
        # < 2500 € -> sub_2500 -> Bot 2
        Listing(
            listing_id="1001",
            url="https://suchen.mobile.de/fahrzeuge/details.html?id=1001",
            title="Audi A3 1.6 TÜV NEU 1. Hand",
            price_eur=1450,
            mileage_km=140000,
            registration_year=2001,
            hu_until="11/2028",
            enriched_from_web=True,
        ),
        # >= 2500 € -> standard -> Bot 1
        Listing(
            listing_id="1002",
            url="https://suchen.mobile.de/fahrzeuge/details.html?id=1002",
            title="BMW E39 528iA Top Zustand",
            price_eur=3600,
            mileage_km=210000,
            registration_year=2000,
            hu_until="10/2028",
            enriched_from_web=True,
        ),
        # < 2500 € Bastler -> sub_2500 Vorfilter-Aus
        Listing(
            listing_id="1003",
            url="https://suchen.mobile.de/fahrzeuge/details.html?id=1003",
            title="Opel Astra Bastlerfahrzeug",
            price_eur=1200,
            mileage_km=190000,
            registration_year=2003,
            enriched_from_web=True,
        ),
    ]

    seen_eval_tiers: list[tuple[str, str, bool]] = []

    def fake_eval(listing, profile, ai_cfg, secrets, **kwargs):
        tier = kwargs.get("workflow_tier", WORKFLOW_STANDARD)
        has_factors = bool(kwargs.get("python_factors_text"))
        seen_eval_tiers.append((listing.listing_id, tier, has_factors))
        ev = AIEvaluation(
            identified_vehicle=listing.title,
            robustness_score=8,
            robustness_summary="Solide.",
            price_score=8,
            price_verdict="Stark.",
            aesthetics_score=8,
            aesthetics_verdict="Sauber.",
            overall_score=8.2,
            send_alert=True,
        )
        return EvaluationOutcome(
            evaluation=ev,
            downloaded_images=[DownloadedImage(url="https://example.com/1.jpg", data=b"\xff\xd8\xff" + b"0" * 5000, mime_type="image/jpeg")],
            search_queries=[],
            model_used="test-model",
        )

    sent_calls: list[tuple[str, str]] = []

    def fake_send(listing, ev, secrets, downloaded_images=None, workflow_tier="standard"):
        sent_calls.append((listing.listing_id, workflow_tier))

    report_path = tmp_path / "report.json"
    with (
        patch("src.main.evaluate_listing_with_gemini", side_effect=fake_eval),
        patch("src.main.send_telegram_alert", side_effect=fake_send),
    ):
        stats = run_pipeline(
            cfg,
            dry_run=False,
            listings_override=listings,
            ignore_seen=True,
            save_state=False,
            report_file=report_path,
        )

    assert stats.total_fetched == 3
    assert stats.sub_2500_routed == 2
    assert stats.standard_routed == 1
    assert stats.prefilter_rejected == 1
    assert stats.ai_evaluated == 2
    assert stats.alerts_sent == 2
    assert stats.sub_2500_alerts == 1
    assert stats.standard_alerts == 1
    assert seen_eval_tiers == [("1001", WORKFLOW_SUB_2500, True), ("1002", WORKFLOW_STANDARD, False)]
    assert sent_calls == [("1001", WORKFLOW_SUB_2500), ("1002", WORKFLOW_STANDARD)]


def test_load_and_route_98_sub2500_dataset():
    cfg = load_config("config.yaml")
    listings = load_listings_from_apify_json("data/dataset_mobile_de_sub_2500.json")
    assert len(listings) == 98
    assert all(detect_workflow_tier(l, cfg) == WORKFLOW_SUB_2500 for l in listings)
    passed = [l for l in listings if run_pre_filter(l, cfg.sub_2500.filters).passed]
    rejected = [l for l in listings if not run_pre_filter(l, cfg.sub_2500.filters).passed]
    assert len(passed) == 93
    assert len(rejected) == 5
