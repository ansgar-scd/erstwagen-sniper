from src.config import FilterConfig
from src.models import Listing
from src.pre_filter import run_pre_filter


def _default_filter_cfg() -> FilterConfig:
    return FilterConfig(
        min_price_eur=1500,
        max_price_eur=10000,
        max_km=165000,
        min_year=2006,
        max_year=2026,
        min_ps=85,
        max_ps=230,
        blacklisted_models=["smart", "dacia"],
        excluded_fuels=["elektro"],
        excluded_transmissions=[],
        red_flag_keywords=["motorschaden", "bastler", "export", "ohne tüv", "unfallwagen"],
    )


def test_clean_listing_passes():
    listing = Listing(
        listing_id="1",
        url="https://suchen.mobile.de/fahrzeuge/details.html?id=1",
        title="Honda Civic 1.8 i-VTEC Sport",
        price_eur=7800,
        mileage_km=112000,
        registration_year=2014,
        power_ps=142,
        fuel="Benzin",
        transmission="Schaltgetriebe",
        description="Sehr gepflegtes Fahrzeug aus 2. Hand, kein Export, kein Bastler, Scheckheft lückenlos.",
    )
    res = run_pre_filter(listing, _default_filter_cfg())
    assert res.passed is True


def test_red_flag_rejects():
    listing = Listing(
        listing_id="2",
        url="https://suchen.mobile.de/fahrzeuge/details.html?id=2",
        title="VW Golf VI 1.4 TSI",
        price_eur=4500,
        mileage_km=130000,
        registration_year=2011,
        power_ps=122,
        description="Leider mit Motorschaden an Bastler abzugeben.",
    )
    res = run_pre_filter(listing, _default_filter_cfg())
    assert res.passed is False
    assert "motorschaden" in res.reason.lower()


def test_self_negated_red_flag_rejects():
    listing = Listing(
        listing_id="3",
        url="https://suchen.mobile.de/fahrzeuge/details.html?id=3",
        title="Audi A3 1.6",
        price_eur=3900,
        mileage_km=140000,
        registration_year=2009,
        power_ps=102,
        description="Verkaufe meinen A3 ohne TÜV.",
    )
    res = run_pre_filter(listing, _default_filter_cfg())
    assert res.passed is False
    assert "ohne tüv" in res.reason.lower()


def test_price_and_km_and_blacklist_rejects():
    cfg = _default_filter_cfg()
    too_expensive = Listing(listing_id="4", url="u", title="BMW 120i", price_eur=12500, mileage_km=90000, registration_year=2016)
    assert run_pre_filter(too_expensive, cfg).passed is False

    too_many_km = Listing(listing_id="5", url="u", title="BMW 120i", price_eur=6500, mileage_km=195000, registration_year=2012)
    assert run_pre_filter(too_many_km, cfg).passed is False

    blacklisted = Listing(listing_id="6", url="u", title="Dacia Sandero Stepway", price_eur=6500, mileage_km=75000, registration_year=2017, power_ps=90)
    assert run_pre_filter(blacklisted, cfg).passed is False
