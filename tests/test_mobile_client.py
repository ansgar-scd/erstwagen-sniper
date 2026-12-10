"""Tests for mobile.de JSON URL conversion and listing parser."""

from __future__ import annotations

from urllib.parse import parse_qs, urlparse

from erstwagen_sniper.mobile_client import MobileClient, build_api_url


def test_build_api_url_preserves_multi_params_and_strips_web_ref() -> None:
    search_url = (
        "https://suchen.mobile.de/fahrzeuge/search.html?"
        "asl=true&cn=DE&dam=false&gi=12&ml=%3A160000&od=down&p=%3A2500&rd=150"
        "&ref=srpHead&refId=96c24b82-22ea-0fb0-7ea8-4cabc0bb960d"
        "&s=Car&sb=doc&sc=4&st=DEALER&tr=AUTOMATIC_GEAR&tr=SEMIAUTOMATIC_GEAR&vc=Car"
    )
    api_url = build_api_url(search_url)
    parsed = urlparse(api_url)
    qs = parse_qs(parsed.query)

    assert parsed.scheme == "https"
    assert parsed.netloc == "m.mobile.de"
    assert parsed.path == "/svc/s/"
    assert "ref" not in qs
    assert "refId" not in qs
    assert qs["tr"] == ["AUTOMATIC_GEAR", "SEMIAUTOMATIC_GEAR"]
    assert qs["p"] == [":2500"]
    assert qs["ml"] == [":160000"]
    assert qs["st"] == ["DEALER"]
    assert qs["sb"] == ["doc"]


def test_parse_listing_full_payload() -> None:
    raw = {
        "id": 412345678,
        "shortTitle": "Mercedes-Benz A 140",
        "subTitle": "Automatik, Klima, Lamellenschiebedach",
        "p": "2.488\u00a0€",
        "st": "Händler",
        "created": 1796913628,
        "attr": {
            "cn": "DE",
            "z": "50933",
            "loc": "Köln",
            "fr": "07/2001",
            "pw": "60\u00a0kW\u00a0(82\u00a0PS)",
            "ft": "Benzin",
            "ml": "132.900\u00a0km",
            "tr": "Automatik",
            "gi": "06/2028",
        },
        "contact": {
            "type": "Händler",
            "name": "Automobile A.Keßler",
            "rating": {"scoreLocalized": "4,8", "totalCount": 64},
        },
        "images": [
            {"uri": "img.classistatic.de/api/v1/mo-prod/images/ab/ab123456"},
        ],
    }

    car = MobileClient.parse_listing(raw)
    assert car is not None
    assert car.listing_id == "412345678"
    assert car.title == "Mercedes-Benz A 140"
    assert car.sub_title == "Automatik, Klima, Lamellenschiebedach"
    assert car.price == "2.488 €"
    assert car.price_eur == 2488
    assert car.mileage == "132.900 km"
    assert car.first_registration == "07/2001"
    assert car.power == "60 kW (82 PS)"
    assert car.fuel == "Benzin"
    assert car.transmission == "Automatik"
    assert car.hu == "06/2028"
    assert car.location == "50933 Köln"
    assert car.dealer_name == "Automobile A.Keßler"
    assert car.dealer_rating == "4,8★ (64)"
    assert car.url == "https://suchen.mobile.de/fahrzeuge/details.html?id=412345678"
    assert car.photo_url == "https://img.classistatic.de/api/v1/mo-prod/images/ab/ab123456?rule=mo-1024.jpg"


def test_parse_listing_skips_missing_id() -> None:
    assert MobileClient.parse_listing({"shortTitle": "Ohne ID"}) is None
