"""Tests for mobile.de Gmail HTML and plain-text email parsing."""

from __future__ import annotations

from erstwagen_sniper.gmail_fetcher import (
    extract_listing_id_from_url,
    parse_mobile_email_html,
    parse_mobile_email_text,
)


def test_extract_listing_id_from_direct_and_redirect_urls() -> None:
    assert extract_listing_id_from_url("https://suchen.mobile.de/fahrzeuge/details.html?id=412345678&lang=de") == "412345678"
    assert (
        extract_listing_id_from_url(
            "https://link.mobile.de/track?target=https%3A%2F%2Fsuchen.mobile.de%2Ffahrzeuge%2Fdetails.html%3Fid%3D398765432"
        )
        == "398765432"
    )
    assert extract_listing_id_from_url("https://example.com/no-car") is None


def test_parse_mobile_email_html_extracts_car_fields_and_upgraded_photo() -> None:
    html_body = """
    <html><body>
      <table>
        <tr>
          <td>
            <a href="https://suchen.mobile.de/fahrzeuge/details.html?id=412345678">
              <img src="https://img.classistatic.de/api/v1/mo-prod/images/ab/ab123?rule=mo-160.jpg" />
            </a>
            <h3><a href="https://suchen.mobile.de/fahrzeuge/details.html?id=412345678">Mercedes-Benz A 140 Automatik</a></h3>
            <div>2.488 € · 132.900 km · EZ 07/2001 · 60 kW (82 PS) · Benzin · Automatik · HU 06/2028</div>
            <div>DE-50933 Köln · Händler</div>
          </td>
        </tr>
      </table>
    </body></html>
    """
    listings = parse_mobile_email_html(html_body, email_subject="Neue Treffer für deinen Suchauftrag")
    assert len(listings) == 1
    car = listings[0]
    assert car.listing_id == "412345678"
    assert car.title == "Mercedes-Benz A 140 Automatik"
    assert car.price_eur == 2488
    assert car.mileage_km == 132900
    assert car.first_registration == "07/2001"
    assert car.power_ps == 82
    assert car.fuel == "Benzin"
    assert car.transmission == "Automatik"
    assert car.hu_until == "06/2028"
    assert car.location == "50933 Köln"
    assert car.seller_type == "Händler"
    assert car.primary_photo_url == "https://img.classistatic.de/api/v1/mo-prod/images/ab/ab123?rule=mo-1024.jpg"


def test_parse_mobile_email_text_fallback() -> None:
    text = (
        "Neuer Treffer: VW Polo 1.4 Automatik 2.300 € 120.000 km EZ 05/2004 "
        "https://suchen.mobile.de/fahrzeuge/details.html?id=555666777"
    )
    listings = parse_mobile_email_text(text, email_subject="mobile.de Suchauftrag")
    assert len(listings) == 1
    assert listings[0].listing_id == "555666777"
    assert listings[0].price_eur == 2300
    assert listings[0].mileage_km == 120000
