from src.gmail_fetcher import (
    extract_listing_id_from_url,
    parse_mobile_email_html,
    upgrade_mobile_image_url,
)


def test_extract_listing_id_variants():
    assert extract_listing_id_from_url("https://suchen.mobile.de/fahrzeuge/details.html?id=412345678&utm_source=email") == "412345678"
    assert extract_listing_id_from_url("https://m.mobile.de/fahrzeuge/details.html?id=59790233953632&vc=Car&s=Car") == "59790233953632"
    assert extract_listing_id_from_url("https://m.mobile.de/auto-inserat/mazda-3-skyactiv/419876543.html") == "419876543"
    assert (
        extract_listing_id_from_url(
            "https://link.mobile.de/click?target=https%3A%2F%2Fsuchen.mobile.de%2Ffahrzeuge%2Fdetails.html%3Fid%3D398765432"
        )
        == "398765432"
    )
    assert extract_listing_id_from_url("https://example.com/no-listing") is None


def test_upgrade_mobile_image_url():
    thumb = "https://img.classistatic.de/api/v1/mo-prod/images/ab/ab123?rule=mo-160.jpg"
    assert upgrade_mobile_image_url(thumb) == "https://img.classistatic.de/api/v1/mo-prod/images/ab/ab123?rule=mo-1024.jpg"


def test_parse_multi_listing_html_email():
    sample_html = """
    <html><body>
      <table>
        <tr>
          <td>
            <img src="https://img.classistatic.de/api/v1/mo-prod/images/11/1111?rule=mo-160.jpg" />
            <a href="https://suchen.mobile.de/fahrzeuge/details.html?id=401111111&utm_medium=mail">
              <strong>Mazda 3 2.0 Skyactiv-G Sports-Line</strong>
            </a>
            <div>8.950 €</div>
            <div>EZ 06/2015, 118.000 km, 88 kW (120 PS), Benzin, Schaltgetriebe</div>
            <div>DE-50667 Köln · Privatanbieter · HU 08/2027</div>
          </td>
        </tr>
        <tr>
          <td>
            <img src="https://img.classistatic.de/api/v1/mo-prod/images/22/2222?rule=mo-160.jpg" />
            <img src="https://static.mobile.de/assets/logo.png" />
            <a href="https://suchen.mobile.de/fahrzeuge/details.html?id=402222222">
              <strong>BMW 116i Bastler Export</strong>
            </a>
            <div>2.400 €</div>
            <div>EZ 03/2009, 215.000 km, 122 PS, Benzin</div>
          </td>
        </tr>
      </table>
    </body></html>
    """
    listings = parse_mobile_email_html(sample_html, email_subject="Neue Treffer für deinen Suchauftrag")
    assert len(listings) == 2

    by_id = {x.listing_id: x for x in listings}
    mazda = by_id["401111111"]
    assert "Mazda 3" in mazda.title
    assert mazda.price_eur == 8950
    assert mazda.mileage_km == 118000
    assert mazda.first_registration == "06/2015"
    assert mazda.registration_year == 2015
    assert mazda.power_ps == 120
    assert mazda.power_kw == 88
    assert mazda.fuel == "Benzin"
    assert mazda.transmission == "Schaltgetriebe"
    assert mazda.seller_type == "Privat"
    assert mazda.hu_until == "08/2027"
    assert mazda.image_urls == ["https://img.classistatic.de/api/v1/mo-prod/images/11/1111?rule=mo-1024.jpg"]

    bmw = by_id["402222222"]
    assert bmw.price_eur == 2400
    assert bmw.mileage_km == 215000
    # Logo-Bild wurde herausgefiltert
    assert len(bmw.image_urls) == 1
