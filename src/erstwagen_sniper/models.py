"""Data models for mobile.de car listings."""

from __future__ import annotations

from pydantic import BaseModel


class CarListing(BaseModel):
    """Normalized representation of a mobile.de car listing from the JSON endpoint."""

    listing_id: str
    title: str
    sub_title: str = ""
    price: str = ""
    price_eur: int | None = None
    mileage: str = ""
    first_registration: str = ""
    power: str = ""
    fuel: str = ""
    transmission: str = ""
    hu: str = ""
    location: str = ""
    seller_type: str = ""
    dealer_name: str = ""
    dealer_rating: str = ""
    url: str
    photo_url: str | None = None
    created_ts: int | None = None
