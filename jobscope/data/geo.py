"""Light-weight location parsing helpers (no external geocoding services)."""

from __future__ import annotations

import re

US_STATES: dict[str, str] = {
    "AL": "Alabama", "AK": "Alaska", "AZ": "Arizona", "AR": "Arkansas", "CA": "California",
    "CO": "Colorado", "CT": "Connecticut", "DE": "Delaware", "FL": "Florida", "GA": "Georgia",
    "HI": "Hawaii", "ID": "Idaho", "IL": "Illinois", "IN": "Indiana", "IA": "Iowa",
    "KS": "Kansas", "KY": "Kentucky", "LA": "Louisiana", "ME": "Maine", "MD": "Maryland",
    "MA": "Massachusetts", "MI": "Michigan", "MN": "Minnesota", "MS": "Mississippi",
    "MO": "Missouri", "MT": "Montana", "NE": "Nebraska", "NV": "Nevada", "NH": "New Hampshire",
    "NJ": "New Jersey", "NM": "New Mexico", "NY": "New York", "NC": "North Carolina",
    "ND": "North Dakota", "OH": "Ohio", "OK": "Oklahoma", "OR": "Oregon", "PA": "Pennsylvania",
    "RI": "Rhode Island", "SC": "South Carolina", "SD": "South Dakota", "TN": "Tennessee",
    "TX": "Texas", "UT": "Utah", "VT": "Vermont", "VA": "Virginia", "WA": "Washington",
    "WV": "West Virginia", "WI": "Wisconsin", "WY": "Wyoming", "DC": "District of Columbia",
}
_STATE_BY_NAME = {name.lower(): code for code, name in US_STATES.items()}
_COUNTRY_ALIASES = {
    "usa": "United States", "us": "United States", "u.s.": "United States",
    "united states of america": "United States", "uk": "United Kingdom",
    "england": "United Kingdom", "great britain": "United Kingdom",
}
REMOTE_TOKENS = ("anywhere", "remote", "work from home", "wfh")
_PAREN = re.compile(r"\s*\(.*?\)\s*")


def normalize_country(value: str | None) -> str | None:
    """Trim and map common country aliases (``USA`` -> ``United States``)."""
    if value is None:
        return None
    clean = value.strip()
    if not clean:
        return None
    return _COUNTRY_ALIASES.get(clean.lower(), clean)


def parse_location(location: str | None, country: str | None) -> tuple[str | None, str | None, str | None]:
    """Split a location string into (city, region, us_state_code).

    Handles "City, ST", "City, Region, Country", "City, Country" and bare country names.
    Parenthetical notes such as "(+2 others)" are removed.
    """
    if not location:
        return None, None, None
    text = _PAREN.sub(" ", location).strip().strip(",")
    if not text or text.lower() in REMOTE_TOKENS:
        return None, None, None
    parts = [p.strip() for p in text.split(",") if p.strip()]
    country_l = (country or "").strip().lower()
    if parts and (
        parts[-1].lower() == country_l or normalize_country(parts[-1]) == normalize_country(country)
    ):
        parts = parts[:-1]
    if not parts:
        return None, None, None
    city = parts[0] if len(parts) >= 2 else (parts[0] if len(parts) == 1 else None)
    region = parts[1] if len(parts) >= 2 else None
    us_state = None
    if region:
        if region.upper() in US_STATES and len(region) == 2:
            us_state = region.upper()
        elif region.lower() in _STATE_BY_NAME:
            us_state = _STATE_BY_NAME[region.lower()]
    elif len(parts) == 1 and parts[0].lower() in _STATE_BY_NAME and country_l in ("united states", ""):
        # A bare state name such as "Texas" is a region, not a city.
        us_state = _STATE_BY_NAME[parts[0].lower()]
        region, city = parts[0], None
    if us_state and country_l not in ("united states", ""):
        us_state = None  # e.g. "Perth, WA, Australia" must not become Washington
    return city, region, us_state
