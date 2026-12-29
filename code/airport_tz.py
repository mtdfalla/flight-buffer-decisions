"""Time zone of each airport. BTS schedule times are local and METAR times are UTC."""

AIRPORT_TZ: dict[str, str] = {
    # Eastern (America/New_York): handles EST/EDT
    "ATL": "America/New_York", "BOS": "America/New_York", "BWI": "America/New_York",
    "CLT": "America/New_York", "DCA": "America/New_York", "DTW": "America/New_York",
    "EWR": "America/New_York", "FLL": "America/New_York", "IAD": "America/New_York",
    "IND": "America/New_York", "JFK": "America/New_York", "LGA": "America/New_York",
    "MCO": "America/New_York", "MIA": "America/New_York", "PHL": "America/New_York",
    "PIT": "America/New_York", "PVD": "America/New_York", "RDU": "America/New_York",
    "RSW": "America/New_York", "TPA": "America/New_York",

    # Central (America/Chicago): handles CST/CDT
    "AUS": "America/Chicago", "BNA": "America/Chicago", "DAL": "America/Chicago",
    "DFW": "America/Chicago", "HOU": "America/Chicago", "IAH": "America/Chicago",
    "MCI": "America/Chicago", "MDW": "America/Chicago", "MEM": "America/Chicago",
    "MKE": "America/Chicago", "MSP": "America/Chicago", "MSY": "America/Chicago",
    "ORD": "America/Chicago", "SAT": "America/Chicago", "STL": "America/Chicago",

    # Mountain (America/Denver): handles MST/MDT
    "DEN": "America/Denver", "SLC": "America/Denver",

    # Arizona (America/Phoenix): does NOT observe DST
    "PHX": "America/Phoenix",

    # Pacific (America/Los_Angeles): handles PST/PDT
    "LAS": "America/Los_Angeles", "LAX": "America/Los_Angeles",
    "OAK": "America/Los_Angeles", "ONT": "America/Los_Angeles",
    "PDX": "America/Los_Angeles", "SAN": "America/Los_Angeles",
    "SEA": "America/Los_Angeles", "SFO": "America/Los_Angeles",
    "SJC": "America/Los_Angeles", "SMF": "America/Los_Angeles",
    "SNA": "America/Los_Angeles",

}


def get_tz(airport: str) -> str | None:
    return AIRPORT_TZ.get(airport)
