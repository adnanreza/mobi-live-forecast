"""The three external data sources.

1. Mobi by Rogers GBFS v2.3 (live, every minute)       -> station status + station info
2. Open-Meteo forecast API (live + hourly forecast)     -> Vancouver weather
3. City of Vancouver Open Data (static public datasets) -> local areas + SkyTrain stations
(+ the historical Mobi trip archive, used once to build a per-station prior)
"""
from __future__ import annotations

from datetime import datetime, timezone

import requests

UA = {"User-Agent": "mobi-live-forecast (teaching demo; github.com/adnanreza)"}
GBFS_ROOT = "https://gbfs.kappa.fifteen.eu/gbfs/2.3/mobi/en"
OPEN_METEO = "https://api.open-meteo.com/v1/forecast"
COV_API = "https://opendata.vancouver.ca/api/explore/v2.1/catalog/datasets"
VANCOUVER = (49.2827, -123.1207)


def _get(url: str, **params) -> dict:
    r = requests.get(url, params=params or None, headers=UA, timeout=30)
    r.raise_for_status()
    return r.json()


# ---------------------------------------------------------------- Mobi GBFS
def mobi_station_information() -> list[dict]:
    return _get(f"{GBFS_ROOT}/station_information.json")["data"]["stations"]


def mobi_station_status() -> list[dict]:
    rows = []
    for s in _get(f"{GBFS_ROOT}/station_status.json")["data"]["stations"]:
        types = {v["vehicle_type_id"]: v["count"] for v in s.get("vehicle_types_available", [])}
        rows.append(
            {
                "station_id": s["station_id"],
                "bikes": int(s.get("num_bikes_available", 0)),
                # vehicle type 2 = e-bike in Mobi's feed
                "ebikes": int(types.get("2", 0)),
                "docks": int(s.get("num_docks_available", 0)),
                "is_renting": bool(s.get("is_renting", False)),
                "is_returning": bool(s.get("is_returning", False)),
                "is_installed": bool(s.get("is_installed", False)),
                "last_reported": datetime.fromtimestamp(s["last_reported"], tz=timezone.utc)
                if s.get("last_reported")
                else None,
            }
        )
    return rows


# ---------------------------------------------------------------- Open-Meteo
def weather_now() -> dict:
    lat, lon = VANCOUVER
    d = _get(
        OPEN_METEO,
        latitude=lat,
        longitude=lon,
        current="temperature_2m,precipitation,rain,wind_speed_10m,weather_code",
        minutely_15="precipitation,temperature_2m",
        forecast_minutely_15=4,
        timezone="UTC",
    )
    cur = d["current"]
    m15 = d.get("minutely_15", {})
    next_precip = sum(x or 0 for x in m15.get("precipitation", [])[:4])
    temps = [t for t in m15.get("temperature_2m", [])[:4] if t is not None]
    return {
        "temp_c": cur.get("temperature_2m"),
        "precip_mm": cur.get("precipitation"),
        "rain_mm": cur.get("rain"),
        "wind_kmh": cur.get("wind_speed_10m"),
        "weather_code": cur.get("weather_code"),
        "precip_next_hr": round(next_precip, 2),
        "temp_next_hr": temps[-1] if temps else cur.get("temperature_2m"),
    }


# ---------------------------------------------------------------- City of Vancouver
def _cov_records(dataset: str) -> list[dict]:
    out, offset = [], 0
    while True:
        d = _get(f"{COV_API}/{dataset}/records", limit=100, offset=offset)
        out.extend(d["results"])
        offset += 100
        if offset >= d["total_count"]:
            return out


def cov_local_areas() -> list[dict]:
    return [{"name": r["name"], "geometry": r["geom"]["geometry"]} for r in _cov_records("local-area-boundary")]


def cov_skytrain_stations() -> list[dict]:
    return [
        {
            "name": r["station"],
            "lat": r["geo_point_2d"]["lat"],
            "lon": r["geo_point_2d"]["lon"],
            "local_area": r.get("geo_local_area"),
        }
        for r in _cov_records("rapid-transit-stations")
    ]
