"""Load static reference data (City of Vancouver + Mobi station info) into Neon.

Safe to re-run: everything is upserted. The pipeline also calls
`refresh_stations` so new Mobi stations are picked up automatically.
"""
from __future__ import annotations

import json
import math

from shapely.geometry import Point, shape

from db import connect, init_schema
import sources

HUB_RADIUS_M = 350  # a Mobi station this close to SkyTrain is a "transit hub"


def haversine_m(lat1, lon1, lat2, lon2) -> float:
    r = 6_371_000
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def seed_cov() -> None:
    areas = sources.cov_local_areas()
    sky = sources.cov_skytrain_stations()
    with connect() as conn:
        for a in areas:
            conn.execute(
                "insert into local_areas (name, geojson) values (%s, %s) "
                "on conflict (name) do update set geojson = excluded.geojson",
                (a["name"], json.dumps(a["geometry"])),
            )
        for s in sky:
            conn.execute(
                "insert into skytrain_stations (name, lat, lon, local_area) values (%s,%s,%s,%s) "
                "on conflict (name) do update set lat=excluded.lat, lon=excluded.lon, local_area=excluded.local_area",
                (s["name"], s["lat"], s["lon"], s["local_area"]),
            )
        conn.commit()
    print(f"local areas: {len(areas)}, skytrain stations: {len(sky)}")


def refresh_stations(conn) -> int:
    areas = [(n, shape(g)) for n, g in conn.execute("select name, geojson from local_areas").fetchall()]
    sky = conn.execute("select name, lat, lon from skytrain_stations").fetchall()
    info = sources.mobi_station_information()
    for s in info:
        pt = Point(s["lon"], s["lat"])
        area = next((n for n, poly in areas if poly.contains(pt)), None)
        if area is None:
            # CoV's 22 local planning areas exclude UBC (provincial UEL) and Stanley Park (Park Board)
            area = "UBC" if s["lon"] < -123.20 else "Stanley Park"
        dists = [(haversine_m(s["lat"], s["lon"], la, lo), n) for n, la, lo in sky]
        dist, nearest = min(dists) if dists else (None, None)
        conn.execute(
            """
            insert into stations (station_id, name, lat, lon, capacity, local_area,
                                  nearest_skytrain, skytrain_dist_m, is_skytrain_hub, updated_at)
            values (%s,%s,%s,%s,%s,%s,%s,%s,%s, now())
            on conflict (station_id) do update set
                name=excluded.name, lat=excluded.lat, lon=excluded.lon, capacity=excluded.capacity,
                local_area=excluded.local_area, nearest_skytrain=excluded.nearest_skytrain,
                skytrain_dist_m=excluded.skytrain_dist_m, is_skytrain_hub=excluded.is_skytrain_hub,
                updated_at=now()
            """,
            (
                s["station_id"], s["name"], s["lat"], s["lon"], int(s.get("capacity") or 0), area,
                nearest, dist, bool(dist is not None and dist <= HUB_RADIUS_M),
            ),
        )
    return len(info)


if __name__ == "__main__":
    init_schema()
    seed_cov()
    with connect() as conn:
        n = refresh_stations(conn)
        conn.commit()
        hubs = conn.execute("select count(*) from stations where is_skytrain_hub").fetchone()[0]
        by_area = conn.execute(
            "select local_area, count(*) from stations group by 1 order by 2 desc"
        ).fetchall()
    print(f"mobi stations: {n}, skytrain hubs: {hubs}")
    for a, c in by_area:
        print(f"  {a}: {c}")
