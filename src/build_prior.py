"""Build a per-station, per-hour prior from the public Mobi trip archive.

Source: https://www.mobibikes.ca/en/system-data (monthly trip files; the same
archive used by mobi-transit-explorer). We use recent winter months plus the
latest month so the prior reflects December riding and the current station set.

Output: historical_prior(station_id, day_type, hour) = average departures,
arrivals and net flow (arrivals - departures) per hour on that kind of day.
"""
from __future__ import annotations

import glob
import sys

import pandas as pd

from db import connect, init_schema


def load_trips(paths: list[str]) -> pd.DataFrame:
    frames = []
    for p in paths:
        d = pd.read_csv(p, encoding="utf-8-sig", usecols=["Departure", "Return", "Departure station", "Return station"])
        frames.append(d)
    t = pd.concat(frames, ignore_index=True)
    t["dep_ts"] = pd.to_datetime(t["Departure"], errors="coerce")
    t["ret_ts"] = pd.to_datetime(t["Return"], errors="coerce")
    t["dep_id"] = t["Departure station"].astype(str).str.extract(r"^(\d{4})")[0]
    t["ret_id"] = t["Return station"].astype(str).str.extract(r"^(\d{4})")[0]
    return t


def day_type(ts: pd.Series) -> pd.Series:
    return ts.dt.day_of_week.map(lambda d: "weekend" if d >= 5 else "weekday")


def build(paths: list[str]) -> pd.DataFrame:
    t = load_trips(paths)
    dep = t.dropna(subset=["dep_ts", "dep_id"]).assign(
        station_id=lambda x: x.dep_id, hour=lambda x: x.dep_ts.dt.hour, day_type=lambda x: day_type(x.dep_ts),
        date=lambda x: x.dep_ts.dt.date,
    )
    ret = t.dropna(subset=["ret_ts", "ret_id"]).assign(
        station_id=lambda x: x.ret_id, hour=lambda x: x.ret_ts.dt.hour, day_type=lambda x: day_type(x.ret_ts),
        date=lambda x: x.ret_ts.dt.date,
    )
    # number of distinct days of each type covered by the files
    all_days = pd.Series(pd.to_datetime(pd.concat([dep.date, ret.date]).unique()))
    n_days = all_days.dt.day_of_week.map(lambda d: "weekend" if d >= 5 else "weekday").value_counts().to_dict()

    d_counts = dep.groupby(["station_id", "day_type", "hour"]).size().rename("departures")
    r_counts = ret.groupby(["station_id", "day_type", "hour"]).size().rename("arrivals")
    g = pd.concat([d_counts, r_counts], axis=1).fillna(0)

    # complete grid so missing hours are explicit zeros
    stations = sorted(set(dep.station_id) | set(ret.station_id))
    idx = pd.MultiIndex.from_product([stations, ["weekday", "weekend"], range(24)], names=g.index.names)
    g = g.reindex(idx, fill_value=0).reset_index()
    g["n_days"] = g.day_type.map(n_days).astype(int)
    g["avg_departures"] = g.departures / g.n_days
    g["avg_arrivals"] = g.arrivals / g.n_days
    g["avg_net"] = g.avg_arrivals - g.avg_departures
    return g


def save(g: pd.DataFrame) -> None:
    with connect() as conn:
        conn.execute("truncate historical_prior")
        with conn.cursor() as cur:
            with cur.copy(
                "copy historical_prior (station_id, day_type, hour, avg_departures, avg_arrivals, avg_net, n_days) from stdin"
            ) as cp:
                for r in g.itertuples(index=False):
                    cp.write_row((r.station_id, r.day_type, int(r.hour), float(r.avg_departures),
                                  float(r.avg_arrivals), float(r.avg_net), int(r.n_days)))
        conn.commit()


if __name__ == "__main__":
    paths = sys.argv[1:] or sorted(glob.glob("scratch/trips/*.csv"))
    init_schema()
    g = build(paths)
    save(g)
    print(f"files: {len(paths)}  prior rows: {len(g)}  stations: {g.station_id.nunique()}")
    top = g[g.day_type == "weekday"].groupby("hour")[["avg_departures"]].sum().round(0).T
    print("system departures per weekday hour:\n", top.to_string())
