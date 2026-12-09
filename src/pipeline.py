"""One refresh cycle, run by GitHub Actions every 15 minutes.

  1. ingest    - live Mobi station status + Open-Meteo weather -> Neon
  2. score     - match 1-hour-old predictions to newly observed bike counts
  3. calibrate - check the last 4 hours of real outcomes across 5 simple pace
                 settings (0%, 25%, 50%, 75%, 100%) and pick the setting with
                 the smallest average miss (plain arithmetic, zero ML)
  4. predict   - write new 60-min-ahead whole-bike forecasts for every station:
                   forecast = round(now + pace * rain_factor * typical_hourly_flow)

Three forecasts are stored side by side for every station and every run:
  naive  = "same as now" (0% pace, whole bikes)
  prior  = round(now + 100% of typical hourly flow from 4 months of Mobi trips)
  served = round(now + live_pace * rain_factor * typical_hourly_flow)
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

import sources
from db import connect, init_schema
from seed_static import refresh_stations

LOCAL_TZ = ZoneInfo("America/Vancouver")
HORIZON = timedelta(minutes=60)
MATCH_TOLERANCE = timedelta(minutes=8)
MAX_MATCH_OFFSET_S = int(MATCH_TOLERANCE.total_seconds())
REBALANCE_JUMP = 8               # |change| >= 8 bikes in an hour = likely a Mobi van
CALIBRATION_WINDOW = timedelta(hours=4)
MIN_CALIBRATION_ROWS = 200
PACE_LEVELS = (0.0, 0.25, 0.50, 0.75, 1.00)
RAIN_THRESHOLD_MM = 0.2          # >= 0.2 mm forecast next hour -> apply rain damping
RAIN_FACTOR = 0.5                # halve typical commuter flow when rain is forecast

CONTEXT_COLS = [
    "prior_net", "trend_30", "trend_60", "fill_ratio", "precip_next_hr",
    "temp_c", "is_hub", "station_bias", "hour_sin", "hour_cos",
]


def log(msg: str) -> None:
    print(f"[{datetime.now(timezone.utc):%H:%M:%S}] {msg}", flush=True)


# ------------------------------------------------------------------ 1. ingest
def ingest(conn, now: datetime) -> tuple[list[dict], dict]:
    status = [s for s in sources.mobi_station_status() if s["is_installed"]]
    wx = sources.weather_now()
    with conn.cursor() as cur:
        cur.executemany(
            "insert into station_snapshots (snapshot_ts, station_id, bikes, ebikes, docks, is_renting, is_returning, last_reported) "
            "values (%s,%s,%s,%s,%s,%s,%s,%s) on conflict do nothing",
            [(now, s["station_id"], s["bikes"], s["ebikes"], s["docks"], s["is_renting"], s["is_returning"], s["last_reported"])
             for s in status],
        )
        cur.execute(
            "insert into weather_snapshots (snapshot_ts, temp_c, precip_mm, rain_mm, wind_kmh, weather_code, precip_next_hr, temp_next_hr) "
            "values (%(ts)s, %(temp_c)s, %(precip_mm)s, %(rain_mm)s, %(wind_kmh)s, %(weather_code)s, %(precip_next_hr)s, %(temp_next_hr)s) "
            "on conflict do nothing",
            {"ts": now, **wx},
        )
    log(f"ingested {len(status)} stations, weather {wx}")
    return status, wx


# ------------------------------------------------------------------ 2. score
def score(conn, now: datetime) -> int:
    n = conn.execute(
        """
        with cand as (
            select p.made_at, p.station_id, m.bikes, m.snapshot_ts
            from predictions p
            cross join lateral (
                select s.bikes, s.snapshot_ts from station_snapshots s
                where s.station_id = p.station_id
                  and s.snapshot_ts between p.target_ts - %(tol)s and p.target_ts + %(tol)s
                order by abs(extract(epoch from s.snapshot_ts - p.target_ts))
                limit 1
            ) m
            where p.actual_bikes is null
              and p.target_ts <= %(now)s + interval '5 minutes'
              and p.target_ts > %(now)s - interval '2 hours'
        )
        update predictions p
           set actual_bikes = c.bikes,
               actual_ts = c.snapshot_ts,
               rebalance_flag = abs(c.bikes - p.current_bikes) >= %(jump)s,
               scored_at = %(now)s
          from cand c
         where p.made_at = c.made_at and p.station_id = c.station_id
        """,
        {"tol": MATCH_TOLERANCE, "now": now, "jump": REBALANCE_JUMP},
    ).rowcount
    log(f"scored {n} predictions")
    return n


# --------------------------------------------------------------- 3. calibrate
def _round_bikes(pred: np.ndarray, cap: np.ndarray) -> np.ndarray:
    """Clip to station capacity and round to whole bikes (matches discrete racks)."""
    return np.rint(np.clip(pred, 0.0, cap))


def forecast_bikes(
    bikes: np.ndarray,
    cap: np.ndarray,
    prior_net: np.ndarray,
    precip_next_hr: np.ndarray,
    pace: float,
) -> np.ndarray:
    """Plain-arithmetic 60-minute bike forecast:

        forecast = round(current_bikes + pace * rain_factor * typical_hourly_flow)
    """
    rain_mult = np.where(precip_next_hr >= RAIN_THRESHOLD_MM, RAIN_FACTOR, 1.0)
    return _round_bikes(bikes + pace * rain_mult * prior_net, cap)


def calibrate_pace(conn, now: datetime) -> tuple[float, int, str]:
    """Pick the best live ridership pace (0%..100%) on the last 4 hours of real outcomes."""
    rows = conn.execute(
        """
        select capacity, current_bikes, actual_bikes, prior_net, precip_next_hr,
               prior_pred, naive_pred, actual_ts
        from predictions
        where actual_bikes is not null
          and not rebalance_flag
          and abs(extract(epoch from actual_ts - target_ts)) <= %s
          and actual_ts <= %s
          and actual_ts > %s
        order by actual_ts
        """,
        (MAX_MATCH_OFFSET_S, now, now - CALIBRATION_WINDOW),
    ).fetchall()

    cols = [
        "capacity", "current_bikes", "actual_bikes", "prior_net",
        "precip_next_hr", "prior_pred", "naive_pred", "actual_ts",
    ]
    df = pd.DataFrame(rows, columns=cols)

    pace_scores: dict[str, float] = {}
    if len(df) < MIN_CALIBRATION_ROWS:
        best_pace = 0.50
        best_mae = prior_mae = naive_mae = None
        span_h = 0.0
        served_engine = "pace"
        note = "Cold start (< 200 recent checked rows); using cautious 50% live pace"
    else:
        bikes = df.current_bikes.to_numpy(float)
        cap = df.capacity.to_numpy(float)
        actual = df.actual_bikes.to_numpy(float)
        prior_net = df.prior_net.to_numpy(float)
        precip = df.precip_next_hr.to_numpy(float)

        best_pace = 0.0
        best_obj = float("inf")
        best_mae = float("inf")
        for pace in PACE_LEVELS:
            guess = forecast_bikes(bikes, cap, prior_net, precip, pace)
            mae = float(np.mean(np.abs(guess - actual)))
            rmse = float(np.sqrt(np.mean((guess - actual) ** 2)))
            pace_scores[str(int(round(pace * 100)))] = round(mae, 4)
            # Small RMSE tie-breaker favors fewer large misses when MAE ties
            obj = mae + 0.001 * rmse
            if obj < best_obj:
                best_obj = obj
                best_pace = pace
                best_mae = mae

        prior_mae = float(np.mean(np.abs(df.prior_pred.to_numpy(float) - actual)))
        naive_mae = float(np.mean(np.abs(df.naive_pred.to_numpy(float) - actual)))
        ts = pd.to_datetime(df.actual_ts, utc=True)
        span_h = round(max((ts.max() - ts.min()).total_seconds() / 3600, 0.25), 2)
        served_engine = "naive" if best_pace == 0.0 else "pace"
        pct = int(round(best_pace * 100))
        if best_pace == 0.0:
            note = f"Quiet/rain mode: 0% pace — same-as-now leads last 4h ({best_mae:.3f} avg miss)"
        else:
            note = (
                f"Live pace {pct}% leads last 4h "
                f"({best_mae:.3f} avg miss vs {naive_mae:.3f} same-as-now)"
            )

    payload = {
        "pace": best_pace,
        "rain_factor": RAIN_FACTOR,
        "rain_threshold_mm": RAIN_THRESHOLD_MM,
        "pace_scores": pace_scores,
    }
    version = conn.execute(
        """
        insert into model_versions (
            trained_at, n_train, train_hours, features, coefs, coefs_raw,
            intercept, alpha, active, served_engine,
            holdout_mae, holdout_prior_mae, holdout_naive_mae, note
        ) values (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
        returning version
        """,
        (
            now,
            len(df),
            span_h,
            json.dumps(["prior_net", "precip_next_hr"]),
            json.dumps(payload),
            json.dumps(pace_scores),
            0.0,
            best_pace,
            best_pace > 0.0,
            served_engine,
            best_mae,
            prior_mae,
            naive_mae,
            note,
        ),
    ).fetchone()[0]
    log(
        f"calibration #{version}: n={len(df)} pace={int(best_pace * 100)}% "
        f"4h MAE={best_mae} prior={prior_mae} naive={naive_mae} engine={served_engine}"
    )
    return best_pace, version, served_engine


# ------------------------------------------------------------------ 4. predict
def build_features(conn, now: datetime, status: list[dict], wx: dict) -> pd.DataFrame:
    st = pd.DataFrame(status).set_index("station_id")
    meta = pd.DataFrame(
        conn.execute("select station_id, capacity, is_skytrain_hub from stations").fetchall(),
        columns=["station_id", "gbfs_capacity", "is_hub"],
    ).set_index("station_id")
    st = st.join(meta, how="left")
    st["capacity"] = (st.bikes + st.docks).clip(lower=1)
    st["is_hub"] = st.is_hub.fillna(False).astype(int)

    # Recent 30-min and 60-min observed change (logged for exploratory context)
    for mins in (30, 60):
        past = dict(conn.execute(
            """
            select distinct on (station_id) station_id, bikes from station_snapshots
            where snapshot_ts between %(t)s - interval '8 minutes' and %(t)s + interval '8 minutes'
            order by station_id, abs(extract(epoch from snapshot_ts - %(t)s))
            """,
            {"t": now - timedelta(minutes=mins)},
        ).fetchall())
        st[f"trend_{mins}"] = [st.bikes[i] - past[i] if i in past else 0 for i in st.index]

    # Typical hourly net flow from 4 months of Mobi trip CSVs (blend the two clock hours)
    local = now.astimezone(LOCAL_TZ)
    later = (now + HORIZON).astimezone(LOCAL_TZ)
    frac = local.minute / 60
    prior = pd.DataFrame(
        conn.execute("select station_id, day_type, hour, avg_net from historical_prior").fetchall(),
        columns=["station_id", "day_type", "hour", "avg_net"],
    ).set_index(["station_id", "day_type", "hour"]).avg_net
    day_type = lambda d: "weekend" if d.weekday() >= 5 else "weekday"
    k1, k2 = (day_type(local), local.hour), (day_type(later), later.hour)
    st["prior_net"] = [
        (1 - frac) * prior.get((i, *k1), 0.0) + frac * prior.get((i, *k2), 0.0) for i in st.index
    ]

    st["station_bias"] = 0.0
    st["fill_ratio"] = st.bikes / st.capacity
    st["precip_next_hr"] = float(wx.get("precip_next_hr") or 0)
    st["temp_c"] = float(wx.get("temp_c") or 0)
    h = local.hour + local.minute / 60
    st["hour_sin"], st["hour_cos"] = math.sin(2 * math.pi * h / 24), math.cos(2 * math.pi * h / 24)
    return st


def predict(conn, now: datetime, status, wx, pace: float, version: int, served_engine: str) -> int:
    st = build_features(conn, now, status, wx)
    cap = st.capacity.to_numpy(float)
    bikes = st.bikes.to_numpy(float)
    prior_net = st.prior_net.to_numpy(float)
    precip = st.precip_next_hr.to_numpy(float)

    naive = _round_bikes(bikes, cap)
    prior_pred = _round_bikes(bikes + prior_net, cap)
    served = forecast_bikes(bikes, cap, prior_net, precip, pace)
    served_ver = version if pace > 0.0 else None

    target = now + HORIZON
    with conn.cursor() as cur:
        cur.executemany(
            f"""insert into predictions (made_at, station_id, target_ts, model_version, capacity, current_bikes,
                {', '.join(CONTEXT_COLS)}, naive_pred, prior_pred, model_pred, served_pred)
                values ({', '.join(['%s'] * (6 + len(CONTEXT_COLS) + 4))}) on conflict do nothing""",
            [
                (now, sid, target, served_ver, int(cap[i]), int(bikes[i]),
                 *[float(st[f].iloc[i]) for f in CONTEXT_COLS],
                 float(naive[i]), float(prior_pred[i]), float(served[i]), float(served[i]))
                for i, sid in enumerate(st.index)
            ],
        )
    rain_tag = "rain 0.5x" if float(wx.get("precip_next_hr") or 0) >= RAIN_THRESHOLD_MM else "dry"
    log(f"wrote {len(st)} predictions for {target:%H:%M} UTC (pace={int(pace * 100)}%, {rain_tag})")
    return len(st)


# ------------------------------------------------------------------ run
def run(trigger: str = "manual") -> None:
    t0 = time.time()
    now = datetime.now(timezone.utc).replace(microsecond=0)
    init_schema()
    with connect() as conn:
        # One run at a time, even if a manual and a scheduled run overlap
        if not conn.execute("select pg_try_advisory_lock(42)").fetchone()[0]:
            log("another run holds the lock; exiting")
            return
        refresh_stations(conn)
        status, wx = ingest(conn, now)
        conn.commit()
        n_scored = score(conn, now)
        conn.commit()
        pace, version, served_engine = calibrate_pace(conn, now)
        conn.commit()
        n = predict(conn, now, status, wx, pace, version, served_engine)
        m = conn.execute(
            """select avg(abs(served_pred - actual_bikes)), avg(abs(prior_pred - actual_bikes)),
                      avg(abs(naive_pred - actual_bikes))
               from predictions where scored_at = %s and not rebalance_flag""",
            (now,),
        ).fetchone()
        conn.execute(
            """insert into pipeline_runs (
                run_ts, trigger, n_stations, n_scored,
                mae_model, mae_prior, mae_naive,
                served_version, served_engine, duration_s, note
            ) values (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
            (
                now, trigger, n, n_scored, m[0], m[1], m[2],
                version if pace > 0.0 else None,
                served_engine, time.time() - t0, f"pace={int(pace * 100)}%",
            ),
        )
        conn.commit()
    log(f"done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else os.environ.get("GITHUB_EVENT_NAME", "manual"))
