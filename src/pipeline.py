"""One refresh cycle, run by GitHub Actions every ~10 minutes.

  1. ingest   - live Mobi station status + Open-Meteo weather -> Neon
  2. score    - match earlier 60-min-ahead predictions to the actual bike counts
  3. retrain  - refit the model on every scored prediction so far (expanding window),
                evaluate it on the most recent 2 hours it has NOT seen, and only let it
                serve forecasts once it beats the historical prior
  4. predict  - write new 60-min-ahead forecasts for every station

Three forecasts are stored side by side for every station and every run:
  naive  = "same as now" (persistence)
  prior  = now + historical net flow for this station/hour (from the trip archive)
  model  = now + Ridge-predicted change, learned from live data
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
from sklearn.linear_model import Ridge

import sources
from db import connect, init_schema
from seed_static import refresh_stations

LOCAL_TZ = ZoneInfo("America/Vancouver")
HORIZON = timedelta(minutes=60)
MATCH_TOLERANCE = timedelta(minutes=10)
REBALANCE_JUMP = 8           # |change| >= 8 bikes in an hour = a van moved bikes
MIN_TRAIN_ROWS = 800
HOLDOUT = timedelta(hours=2)
FEATURES = [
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
            where p.actual_bikes is null and p.target_ts <= %(now)s + interval '5 minutes'
        )
        update predictions p
           set actual_bikes = c.bikes, actual_ts = c.snapshot_ts,
               rebalance_flag = abs(c.bikes - p.current_bikes) >= %(jump)s
          from cand c
         where p.made_at = c.made_at and p.station_id = c.station_id
        """,
        {"tol": MATCH_TOLERANCE, "now": now, "jump": REBALANCE_JUMP},
    ).rowcount
    log(f"scored {n} predictions")
    return n


# ------------------------------------------------------------------ 3. retrain
def _fit(df: pd.DataFrame) -> Ridge:
    X = df[FEATURES].to_numpy(float)
    y = (df.actual_bikes - df.current_bikes).to_numpy(float)
    return Ridge(alpha=1.0).fit(X, y)


def _mae(df: pd.DataFrame, pred: np.ndarray) -> float:
    cap = (df.capacity).to_numpy(float)
    pred = np.clip(df.current_bikes.to_numpy(float) + pred, 0, cap)
    return float(np.mean(np.abs(pred - df.actual_bikes.to_numpy(float))))


def retrain(conn, now: datetime) -> tuple[Ridge | None, int | None, bool]:
    rows = conn.execute(
        f"select made_at, capacity, current_bikes, actual_bikes, prior_pred, naive_pred, {', '.join(FEATURES)} "
        "from predictions where actual_bikes is not null and not rebalance_flag "
        "and made_at > %s order by made_at",
        (now - timedelta(days=7),),
    ).fetchall()
    cols = ["made_at", "capacity", "current_bikes", "actual_bikes", "prior_pred", "naive_pred", *FEATURES]
    df = pd.DataFrame(rows, columns=cols)
    if len(df) < MIN_TRAIN_ROWS:
        log(f"only {len(df)} scored rows; serving the historical prior (cold start)")
        return None, None, False

    df["made_at"] = pd.to_datetime(df.made_at, utc=True)
    cutoff = df.made_at.max() - HOLDOUT
    train, hold = df[df.made_at <= cutoff], df[df.made_at > cutoff]
    hold_mae = prior_mae = naive_mae = None
    active = False
    if len(train) >= MIN_TRAIN_ROWS // 2 and len(hold) > 0:
        m = _fit(train)
        hold_mae = _mae(hold, m.predict(hold[FEATURES].to_numpy(float)))
        prior_mae = float(np.mean(np.abs(hold.prior_pred - hold.actual_bikes)))
        naive_mae = float(np.mean(np.abs(hold.naive_pred - hold.actual_bikes)))
        active = hold_mae < prior_mae

        # learning curve: same unseen holdout, increasing amounts of training history
        start = train.made_at.min()
        span_h = (cutoff - start).total_seconds() / 3600
        steps = sorted({h for h in [1, 2, 3, 4, 6, 8, 12, 16, 24, 36, 48, 72, 96] if h < span_h} | {round(span_h, 2)})
        with conn.cursor() as cur:
            for h in steps:
                sub = train[train.made_at >= cutoff - timedelta(hours=h)]
                if len(sub) < 200:
                    continue
                mm = _fit(sub)
                cur.execute(
                    "insert into learning_curve values (%s,%s,%s,%s,%s,%s) on conflict do nothing",
                    (now, float(h), len(sub), _mae(hold, mm.predict(hold[FEATURES].to_numpy(float))), prior_mae, naive_mae),
                )

    model = _fit(df)  # serve with everything we know
    span = (df.made_at.max() - df.made_at.min()).total_seconds() / 3600
    version = conn.execute(
        "insert into model_versions (trained_at, n_train, train_hours, features, coefs, intercept, active, "
        "holdout_mae, holdout_prior_mae, holdout_naive_mae, note) values (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) returning version",
        (now, len(df), span, json.dumps(FEATURES), json.dumps(dict(zip(FEATURES, map(float, model.coef_)))),
         float(model.intercept_), active, hold_mae, prior_mae, naive_mae,
         "beats prior on unseen holdout" if active else "not yet better than prior; prior keeps serving"),
    ).fetchone()[0]
    log(f"model v{version}: n={len(df)} holdout MAE model={hold_mae} prior={prior_mae} naive={naive_mae} active={active}")
    return model, version, active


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

    # trends: compare with snapshots ~30 and ~60 minutes ago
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

    # historical prior net flow over the next hour (blend the two clock hours it spans)
    local = now.astimezone(LOCAL_TZ)
    later = (now + HORIZON).astimezone(LOCAL_TZ)
    frac = local.minute / 60
    prior = pd.DataFrame(
        conn.execute("select station_id, day_type, hour, avg_net from historical_prior").fetchall(),
        columns=["station_id", "day_type", "hour", "avg_net"],
    ).set_index(["station_id", "day_type", "hour"]).avg_net
    dt = lambda d: "weekend" if d.weekday() >= 5 else "weekday"
    k1, k2 = (dt(local), local.hour), (dt(later), later.hour)
    st["prior_net"] = [
        (1 - frac) * prior.get((i, *k1), 0.0) + frac * prior.get((i, *k2), 0.0) for i in st.index
    ]

    # station bias: how this station has recently deviated from the prior (self-correction)
    bias = dict(conn.execute(
        """
        select station_id, sum(actual_bikes - current_bikes - prior_net) / (count(*) + 5)
        from predictions
        where actual_bikes is not null and not rebalance_flag and made_at > %s
        group by station_id
        """,
        (now - timedelta(hours=24),),
    ).fetchall())
    st["station_bias"] = [float(bias.get(i, 0.0)) for i in st.index]

    st["fill_ratio"] = st.bikes / st.capacity
    st["precip_next_hr"] = float(wx.get("precip_next_hr") or 0)
    st["temp_c"] = float(wx.get("temp_c") or 0)
    h = local.hour + local.minute / 60
    st["hour_sin"], st["hour_cos"] = math.sin(2 * math.pi * h / 24), math.cos(2 * math.pi * h / 24)
    return st


def predict(conn, now: datetime, status, wx, model, version, active) -> int:
    st = build_features(conn, now, status, wx)
    cap = st.capacity.to_numpy(float)
    bikes = st.bikes.to_numpy(float)
    naive = bikes
    prior_pred = np.clip(bikes + st.prior_net.to_numpy(float), 0, cap)
    model_pred = (
        np.clip(bikes + model.predict(st[FEATURES].to_numpy(float)), 0, cap) if model is not None else prior_pred
    )
    served = model_pred if active else prior_pred
    target = now + HORIZON
    with conn.cursor() as cur:
        cur.executemany(
            f"""insert into predictions (made_at, station_id, target_ts, model_version, capacity, current_bikes,
                {', '.join(FEATURES)}, naive_pred, prior_pred, model_pred, served_pred)
                values ({', '.join(['%s'] * (6 + len(FEATURES) + 4))}) on conflict do nothing""",
            [
                (now, sid, target, version if active else None, int(cap[i]), int(bikes[i]),
                 *[float(st[f].iloc[i]) for f in FEATURES],
                 float(naive[i]), float(prior_pred[i]), float(model_pred[i]), float(served[i]))
                for i, sid in enumerate(st.index)
            ],
        )
    log(f"wrote {len(st)} predictions for {target:%H:%M} UTC (served by {'model v%s' % version if active else 'prior'})")
    return len(st)


# ------------------------------------------------------------------ run
def run(trigger: str = "manual") -> None:
    t0 = time.time()
    now = datetime.now(timezone.utc).replace(microsecond=0)
    init_schema()
    with connect() as conn:
        # one run at a time, even if a manual and a scheduled run overlap
        if not conn.execute("select pg_try_advisory_lock(42)").fetchone()[0]:
            log("another run holds the lock; exiting")
            return
        refresh_stations(conn)
        status, wx = ingest(conn, now)
        conn.commit()
        n_scored = score(conn, now)
        conn.commit()
        model, version, active = retrain(conn, now)
        conn.commit()
        n = predict(conn, now, status, wx, model, version, active)
        m = conn.execute(
            """select avg(abs(served_pred - actual_bikes)), avg(abs(prior_pred - actual_bikes)),
                      avg(abs(naive_pred - actual_bikes))
               from predictions where actual_ts = %s and not rebalance_flag""",
            (now,),
        ).fetchone()
        conn.execute(
            "insert into pipeline_runs values (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)",
            (now, trigger, n, n_scored, m[0], m[1], m[2], version if active else None, time.time() - t0, None),
        )
        conn.commit()
    log(f"done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else os.environ.get("GITHUB_EVENT_NAME", "manual"))
