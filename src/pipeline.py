"""One refresh cycle, run by GitHub Actions every 15 minutes.

  1. ingest   - live Mobi station status + Open-Meteo weather -> Neon
  2. score    - match earlier 60-min-ahead predictions to the actual bike counts
  3. retrain  - refit a standardized RidgeCV model (TimeSeriesSplit) on every
                clean scored prediction so far (expanding window), evaluate on
                the most recent unseen 2-hour holdout with strict temporal
                purging (target_ts & actual_ts <= holdout_start), and apply
                3-way gating ({naive, prior, ridge}) with hysteresis
  4. predict  - write new 60-min-ahead whole-bike forecasts for every station

Three forecasts are stored side by side for every station and every run:
  naive  = "same as now" (persistence, integer)
  prior  = round(now + historical net flow for this station/hour)
  model  = round(now + RidgeCV-predicted change, learned from live data)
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
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import sources
from db import connect, init_schema
from seed_static import refresh_stations

LOCAL_TZ = ZoneInfo("America/Vancouver")
HORIZON = timedelta(minutes=60)
MATCH_TOLERANCE = timedelta(minutes=8)
MAX_MATCH_OFFSET_S = int(MATCH_TOLERANCE.total_seconds())
REBALANCE_JUMP = 8           # |change| >= 8 bikes in an hour = a van moved bikes
MIN_TRAIN_ROWS = 800
HOLDOUT = timedelta(hours=2)
HYSTERESIS_MARGIN = 0.01     # require >= 1% holdout MAE win on 2 consecutive retrains to switch
ALPHAS = np.logspace(-2, 3, 12)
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


# ------------------------------------------------------------------ 3. retrain
def _round_bikes(pred: np.ndarray, cap: np.ndarray) -> np.ndarray:
    """Clip to station capacity and round to whole bikes (matches discrete bike counts & MAE)."""
    return np.rint(np.clip(pred, 0.0, cap))


def _fit(df: pd.DataFrame) -> tuple[Pipeline, float, dict[str, float], dict[str, float], float]:
    X = df[FEATURES].to_numpy(float)
    y = (df.actual_bikes - df.current_bikes).to_numpy(float)
    cv = TimeSeriesSplit(n_splits=4)
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("ridge", RidgeCV(alphas=ALPHAS, cv=cv)),
    ])
    pipe.fit(X, y)
    scaler = pipe.named_steps["scaler"]
    ridge = pipe.named_steps["ridge"]
    scale = np.where(scaler.scale_ > 0, scaler.scale_, 1.0)
    coefs_std = {f: float(w) for f, w in zip(FEATURES, ridge.coef_)}
    coefs_raw = {f: float(w / s) for f, w, s in zip(FEATURES, ridge.coef_, scale)}
    return pipe, float(ridge.alpha_), coefs_std, coefs_raw, float(ridge.intercept_)


def _mae(df: pd.DataFrame, delta_pred: np.ndarray) -> float:
    cap = df.capacity.to_numpy(float)
    pred = _round_bikes(df.current_bikes.to_numpy(float) + delta_pred, cap)
    return float(np.mean(np.abs(pred - df.actual_bikes.to_numpy(float))))


def _select_engine(
    scores: dict[str, float],
    prev_row: tuple | None,
) -> tuple[str, str]:
    """Three-way gating over {naive, prior, ridge} with 1% / 2-retrain hysteresis."""
    best = min(scores, key=scores.get)
    labels = {"ridge": "Ridge", "prior": "Prior", "naive": "Naive"}

    if prev_row is None:
        return best, f"{labels[best]} leads unseen holdout ({scores[best]:.3f} MAE)"

    prev_engine, prev_active, prev_hold, prev_prior, prev_naive = prev_row
    incumbent = prev_engine or ("ridge" if prev_active else "prior")
    if incumbent not in scores:
        incumbent = "prior"

    if best == incumbent:
        if incumbent == "ridge":
            return "ridge", f"ACTIVE: Ridge leads unseen holdout ({scores['ridge']:.3f} vs prior {scores['prior']:.3f})"
        return incumbent, f"{labels[incumbent]} leads unseen holdout ({scores[incumbent]:.3f} MAE)"

    inc_mae = scores[incumbent]
    rel_gain = (inc_mae - scores[best]) / inc_mae if inc_mae > 0 else 0.0

    prev_scores = {"ridge": prev_hold, "prior": prev_prior, "naive": prev_naive}
    prev_inc = prev_scores.get(incumbent)
    prev_best = prev_scores.get(best)
    prev_won = (
        prev_inc is not None
        and prev_best is not None
        and prev_inc > 0
        and (prev_inc - prev_best) / prev_inc >= HYSTERESIS_MARGIN
    )

    if rel_gain >= HYSTERESIS_MARGIN and prev_won:
        return (
            best,
            f"SWITCH -> {labels[best]}: beat {labels[incumbent]} by {rel_gain * 100:.1f}% on 2 consecutive retrains",
        )
    # One-time safety guard when upgrading from legacy 2-way gating (prev_engine was NULL)
    if prev_engine is None and incumbent != "naive" and scores[incumbent] > scores["naive"]:
        return (
            best,
            f"3-way gate init -> {labels[best]} ({scores[best]:.3f} MAE; never worse than naive {scores['naive']:.3f})",
        )
    if rel_gain >= HYSTERESIS_MARGIN:
        return (
            incumbent,
            f"SHADOW: {labels[best]} leads by {rel_gain * 100:.1f}% (1/2 retrains needed to replace {labels[incumbent]})",
        )
    return (
        incumbent,
        f"SHADOW: {labels[best]} within 1% of {labels[incumbent]} ({labels[incumbent]} keeps serving)",
    )


def retrain(conn, now: datetime) -> tuple[Pipeline | None, int | None, str]:
    rows = conn.execute(
        f"select made_at, target_ts, actual_ts, capacity, current_bikes, actual_bikes, prior_pred, naive_pred, {', '.join(FEATURES)} "
        "from predictions where actual_bikes is not null and not rebalance_flag "
        "and abs(extract(epoch from actual_ts - target_ts)) <= %s "
        "and made_at > %s order by made_at",
        (MAX_MATCH_OFFSET_S, now - timedelta(days=7)),
    ).fetchall()
    cols = ["made_at", "target_ts", "actual_ts", "capacity", "current_bikes", "actual_bikes", "prior_pred", "naive_pred", *FEATURES]
    df = pd.DataFrame(rows, columns=cols)
    if len(df) < MIN_TRAIN_ROWS:
        log(f"only {len(df)} clean scored rows; serving the historical prior (cold start)")
        return None, None, "prior"

    df["made_at"] = pd.to_datetime(df.made_at, utc=True)
    df["target_ts"] = pd.to_datetime(df.target_ts, utc=True)
    df["actual_ts"] = pd.to_datetime(df.actual_ts, utc=True)

    # Strict temporal purging: holdout starts 2 hours before latest scored made_at;
    # training rows must have BOTH target_ts and actual_ts <= holdout_start so zero outcomes leak.
    holdout_start = df.made_at.max() - HOLDOUT
    hold = df[df.made_at > holdout_start]
    train = df[(df.target_ts <= holdout_start) & (df.actual_ts <= holdout_start)]
    if len(train) > 0 and len(hold) > 0:
        assert train.target_ts.max() <= holdout_start, "Temporal leak: train target_ts overlaps holdout"
        assert train.actual_ts.max() <= holdout_start, "Temporal leak: train actual_ts overlaps holdout"

    prev_row = conn.execute(
        "select served_engine, active, holdout_mae, holdout_prior_mae, holdout_naive_mae "
        "from model_versions order by version desc limit 1"
    ).fetchone()

    hold_mae = prior_mae = naive_mae = None
    served_engine = (prev_row[0] if prev_row and prev_row[0] else "prior")
    note = "awaiting sufficient purged training rows for unseen holdout; prior keeps serving"

    if len(train) >= MIN_TRAIN_ROWS // 2 and len(hold) > 0:
        m, *_ = _fit(train)
        hold_mae = _mae(hold, m.predict(hold[FEATURES].to_numpy(float)))
        prior_mae = float(np.mean(np.abs(hold.prior_pred - hold.actual_bikes)))
        naive_mae = float(np.mean(np.abs(hold.naive_pred - hold.actual_bikes)))
        scores = {"ridge": hold_mae, "prior": prior_mae, "naive": naive_mae}
        served_engine, note = _select_engine(scores, prev_row)

        # Controlled learning curve: same unseen holdout, strictly purged expanding training slices
        train_end = train.made_at.max()
        start = train.made_at.min()
        span_h = max((train_end - start).total_seconds() / 3600, 0.25)
        steps = sorted({h for h in [1, 2, 3, 4, 6, 8, 12, 16, 24, 36, 48, 72, 96] if h < span_h} | {round(span_h, 2)})
        with conn.cursor() as cur:
            for h in steps:
                sub = train[train.made_at >= train_end - timedelta(hours=h)]
                if len(sub) < 200:
                    continue
                assert sub.actual_ts.max() <= holdout_start, "Temporal leak in learning curve slice"
                mm, *_ = _fit(sub)
                cur.execute(
                    "insert into learning_curve values (%s,%s,%s,%s,%s,%s) on conflict do nothing",
                    (now, float(h), len(sub), _mae(hold, mm.predict(hold[FEATURES].to_numpy(float))), prior_mae, naive_mae),
                )

    active = served_engine == "ridge"
    model, alpha, coefs_std, coefs_raw, intercept = _fit(df)  # serve with everything we know
    span = (df.made_at.max() - df.made_at.min()).total_seconds() / 3600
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
            now, len(df), span, json.dumps(FEATURES),
            json.dumps(coefs_std), json.dumps(coefs_raw),
            intercept, alpha, active, served_engine,
            hold_mae, prior_mae, naive_mae, note,
        ),
    ).fetchone()[0]
    log(
        f"model v{version}: n={len(df)} alpha={alpha:.3g} holdout MAE "
        f"ridge={hold_mae} prior={prior_mae} naive={naive_mae} served={served_engine}"
    )
    return model, version, served_engine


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
        where actual_bikes is not null and not rebalance_flag
          and abs(extract(epoch from actual_ts - target_ts)) <= %s
          and made_at > %s
        group by station_id
        """,
        (MAX_MATCH_OFFSET_S, now - timedelta(hours=24)),
    ).fetchall())
    st["station_bias"] = [float(bias.get(i, 0.0)) for i in st.index]

    st["fill_ratio"] = st.bikes / st.capacity
    st["precip_next_hr"] = float(wx.get("precip_next_hr") or 0)
    st["temp_c"] = float(wx.get("temp_c") or 0)
    h = local.hour + local.minute / 60
    st["hour_sin"], st["hour_cos"] = math.sin(2 * math.pi * h / 24), math.cos(2 * math.pi * h / 24)
    return st


def predict(conn, now: datetime, status, wx, model, version, served_engine: str) -> int:
    st = build_features(conn, now, status, wx)
    cap = st.capacity.to_numpy(float)
    bikes = st.bikes.to_numpy(float)
    naive = _round_bikes(bikes, cap)
    prior_pred = _round_bikes(bikes + st.prior_net.to_numpy(float), cap)
    model_pred = (
        _round_bikes(bikes + model.predict(st[FEATURES].to_numpy(float)), cap)
        if model is not None
        else prior_pred
    )
    if served_engine == "ridge" and model is not None:
        served = model_pred
        served_ver = version
    elif served_engine == "naive":
        served = naive
        served_ver = None
    else:
        served = prior_pred
        served_ver = None

    target = now + HORIZON
    with conn.cursor() as cur:
        cur.executemany(
            f"""insert into predictions (made_at, station_id, target_ts, model_version, capacity, current_bikes,
                {', '.join(FEATURES)}, naive_pred, prior_pred, model_pred, served_pred)
                values ({', '.join(['%s'] * (6 + len(FEATURES) + 4))}) on conflict do nothing""",
            [
                (now, sid, target, served_ver, int(cap[i]), int(bikes[i]),
                 *[float(st[f].iloc[i]) for f in FEATURES],
                 float(naive[i]), float(prior_pred[i]), float(model_pred[i]), float(served[i]))
                for i, sid in enumerate(st.index)
            ],
        )
    eng_label = f"ridge v{served_ver}" if served_ver is not None else served_engine
    log(f"wrote {len(st)} predictions for {target:%H:%M} UTC (served by {eng_label})")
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
        model, version, served_engine = retrain(conn, now)
        conn.commit()
        n = predict(conn, now, status, wx, model, version, served_engine)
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
                version if served_engine == "ridge" else None,
                served_engine, time.time() - t0, None,
            ),
        )
        conn.commit()
    log(f"done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else os.environ.get("GITHUB_EVENT_NAME", "manual"))
