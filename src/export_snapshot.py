"""Export a compact live dashboard snapshot from Neon PostgreSQL for the HF Static Space.

Neon PostgreSQL remains the single source of truth holding all four integrated
sources, raw snapshots, scored predictions, model versions, and learning curves.
After each pipeline run, this script exports a lightweight JSON snapshot and
publishes it to the Hugging Face Static Space so the live public dashboard
loads instantaneously and updates automatically on every scheduled run.
"""
from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path

from db import connect

SPACE_REPO_ID = os.environ.get("HF_SPACE_REPO", "adnanreza/mobi-live-forecast")
OUT_PATH = Path(__file__).resolve().parent.parent / "space" / "data" / "dashboard.json"


def _iso(val) -> str | None:
    if val is None:
        return None
    if isinstance(val, datetime):
        if val.tzinfo is None:
            val = val.replace(tzinfo=timezone.utc)
        return val.astimezone(timezone.utc).isoformat()
    return str(val)


def _num(val, digits: int = 3):
    if val is None:
        return None
    return round(float(val), digits)


def build_snapshot() -> dict:
    with connect() as conn:
        # 1. Latest stations + latest 60-min forecast
        station_rows = conn.execute(
            """
            with last_snap as (select max(snapshot_ts) as ts from station_snapshots),
                 last_pred as (select max(made_at) as ts from predictions)
            select
                st.station_id, st.name, st.lat, st.lon, st.local_area,
                st.nearest_skytrain, round(st.skytrain_dist_m::numeric, 0), st.is_skytrain_hub,
                sn.snapshot_ts, sn.bikes, sn.ebikes, sn.docks, (sn.bikes + sn.docks) as capacity,
                sn.is_renting, sn.is_returning,
                p.made_at, p.target_ts, p.model_version, p.prior_net, p.trend_30,
                p.naive_pred, p.prior_pred, p.model_pred, p.served_pred
            from stations st
            join station_snapshots sn
              on sn.station_id = st.station_id and sn.snapshot_ts = (select ts from last_snap)
            left join predictions p
              on p.station_id = st.station_id and p.made_at = (select ts from last_pred)
            order by st.station_id
            """
        ).fetchall()

        stations = []
        latest_snap_ts = None
        for r in station_rows:
            if latest_snap_ts is None and r[8] is not None:
                latest_snap_ts = r[8]
            stations.append(
                {
                    "id": r[0],
                    "name": r[1],
                    "lat": _num(r[2], 5),
                    "lon": _num(r[3], 5),
                    "area": r[4] or "Vancouver",
                    "skytrain": r[5],
                    "skytrain_m": int(r[6]) if r[6] is not None else None,
                    "hub": bool(r[7]),
                    "bikes": int(r[9]),
                    "ebikes": int(r[10]),
                    "docks": int(r[11]),
                    "cap": max(1, int(r[12])),
                    "renting": bool(r[13]),
                    "returning": bool(r[14]),
                    "made_at": _iso(r[15]),
                    "target_ts": _iso(r[16]),
                    "model_version": int(r[17]) if r[17] is not None else None,
                    "prior_net": _num(r[18], 2),
                    "trend_30": _num(r[19], 2),
                    "naive": _num(r[20], 2),
                    "prior": _num(r[21], 2),
                    "model": _num(r[22], 2),
                    "served": _num(r[23], 2) if r[23] is not None else float(r[9]),
                }
            )

        # 2. SkyTrain reference stations
        sky_rows = conn.execute(
            "select name, lat, lon, local_area from skytrain_stations order by name"
        ).fetchall()
        skytrain = [
            {"name": r[0], "lat": _num(r[1], 5), "lon": _num(r[2], 5), "area": r[3]}
            for r in sky_rows
        ]

        # 3. Latest weather
        wx_row = conn.execute(
            """
            select snapshot_ts, temp_c, precip_mm, rain_mm, wind_kmh,
                   weather_code, precip_next_hr, temp_next_hr
            from weather_snapshots order by snapshot_ts desc limit 1
            """
        ).fetchone()
        weather_latest = (
            {
                "ts": _iso(wx_row[0]),
                "temp_c": _num(wx_row[1], 1),
                "precip_mm": _num(wx_row[2], 2),
                "rain_mm": _num(wx_row[3], 2),
                "wind_kmh": _num(wx_row[4], 1),
                "code": int(wx_row[5]) if wx_row[5] is not None else None,
                "precip_next_hr": _num(wx_row[6], 2),
                "temp_next_hr": _num(wx_row[7], 1),
            }
            if wx_row
            else None
        )

        # 4. Accuracy summary (tight <= 8 min match tolerance + clean vs all-rows transparency)
        acc_row = conn.execute(
            """
            with matched as (
                select *,
                       (actual_bikes is not null and abs(extract(epoch from actual_ts - target_ts)) <= 480) as valid_match
                from predictions
            )
            select
                count(*) filter (where valid_match),
                count(*) filter (where valid_match and not rebalance_flag),
                count(*) filter (where valid_match and rebalance_flag),
                avg(abs(served_pred - actual_bikes)) filter (where valid_match and not rebalance_flag),
                avg(abs(model_pred - actual_bikes)) filter (where valid_match and not rebalance_flag),
                avg(abs(prior_pred - actual_bikes)) filter (where valid_match and not rebalance_flag),
                avg(abs(naive_pred - actual_bikes)) filter (where valid_match and not rebalance_flag),
                sqrt(avg(power(served_pred - actual_bikes, 2)) filter (where valid_match and not rebalance_flag)),
                sqrt(avg(power(model_pred - actual_bikes, 2)) filter (where valid_match and not rebalance_flag)),
                sqrt(avg(power(prior_pred - actual_bikes, 2)) filter (where valid_match and not rebalance_flag)),
                sqrt(avg(power(naive_pred - actual_bikes, 2)) filter (where valid_match and not rebalance_flag)),
                avg(abs(served_pred - actual_bikes)) filter (where valid_match),
                avg(abs(naive_pred - actual_bikes)) filter (where valid_match),
                sqrt(avg(power(served_pred - actual_bikes, 2)) filter (where valid_match)),
                sqrt(avg(power(naive_pred - actual_bikes, 2)) filter (where valid_match)),
                min(target_ts) filter (where actual_bikes is null and target_ts > now() - interval '20 minutes')
            from matched
            """
        ).fetchone()
        accuracy = {
            "total_scored": int(acc_row[0] or 0),
            "clean_scored": int(acc_row[1] or 0),
            "rebalance_events": int(acc_row[2] or 0),
            "mae_served": _num(acc_row[3], 4),
            "mae_model": _num(acc_row[4], 4),
            "mae_prior": _num(acc_row[5], 4),
            "mae_naive": _num(acc_row[6], 4),
            "rmse_served": _num(acc_row[7], 4),
            "rmse_model": _num(acc_row[8], 4),
            "rmse_prior": _num(acc_row[9], 4),
            "rmse_naive": _num(acc_row[10], 4),
            "all_mae_served": _num(acc_row[11], 4),
            "all_mae_naive": _num(acc_row[12], 4),
            "all_rmse_served": _num(acc_row[13], 4),
            "all_rmse_naive": _num(acc_row[14], 4),
            "next_score_ts": _iso(acc_row[15]),
        }

        # 5. Hourly error (MAE & RMSE) + observed precipitation context (last 72 hours)
        he_rows = conn.execute(
            """
            with wx_hr as (
                select date_trunc('hour', snapshot_ts) as hr,
                       avg(coalesce(precip_mm, 0)) as obs_precip
                from weather_snapshots
                where snapshot_ts >= now() - interval '73 hours'
                group by 1
            )
            select
                date_trunc('hour', p.target_ts) as hr,
                count(*) as n_obs,
                avg(abs(p.served_pred - p.actual_bikes)),
                avg(abs(p.prior_pred - p.actual_bikes)),
                avg(abs(p.naive_pred - p.actual_bikes)),
                sqrt(avg(power(p.served_pred - p.actual_bikes, 2))),
                sqrt(avg(power(p.prior_pred - p.actual_bikes, 2))),
                sqrt(avg(power(p.naive_pred - p.actual_bikes, 2))),
                coalesce(w.obs_precip, 0),
                avg(p.precip_next_hr)
            from predictions p
            left join wx_hr w on w.hr = date_trunc('hour', p.target_ts)
            where p.actual_bikes is not null
              and not p.rebalance_flag
              and abs(extract(epoch from p.actual_ts - p.target_ts)) <= 480
              and p.target_ts >= now() - interval '72 hours'
            group by 1, w.obs_precip
            order by 1 asc
            """
        ).fetchall()
        hourly_errors = [
            {
                "t": _iso(r[0]),
                "n": int(r[1]),
                "served": _num(r[2], 3),
                "prior": _num(r[3], 3),
                "naive": _num(r[4], 3),
                "rmse_served": _num(r[5], 3),
                "rmse_prior": _num(r[6], 3),
                "rmse_naive": _num(r[7], 3),
                "precip": _num(r[8], 2),
                "precip_fcst": _num(r[9], 2),
            }
            for r in he_rows
        ]

        # 6. Legacy learning_curve table (kept empty/compatible for older snapshots)
        lc_rows = conn.execute(
            """
            select train_hours, n_train, mae_model, mae_prior, mae_naive
            from learning_curve
            where run_ts = (select max(run_ts) from learning_curve)
            order by train_hours asc
            """
        ).fetchall()
        learning_curve = [
            {
                "hours": _num(r[0], 2),
                "n": int(r[1]),
                "model": _num(r[2], 4),
                "prior": _num(r[3], 4),
                "naive": _num(r[4], 4),
            }
            for r in lc_rows
        ]

        # 7. Calibration history (up to 200 updates for >= 48h live pace chart)
        m_rows = conn.execute(
            """
            select version, trained_at, n_train, train_hours, coefs, coefs_raw,
                   intercept, alpha, active, served_engine,
                   holdout_mae, holdout_prior_mae, holdout_naive_mae, note
            from model_versions order by version desc limit 200
            """
        ).fetchall()
        models = []
        for r in m_rows:
            coefs = r[4] if isinstance(r[4], dict) else json.loads(r[4])
            pace = None
            pace_scores = None
            if isinstance(coefs, dict) and "pace" in coefs:
                pace = _num(coefs.get("pace"), 2)
                raw_ps = coefs.get("pace_scores")
                if isinstance(raw_ps, dict):
                    pace_scores = {str(k): _num(v, 4) for k, v in raw_ps.items()}
            elif r[7] is not None and 0.0 <= float(r[7]) <= 1.0:
                pace = _num(r[7], 2)
            models.append(
                {
                    "version": int(r[0]),
                    "trained_at": _iso(r[1]),
                    "n_train": int(r[2]),
                    "train_hours": _num(r[3], 2),
                    "pace": pace,
                    "pace_scores": pace_scores,
                    "active": bool(r[8]),
                    "served_engine": r[9] or ("pace" if r[8] else "naive"),
                    "holdout_mae": _num(r[10], 4),
                    "holdout_prior_mae": _num(r[11], 4),
                    "holdout_naive_mae": _num(r[12], 4),
                    "note": r[13],
                }
            )

        # 8. Recent pipeline runs
        run_rows = conn.execute(
            """
            select run_ts, trigger, n_stations, n_scored,
                   mae_model, mae_prior, mae_naive, served_version, served_engine, duration_s, note
            from pipeline_runs order by run_ts desc limit 30
            """
        ).fetchall()
        runs = [
            {
                "ts": _iso(r[0]),
                "trigger": r[1],
                "stations": int(r[2] or 0),
                "scored": int(r[3] or 0),
                "mae_served": _num(r[4], 3),
                "mae_prior": _num(r[5], 3),
                "mae_naive": _num(r[6], 3),
                "version": int(r[7]) if r[7] is not None else None,
                "served_engine": r[8] or ("pace" if r[7] is not None else "naive"),
                "duration_s": _num(r[9], 1),
                "note": r[10],
            }
            for r in run_rows
        ]

        # 9. System-wide & SkyTrain-hubs time series (last 72h)
        sys_snaps = conn.execute(
            """
            select sn.snapshot_ts,
                   avg(sn.bikes),
                   avg(sn.bikes) filter (where st.is_skytrain_hub)
            from station_snapshots sn
            join stations st on st.station_id = sn.station_id
            where sn.snapshot_ts >= now() - interval '72 hours'
            group by 1 order by 1 asc
            """
        ).fetchall()
        sys_preds = conn.execute(
            """
            select p.target_ts,
                   avg(p.actual_bikes),
                   avg(p.served_pred),
                   avg(p.naive_pred),
                   avg(p.actual_bikes) filter (where st.is_skytrain_hub),
                   avg(p.served_pred) filter (where st.is_skytrain_hub),
                   avg(p.naive_pred) filter (where st.is_skytrain_hub),
                   count(*) filter (where p.actual_bikes is not null)
            from predictions p
            join stations st on st.station_id = p.station_id
            where coalesce(p.rebalance_flag, false) = false
              and p.target_ts >= now() - interval '72 hours'
            group by 1 order by 1 asc
            """
        ).fetchall()

        # 10. Per-station drill-down series for all SkyTrain hubs + top 40 highest-turnover stations
        featured_ids = [
            r[0]
            for r in conn.execute(
                """
                with activity as (
                    select station_id, sum(avg_departures + avg_arrivals) as daily_trips
                    from historical_prior
                    where day_type = 'weekday'
                    group by station_id
                )
                select st.station_id
                from stations st
                left join activity a on a.station_id = st.station_id
                order by st.is_skytrain_hub desc, coalesce(a.daily_trips, 0) desc
                limit 85
                """
            ).fetchall()
        ]
        by_station = {}
        if featured_ids:
            st_snaps = conn.execute(
                """
                select station_id, snapshot_ts, bikes
                from station_snapshots
                where station_id = any(%s) and snapshot_ts >= now() - interval '72 hours'
                order by station_id, snapshot_ts asc
                """,
                (featured_ids,),
            ).fetchall()
            st_preds = conn.execute(
                """
                select station_id, target_ts, served_pred, naive_pred, actual_bikes
                from predictions
                where station_id = any(%s) and target_ts >= now() - interval '72 hours'
                order by station_id, target_ts asc
                """,
                (featured_ids,),
            ).fetchall()
            for sid in featured_ids:
                by_station[sid] = {"snaps": [], "preds": []}
            for sid, ts, bikes in st_snaps:
                by_station[sid]["snaps"].append([_iso(ts), int(bikes)])
            for sid, ts, sp, np_, act in st_preds:
                by_station[sid]["preds"].append(
                    [_iso(ts), _num(sp, 2), _num(np_, 1), int(act) if act is not None else None]
                )

    served_engine = (
        models[0]["served_engine"]
        if models
        else (runs[0]["served_engine"] if runs else "pace")
    )
    served_version = (
        models[0]["version"]
        if models
        else (runs[0]["version"] if runs else None)
    )
    served_pace = models[0]["pace"] if models else None
    rain_damped = bool(
        weather_latest and (weather_latest.get("precip_next_hr") or 0) >= 0.2
    )

    return {
        "meta": {
            "exported_at": _iso(datetime.now(timezone.utc)),
            "latest_snapshot_ts": _iso(latest_snap_ts),
            "weather": weather_latest,
            "served_engine": served_engine,
            "served_version": served_version,
            "served_pace": served_pace,
            "rain_damped": rain_damped,
            "default_station_id": featured_ids[0] if featured_ids else None,
            "n_stations": len(stations),
            "n_hubs": sum(1 for s in stations if s["hub"]),
            "n_skytrain": len(skytrain),
        },
        "skytrain": skytrain,
        "stations": stations,
        "accuracy": accuracy,
        "hourly_errors": hourly_errors,
        "learning_curve": learning_curve,
        "models": models,
        "runs": runs,
        "series": {
            "system": {
                "snaps": [[_iso(r[0]), _num(r[1], 2), _num(r[2], 2)] for r in sys_snaps],
                "preds": [
                    [
                        _iso(r[0]),
                        _num(r[1], 2),
                        _num(r[2], 2),
                        _num(r[3], 2),
                        _num(r[4], 2),
                        _num(r[5], 2),
                        _num(r[6], 2),
                        int(r[7]),
                    ]
                    for r in sys_preds
                ],
            },
            "by_station": by_station,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--publish", action="store_true", help="Upload snapshot JSON to Hugging Face Space")
    args = parser.parse_args()

    snap = build_snapshot()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(snap, separators=(",", ":")))
    size_kb = OUT_PATH.stat().st_size / 1024
    print(f"exported {OUT_PATH} ({size_kb:.1f} KB, {len(snap['stations'])} stations, {len(snap['series']['by_station'])} station series)")

    if args.publish:
        from huggingface_hub import HfApi

        api = HfApi(token=os.environ.get("HF_TOKEN"))
        api.upload_file(
            path_or_fileobj=str(OUT_PATH),
            path_in_repo="data/dashboard.json",
            repo_id=SPACE_REPO_ID,
            repo_type="space",
            commit_message=f"Refresh live forecast snapshot ({snap['meta']['exported_at']})",
        )
        print(f"published data/dashboard.json to https://huggingface.co/spaces/{SPACE_REPO_ID}")


if __name__ == "__main__":
    main()
