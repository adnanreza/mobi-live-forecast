"""Data queries, operational recommendations, and Plotly charts for the dashboard."""
from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.neon_http import query_df

LOCAL_TZ = ZoneInfo("America/Vancouver")

WMO_LABELS = {
    0: "Clear sky",
    1: "Mainly clear",
    2: "Partly cloudy",
    3: "Overcast",
    45: "Fog",
    48: "Depositing rime fog",
    51: "Light drizzle",
    53: "Moderate drizzle",
    55: "Dense drizzle",
    61: "Light rain",
    63: "Moderate rain",
    65: "Heavy rain",
    71: "Light snow",
    80: "Rain showers",
    81: "Moderate showers",
    82: "Heavy showers",
}

COLOR_EMPTY = "#DC2626"     # red: predicted empty risk
COLOR_FULL = "#D97706"      # amber: predicted full risk
COLOR_OK = "#0D9488"        # teal: healthy
COLOR_SKYTRAIN = "#1E293B"  # dark slate: SkyTrain station
COLOR_MODEL = "#2563EB"     # blue: served / adaptive model
COLOR_PRIOR = "#7C3AED"     # purple: historical prior
COLOR_NAIVE = "#94A3B8"     # muted slate: naive persistence
COLOR_ACTUAL = "#0F172A"    # near-black: observed actuals


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def fmt_local(ts) -> str:
    if ts is None or pd.isna(ts):
        return "—"
    dt = pd.Timestamp(ts)
    if dt.tzinfo is None:
        dt = dt.tz_localize("UTC")
    return dt.tz_convert(LOCAL_TZ).strftime("%b %d, %I:%M %p %Z")


def fmt_short(ts) -> str:
    if ts is None or pd.isna(ts):
        return "—"
    dt = pd.Timestamp(ts)
    if dt.tzinfo is None:
        dt = dt.tz_localize("UTC")
    return dt.tz_convert(LOCAL_TZ).strftime("%b %d %H:%M")


def _empty_fig(title: str, subtitle: str) -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(
        text=f"<b>{title}</b><br><span style='color:#64748B;font-size:13px'>{subtitle}</span>",
        xref="paper",
        yref="paper",
        x=0.5,
        y=0.5,
        showarrow=False,
        align="center",
    )
    fig.update_layout(
        template="plotly_white",
        xaxis={"visible": False},
        yaxis={"visible": False},
        height=340,
        margin={"l": 20, "r": 20, "t": 30, "b": 20},
    )
    return fig


# ---------------------------------------------------------------- Data loading
def fetch_dashboard_bundle() -> dict:
    """Fetch all data needed for the dashboard in a handful of small HTTPS queries."""
    latest = query_df(
        """
        with last_snap as (select max(snapshot_ts) as ts from station_snapshots),
             last_pred as (select max(made_at) as ts from predictions)
        select
            st.station_id,
            st.name,
            st.lat,
            st.lon,
            st.local_area,
            st.nearest_skytrain,
            round(st.skytrain_dist_m::numeric, 0) as skytrain_dist_m,
            st.is_skytrain_hub,
            sn.snapshot_ts,
            sn.bikes,
            sn.ebikes,
            sn.docks,
            (sn.bikes + sn.docks) as capacity,
            sn.is_renting,
            sn.is_returning,
            p.made_at,
            p.target_ts,
            p.model_version,
            p.prior_net,
            p.trend_30,
            p.naive_pred,
            p.prior_pred,
            p.model_pred,
            p.served_pred
        from stations st
        join station_snapshots sn
          on sn.station_id = st.station_id
         and sn.snapshot_ts = (select ts from last_snap)
        left join predictions p
          on p.station_id = st.station_id
         and p.made_at = (select ts from last_pred)
        order by st.station_id
        """
    )

    skytrain = query_df(
        "select name, lat, lon, local_area from skytrain_stations order by name"
    )

    weather = query_df(
        """
        select snapshot_ts, temp_c, precip_mm, rain_mm, wind_kmh,
               weather_code, precip_next_hr, temp_next_hr
        from weather_snapshots
        order by snapshot_ts desc
        limit 400
        """
    )

    runs = query_df(
        """
        select run_ts, trigger, n_stations, n_scored,
               mae_model, mae_prior, mae_naive, served_version, duration_s
        from pipeline_runs
        order by run_ts desc
        limit 40
        """
    )

    models = query_df(
        """
        select version, trained_at, n_train, train_hours,
               coefs, intercept, active,
               holdout_mae, holdout_prior_mae, holdout_naive_mae, note
        from model_versions
        order by version desc
        limit 30
        """
    )

    learning = query_df(
        """
        select run_ts, train_hours, n_train, mae_model, mae_prior, mae_naive
        from learning_curve
        where run_ts = (select max(run_ts) from learning_curve)
        order by train_hours asc
        """
    )

    accuracy_summary = query_df(
        """
        with matched as (
            select *,
                   (actual_bikes is not null and abs(extract(epoch from actual_ts - target_ts)) <= 480) as valid_match
            from predictions
        )
        select
            count(*) filter (where valid_match) as total_scored,
            count(*) filter (where valid_match and not rebalance_flag) as clean_scored,
            count(*) filter (where valid_match and rebalance_flag) as rebalance_events,
            avg(abs(served_pred - actual_bikes)) filter (where valid_match and not rebalance_flag) as mae_served,
            avg(abs(model_pred - actual_bikes)) filter (where valid_match and not rebalance_flag) as mae_model,
            avg(abs(prior_pred - actual_bikes)) filter (where valid_match and not rebalance_flag) as mae_prior,
            avg(abs(naive_pred - actual_bikes)) filter (where valid_match and not rebalance_flag) as mae_naive,
            sqrt(avg(power(served_pred - actual_bikes, 2)) filter (where valid_match and not rebalance_flag)) as rmse_served,
            sqrt(avg(power(naive_pred - actual_bikes, 2)) filter (where valid_match and not rebalance_flag)) as rmse_naive,
            min(target_ts) filter (where actual_bikes is null and target_ts > now() - interval '20 minutes') as next_score_ts
        from matched
        """
    )

    hourly_errors = query_df(
        """
        with wx_hr as (
            select date_trunc('hour', snapshot_ts) as hr,
                   avg(coalesce(precip_mm, 0)) as obs_precip
            from weather_snapshots
            group by 1
        )
        select
            date_trunc('hour', p.target_ts) as hour_utc,
            count(*) as n_obs,
            avg(abs(p.served_pred - p.actual_bikes)) as mae_served,
            avg(abs(p.prior_pred - p.actual_bikes)) as mae_prior,
            avg(abs(p.naive_pred - p.actual_bikes)) as mae_naive,
            coalesce(w.obs_precip, 0) as avg_precip
        from predictions p
        left join wx_hr w on w.hr = date_trunc('hour', p.target_ts)
        where p.actual_bikes is not null
          and not p.rebalance_flag
          and abs(extract(epoch from p.actual_ts - p.target_ts)) <= 480
        group by 1, w.obs_precip
        order by 1 asc
        """
    )

    system_series = query_df(
        """
        select
            p.target_ts,
            avg(p.actual_bikes) as actual_all,
            avg(p.served_pred) as served_all,
            avg(p.naive_pred) as naive_all,
            avg(p.prior_pred) as prior_all,
            avg(p.actual_bikes) filter (where st.is_skytrain_hub) as actual_hubs,
            avg(p.served_pred) filter (where st.is_skytrain_hub) as served_hubs,
            avg(p.naive_pred) filter (where st.is_skytrain_hub) as naive_hubs,
            count(*) filter (where p.actual_bikes is not null) as n_actual
        from predictions p
        join stations st on st.station_id = p.station_id
        where coalesce(p.rebalance_flag, false) = false
        group by 1
        order by 1 asc
        """
    )

    # Also grab raw snapshot trend for the cold-start hour before any predictions are scored
    recent_snaps = query_df(
        """
        select
            sn.snapshot_ts,
            avg(sn.bikes) as bikes_all,
            avg(sn.bikes) filter (where st.is_skytrain_hub) as bikes_hubs
        from station_snapshots sn
        join stations st on st.station_id = sn.station_id
        group by 1
        order by 1 asc
        """
    )

    return {
        "fetched_at": datetime.now(timezone.utc),
        "latest": latest,
        "skytrain": skytrain,
        "weather": weather,
        "runs": runs,
        "models": models,
        "learning": learning,
        "accuracy_summary": accuracy_summary,
        "hourly_errors": hourly_errors,
        "system_series": system_series,
        "recent_snaps": recent_snaps,
    }


def fetch_station_series(station_id: str, hours: int | None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fetch observed snapshots and 60-min-ahead predictions for one station."""
    if hours:
        preds = query_df(
            """
            select made_at, target_ts, current_bikes, served_pred, prior_pred,
                   naive_pred, actual_bikes, rebalance_flag
            from predictions
            where station_id = $1
              and target_ts >= now() - ($2::text || ' hours')::interval
            order by target_ts asc
            """,
            [station_id, str(hours)],
        )
        snaps = query_df(
            """
            select snapshot_ts, bikes, docks
            from station_snapshots
            where station_id = $1
              and snapshot_ts >= now() - ($2::text || ' hours')::interval
            order by snapshot_ts asc
            """,
            [station_id, str(hours)],
        )
    else:
        preds = query_df(
            """
            select made_at, target_ts, current_bikes, served_pred, prior_pred,
                   naive_pred, actual_bikes, rebalance_flag
            from predictions
            where station_id = $1
            order by target_ts asc
            """,
            [station_id],
        )
        snaps = query_df(
            """
            select snapshot_ts, bikes, docks
            from station_snapshots
            where station_id = $1
            order by snapshot_ts asc
            """,
            [station_id],
        )
    return snaps, preds


# --------------------------------------------------------- Risk & dispatch logic
def classify_stations(latest: pd.DataFrame, threshold: int = 2) -> pd.DataFrame:
    df = latest.copy()
    if df.empty:
        return df
    df["capacity"] = df["capacity"].clip(lower=1)
    df["served_pred"] = df["served_pred"].fillna(df["bikes"]).clip(lower=0, upper=df["capacity"])
    df["pred_docks"] = (df["capacity"] - df["served_pred"]).clip(lower=0)
    df["expected_delta"] = df["served_pred"] - df["bikes"]
    df["fill_pct"] = (df["bikes"] / df["capacity"] * 100).round(0)

    def _status(row):
        if not row["is_renting"] and not row["is_returning"]:
            return "Offline"
        if row["served_pred"] <= threshold:
            return "Empty Risk"
        if row["pred_docks"] <= threshold:
            return "Full Risk"
        return "Healthy"

    df["risk_status"] = df.apply(_status, axis=1)

    def _suggested_move(row):
        target_bikes = round(row["capacity"] * 0.45)
        if row["risk_status"] == "Empty Risk":
            need = max(3, int(round(target_bikes - row["served_pred"])))
            return f"+{need} bikes"
        if row["risk_status"] == "Full Risk":
            clear = max(3, int(round(row["served_pred"] - row["capacity"] * 0.55)))
            return f"-{clear} bikes"
        return "No action"

    df["suggested_move"] = df.apply(_suggested_move, axis=1)

    # Priority score: SkyTrain hubs + severity
    def _priority(row):
        if row["risk_status"] == "Empty Risk":
            base = 100 - row["served_pred"] * 10
        elif row["risk_status"] == "Full Risk":
            base = 90 - row["pred_docks"] * 10
        else:
            return 0.0
        return base + (25.0 if row["is_skytrain_hub"] else 0.0) + max(0.0, abs(row["expected_delta"]) * 3.0)

    df["priority_score"] = df.apply(_priority, axis=1)
    return df


def build_recommendations_markdown(df: pd.DataFrame, full_df: pd.DataFrame, weather_df: pd.DataFrame, threshold: int) -> str:
    if df.empty:
        return "### Operational Recommendations\nNo stations match the current filter."

    empty_df = df[df["risk_status"] == "Empty Risk"].sort_values("priority_score", ascending=False)
    full_df_risk = df[df["risk_status"] == "Full Risk"].sort_values("priority_score", ascending=False)
    hub_risks = df[(df["risk_status"].isin(["Empty Risk", "Full Risk"])) & (df["is_skytrain_hub"])]

    # Source surplus stations from the entire network (any station >= 70% full with >= 6 bikes)
    surplus_pool = full_df[(full_df["bikes"] >= 6) & ((full_df["bikes"] / full_df["capacity"]) >= 0.70)]

    wx_note = ""
    if not weather_df.empty:
        w = weather_df.iloc[0]
        cond = WMO_LABELS.get(int(w["weather_code"]), "Mixed") if pd.notna(w["weather_code"]) else "—"
        p_next = float(w["precip_next_hr"] or 0.0)
        rain_impact = (
            "Expect softer ridership and slower dock turnover during rain."
            if p_next >= 0.5
            else "Dry/light conditions — expect normal commuter turnover."
        )
        wx_note = f"**Weather context:** {w['temp_c']:.1f}°C ({cond}), **{p_next:.1f} mm** forecast next hour. {rain_impact}"

    lines = [
        "### Live Problem Summary & Dispatch Action Plan (+60 min)",
        (
            f"Within the current view ({len(df)} stations), **{len(empty_df)} stations** are projected to drop to "
            f"**≤ {threshold} bikes** (empty risk) and **{len(full_df_risk)} stations** to **≤ {threshold} open docks** "
            f"(full risk) over the next 60 minutes — including **{len(hub_risks)} SkyTrain-connected hubs**."
        ),
        wx_note,
        "",
        "#### Top Recommended Van Moves",
    ]

    if empty_df.empty and full_df_risk.empty:
        lines.append("- **Network balanced in this view:** No stations are predicted to breach the risk threshold in the next hour. Keep vans staged near Downtown / Broadway SkyTrain corridors.")
        return "\n".join(lines)

    shown = 0
    for r in empty_df.head(4).itertuples():
        hub_tag = f" · *SkyTrain hub ({r.nearest_skytrain}, {int(r.skytrain_dist_m)}m)*" if r.is_skytrain_hub else ""
        # Find closest surplus station to pull bikes from
        donor_txt = ""
        if not surplus_pool.empty:
            dists = surplus_pool.apply(
                lambda s: _haversine_km(r.lat, r.lon, s["lat"], s["lon"]), axis=1
            )
            best_idx = dists.idxmin()
            donor = surplus_pool.loc[best_idx]
            donor_txt = f" ← pull from **{donor['name']}** ({int(donor['bikes'])}/{int(donor['capacity'])} bikes, {dists.loc[best_idx]:.1f} km away)"
        lines.append(
            f"- **ADD BIKES ({r.suggested_move}) → {r.name}** ({r.local_area}{hub_tag}): "
            f"now **{int(r.bikes)}/{int(r.capacity)}**, forecast **{r.served_pred:.1f}** in 60 min{donor_txt}."
        )
        shown += 1

    for r in full_df_risk.head(2).itertuples():
        hub_tag = f" · *SkyTrain hub ({r.nearest_skytrain}, {int(r.skytrain_dist_m)}m)*" if r.is_skytrain_hub else ""
        lines.append(
            f"- **CLEAR DOCKS ({r.suggested_move}) → {r.name}** ({r.local_area}{hub_tag}): "
            f"now **{int(r.bikes)}/{int(r.capacity)}** ({int(r.docks)} open docks), forecast **{r.served_pred:.1f}/{int(r.capacity)}** in 60 min."
        )
        shown += 1

    return "\n".join(lines)


def build_kpi_html(bundle: dict, classified: pd.DataFrame, threshold: int) -> str:
    latest = classified
    weather = bundle["weather"]
    acc = bundle["accuracy_summary"]
    models = bundle["models"]

    snap_ts = latest["snapshot_ts"].max() if not latest.empty else None
    age_min = (
        max(0, int((datetime.now(timezone.utc) - pd.Timestamp(snap_ts)).total_seconds() // 60))
        if snap_ts is not None and pd.notna(snap_ts)
        else None
    )
    fresh_txt = f"{fmt_local(snap_ts)}" if snap_ts is not None else "No data yet"
    age_txt = f"{age_min} min ago" if age_min is not None else "—"

    total_bikes = int(latest["bikes"].sum()) if not latest.empty else 0
    total_ebikes = int(latest["ebikes"].sum()) if not latest.empty else 0
    empty_risk = int((latest["risk_status"] == "Empty Risk").sum()) if not latest.empty else 0
    full_risk = int((latest["risk_status"] == "Full Risk").sum()) if not latest.empty else 0

    if not weather.empty:
        w = weather.iloc[0]
        cond = WMO_LABELS.get(int(w["weather_code"]), "—") if pd.notna(w["weather_code"]) else "—"
        wx_val = f"{w['temp_c']:.1f}°C · {cond}"
        wx_sub = f"Next hr rain: {float(w['precip_next_hr'] or 0):.1f} mm · Wind {float(w['wind_kmh'] or 0):.0f} km/h"
    else:
        wx_val, wx_sub = "—", "Waiting for weather"

    # Active forecast engine
    active_models = models[models["active"] == True] if not models.empty else pd.DataFrame()
    clean_scored = int(acc["clean_scored"].iloc[0] or 0) if not acc.empty else 0
    if not active_models.empty:
        v = int(active_models.iloc[0]["version"])
        eng_val = f"Adaptive Ridge v{v}"
        eng_sub = f"{clean_scored:,} scored live pairs · active"
    else:
        eng_val = "Historical Prior (Cold Start)"
        eng_sub = f"{clean_scored:,} scored pairs · Ridge activates once it beats prior"

    cards = [
        ("Last Live Refresh", fresh_txt, f"Auto-scheduled via GitHub Actions ({age_txt})", "#0F766E"),
        ("Vancouver Weather", wx_val, wx_sub, "#2563EB"),
        ("Bikes Available Now", f"{total_bikes:,} bikes", f"Includes {total_ebikes:,} e-bikes across {len(latest)} stations", "#0D9488"),
        (f"60-Min Risk (≤ {threshold})", f"{empty_risk} empty · {full_risk} full", "Stations projected to need rebalancing", "#DC2626" if (empty_risk + full_risk) > 0 else "#0D9488"),
        ("Active Forecast Model", eng_val, eng_sub, "#7C3AED"),
    ]

    items = []
    for label, value, sub, accent in cards:
        items.append(
            f"""
            <div style="flex:1;min-width:190px;background:#FFFFFF;border:1px solid #E2E8F0;
                        border-top:3px solid {accent};border-radius:10px;padding:12px 14px;
                        box-shadow:0 1px 2px rgba(15,23,42,0.04);">
                <div style="font-size:11px;font-weight:600;text-transform:uppercase;letter-spacing:0.04em;color:#64748B;">{label}</div>
                <div style="font-size:18px;font-weight:700;color:#0F172A;margin:4px 0 2px 0;line-height:1.25;">{value}</div>
                <div style="font-size:12px;color:#475569;line-height:1.3;">{sub}</div>
            </div>
            """
        )
    return f'<div style="display:flex;flex-wrap:wrap;gap:10px;margin:4px 0 8px 0;">{"".join(items)}</div>'


def build_accuracy_kpi_html(bundle: dict) -> str:
    acc = bundle["accuracy_summary"]
    models = bundle["models"]
    if acc.empty or int(acc["clean_scored"].iloc[0] or 0) == 0:
        next_ts = acc["next_score_ts"].iloc[0] if not acc.empty else None
        eta = fmt_local(next_ts) if next_ts is not None and pd.notna(next_ts) else "within 60 minutes"
        return (
            '<div style="background:#EFF6FF;border:1px solid #BFDBFE;border-radius:10px;padding:14px 16px;color:#1E3A8A;">'
            f'<b>Warming up (Cold Start):</b> Live predictions are already being logged every 10 minutes. '
            f'The first 60-minute-ahead predictions will be scored against real arrivals at <b>{eta}</b>. '
            f'Once enough scored pairs accumulate and the adaptive Ridge model beats the historical prior on an unseen 2-hour holdout, it automatically takes over.'
            '</div>'
        )

    r = acc.iloc[0]
    clean_n = int(r["clean_scored"] or 0)
    reb_n = int(r["rebalance_events"] or 0)
    mae_s = float(r["mae_served"])
    mae_p = float(r["mae_prior"])
    mae_n = float(r["mae_naive"])
    skill = (1.0 - mae_s / mae_n) * 100 if mae_n > 0 else 0.0
    n_versions = len(models)

    cards = [
        ("Served Forecast MAE", f"{mae_s:.3f} bikes", f"Over {clean_n:,} clean scored station-hours", COLOR_MODEL),
        ("Naive Baseline MAE", f"{mae_n:.3f} bikes", "Persistence ('same as now')", COLOR_NAIVE),
        ("Historical Prior MAE", f"{mae_p:.3f} bikes", "From 4 months of Mobi trip archives", COLOR_PRIOR),
        ("Skill Score vs. Naive", f"{skill:+.1f}%", "1 − MAE_served / MAE_naive (controls for rush hour)", "#059669" if skill >= 0 else "#D97706"),
        ("Rebalancing Events Flagged", f"{reb_n:,} jumps", "|Δ| ≥ 8 bikes/hr excluded from MAE (van moves)", "#475569"),
        ("Retrained Model Versions", f"{n_versions} versions", "Expanding-window Ridge gated on unseen holdout", "#0F766E"),
    ]
    items = []
    for label, value, sub, accent in cards:
        items.append(
            f"""
            <div style="flex:1;min-width:170px;background:#FFFFFF;border:1px solid #E2E8F0;
                        border-left:4px solid {accent};border-radius:8px;padding:10px 12px;">
                <div style="font-size:11px;font-weight:600;text-transform:uppercase;color:#64748B;">{label}</div>
                <div style="font-size:18px;font-weight:700;color:#0F172A;margin:3px 0;">{value}</div>
                <div style="font-size:11.5px;color:#475569;">{sub}</div>
            </div>
            """
        )
    return f'<div style="display:flex;flex-wrap:wrap;gap:10px;margin:4px 0 8px 0;">{"".join(items)}</div>'


# ---------------------------------------------------------------- Plotly charts
def make_map_figure(df: pd.DataFrame, skytrain: pd.DataFrame) -> go.Figure:
    if df.empty:
        return _empty_fig("No Stations in Filter", "Broaden the neighborhood or hub filter to inspect stations.")

    fig = go.Figure()

    # Overlay SkyTrain stations first (subtle background anchor)
    if not skytrain.empty:
        fig.add_trace(
            go.Scattermap(
                lat=skytrain["lat"],
                lon=skytrain["lon"],
                mode="markers",
                name="SkyTrain Station",
                marker={"size": 10, "color": COLOR_SKYTRAIN, "opacity": 0.75},
                text=skytrain["name"],
                hovertemplate="<b>SkyTrain: %{text}</b><extra></extra>",
            )
        )

    order = [
        ("Healthy", COLOR_OK, 9, 0.78),
        ("Full Risk", COLOR_FULL, 13, 0.92),
        ("Empty Risk", COLOR_EMPTY, 14, 0.95),
        ("Offline", "#94A3B8", 8, 0.55),
    ]
    for status, color, size, opacity in order:
        sub = df[df["risk_status"] == status]
        if sub.empty:
            continue
        custom = np.stack(
            [
                sub["name"].fillna(""),
                sub["local_area"].fillna(""),
                sub["nearest_skytrain"].fillna("—"),
                sub["skytrain_dist_m"].fillna(0).astype(int),
                sub["bikes"].astype(int),
                sub["ebikes"].astype(int),
                sub["capacity"].astype(int),
                sub["served_pred"].round(1),
                sub["suggested_move"],
            ],
            axis=-1,
        )
        fig.add_trace(
            go.Scattermap(
                lat=sub["lat"],
                lon=sub["lon"],
                mode="markers",
                name=f"{status} ({len(sub)})",
                marker={"size": size, "color": color, "opacity": opacity},
                customdata=custom,
                hovertemplate=(
                    "<b>%{customdata[0]}</b><br>"
                    "Neighborhood: %{customdata[1]}<br>"
                    "Nearest SkyTrain: %{customdata[2]} (%{customdata[3]}m)<br>"
                    "Now: %{customdata[4]} bikes (%{customdata[5]} e-bikes) / %{customdata[6]} cap<br>"
                    "Forecast (+60m): <b>%{customdata[7]} bikes</b><br>"
                    "Action: <b>%{customdata[8]}</b><extra></extra>"
                ),
            )
        )

    center_lat = float(df["lat"].mean())
    center_lon = float(df["lon"].mean())
    fig.update_layout(
        map={
            "style": "carto-positron",
            "center": {"lat": center_lat, "lon": center_lon},
            "zoom": 11.7,
        },
        height=490,
        margin={"l": 0, "r": 0, "t": 34, "b": 0},
        title={"text": "Vancouver Mobi Stations — Projected 60-Minute Risk & SkyTrain Hubs", "x": 0.01, "font": {"size": 14}},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.01, "xanchor": "right", "x": 1.0},
    )
    return fig


def make_neighborhood_chart(df: pd.DataFrame) -> go.Figure:
    if df.empty:
        return _empty_fig("Neighborhood Summary", "No stations selected.")

    g = (
        df.groupby("local_area", as_index=False)
        .agg(
            stations=("station_id", "count"),
            empty_risk=("risk_status", lambda s: int((s == "Empty Risk").sum())),
            full_risk=("risk_status", lambda s: int((s == "Full Risk").sum())),
            net_change=("expected_delta", "sum"),
        )
    )
    g["total_risk"] = g["empty_risk"] + g["full_risk"]
    g = g.sort_values(["total_risk", "stations"], ascending=[True, True]).tail(12)

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            y=g["local_area"],
            x=g["empty_risk"],
            name="Empty Risk (Need Bikes)",
            orientation="h",
            marker_color=COLOR_EMPTY,
        )
    )
    fig.add_trace(
        go.Bar(
            y=g["local_area"],
            x=g["full_risk"],
            name="Full Risk (Need Open Docks)",
            orientation="h",
            marker_color=COLOR_FULL,
        )
    )
    fig.update_layout(
        barmode="stack",
        template="plotly_white",
        height=380,
        title={"text": "Projected At-Risk Stations by Vancouver Neighborhood (+60m)", "font": {"size": 14}},
        xaxis_title="At-Risk Stations",
        yaxis_title="",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
        margin={"l": 10, "r": 20, "t": 55, "b": 35},
    )
    return fig


def make_dispatch_table(df: pd.DataFrame, at_risk_only: bool) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=["Status", "Action", "Station", "Neighborhood", "SkyTrain", "Now", "Forecast (+60m)", "Δ"])
    sub = df[df["risk_status"].isin(["Empty Risk", "Full Risk"])] if at_risk_only else df
    sub = sub.sort_values(["priority_score", "bikes"], ascending=[False, True]).head(50)
    out = pd.DataFrame(
        {
            "Status": sub["risk_status"],
            "Action": sub["suggested_move"],
            "Station": sub["station_id"] + " · " + sub["name"],
            "Neighborhood": sub["local_area"],
            "SkyTrain": sub.apply(
                lambda r: f"{r['nearest_skytrain']} ({int(r['skytrain_dist_m'])}m)"
                if r["is_skytrain_hub"] and pd.notna(r["skytrain_dist_m"])
                else "—",
                axis=1,
            ),
            "Now (Bikes/Cap)": sub["bikes"].astype(int).astype(str) + " / " + sub["capacity"].astype(int).astype(str),
            "Forecast (+60m)": sub["served_pred"].round(1),
            "Expected Δ": sub["expected_delta"].round(1),
        }
    )
    return out.reset_index(drop=True)


def make_pred_vs_actual_chart(
    bundle: dict,
    scope: str,
    hours: int | None,
) -> go.Figure:
    """Plot Predicted (+60m) vs Observed Actual bikes for system-wide, hubs, or one station."""
    fig = go.Figure()
    now_utc = datetime.now(timezone.utc)

    if scope in ("System Average (All 262 Stations)", "SkyTrain Hubs Average (44 Stations)"):
        is_hubs = scope.startswith("SkyTrain")
        ser = bundle["system_series"].copy()
        snaps = bundle["recent_snaps"].copy()
        if hours and not ser.empty:
            cutoff = pd.Timestamp(now_utc) - pd.Timedelta(hours=hours)
            ser = ser[ser["target_ts"] >= cutoff]
        if hours and not snaps.empty:
            cutoff = pd.Timestamp(now_utc) - pd.Timedelta(hours=hours)
            snaps = snaps[snaps["snapshot_ts"] >= cutoff]

        act_col = "actual_hubs" if is_hubs else "actual_all"
        srv_col = "served_hubs" if is_hubs else "served_all"
        nav_col = "naive_hubs" if is_hubs else "naive_all"
        snp_col = "bikes_hubs" if is_hubs else "bikes_all"

        if ser.empty and snaps.empty:
            return _empty_fig("Predicted vs. Actual", "Waiting for the first pipeline snapshots.")

        scored = ser[ser["n_actual"] > 0] if not ser.empty else pd.DataFrame()
        upcoming = ser[ser["n_actual"] == 0] if not ser.empty else pd.DataFrame()

        if not snaps.empty:
            t_obs = snaps["snapshot_ts"].dt.tz_convert(LOCAL_TZ)
            fig.add_trace(
                go.Scatter(
                    x=t_obs,
                    y=snaps[snp_col],
                    mode="lines+markers",
                    name="Actual Bikes (Observed)",
                    line={"color": COLOR_ACTUAL, "width": 2.5},
                    marker={"size": 5},
                )
            )
        if not scored.empty:
            t_sc = scored["target_ts"].dt.tz_convert(LOCAL_TZ)
            fig.add_trace(
                go.Scatter(
                    x=t_sc,
                    y=scored[srv_col],
                    mode="lines+markers",
                    name="Served Forecast (made 60m earlier)",
                    line={"color": COLOR_MODEL, "width": 2.5},
                    marker={"size": 6},
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=t_sc,
                    y=scored[nav_col],
                    mode="lines",
                    name="Naive Baseline ('same as 60m ago')",
                    line={"color": COLOR_NAIVE, "width": 1.6, "dash": "dot"},
                )
            )
        if not upcoming.empty:
            t_up = upcoming["target_ts"].dt.tz_convert(LOCAL_TZ)
            fig.add_trace(
                go.Scatter(
                    x=t_up,
                    y=upcoming[srv_col],
                    mode="markers+lines",
                    name="Upcoming Forecast (awaiting actual)",
                    line={"color": COLOR_MODEL, "width": 2, "dash": "dash"},
                    marker={"size": 7, "symbol": "diamond-open"},
                )
            )
        title = f"Predicted (+60m) vs. Actual Bikes — {scope}"
    else:
        station_id = scope.split(" · ", 1)[0].strip()
        snaps, preds = fetch_station_series(station_id, hours)
        if snaps.empty and preds.empty:
            return _empty_fig("Predicted vs. Actual", f"No data yet for {scope}.")

        if not snaps.empty:
            fig.add_trace(
                go.Scatter(
                    x=snaps["snapshot_ts"].dt.tz_convert(LOCAL_TZ),
                    y=snaps["bikes"],
                    mode="lines+markers",
                    name="Actual Bikes (Observed)",
                    line={"color": COLOR_ACTUAL, "width": 2.5},
                    marker={"size": 5},
                )
            )
        if not preds.empty:
            scored = preds[preds["actual_bikes"].notna()]
            upcoming = preds[preds["actual_bikes"].isna()]
            if not scored.empty:
                fig.add_trace(
                    go.Scatter(
                        x=scored["target_ts"].dt.tz_convert(LOCAL_TZ),
                        y=scored["served_pred"],
                        mode="lines+markers",
                        name="Served Forecast (made 60m earlier)",
                        line={"color": COLOR_MODEL, "width": 2.5},
                        marker={"size": 6},
                    )
                )
                fig.add_trace(
                    go.Scatter(
                        x=scored["target_ts"].dt.tz_convert(LOCAL_TZ),
                        y=scored["naive_pred"],
                        mode="lines",
                        name="Naive Baseline",
                        line={"color": COLOR_NAIVE, "width": 1.6, "dash": "dot"},
                    )
                )
            if not upcoming.empty:
                fig.add_trace(
                    go.Scatter(
                        x=upcoming["target_ts"].dt.tz_convert(LOCAL_TZ),
                        y=upcoming["served_pred"],
                        mode="markers+lines",
                        name="Upcoming Forecast (awaiting actual)",
                        line={"color": COLOR_MODEL, "width": 2, "dash": "dash"},
                        marker={"size": 7, "symbol": "diamond-open"},
                    )
                )
        title = f"Predicted (+60m) vs. Actual Bikes — {scope}"

    fig.update_layout(
        template="plotly_white",
        height=370,
        title={"text": title, "font": {"size": 14}},
        xaxis_title="Vancouver Local Time",
        yaxis_title="Bikes Available",
        hovermode="x unified",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
        margin={"l": 45, "r": 20, "t": 60, "b": 40},
    )
    return fig


def make_error_over_time_chart(bundle: dict, hours: int | None) -> go.Figure:
    he = bundle["hourly_errors"].copy()
    if he.empty:
        return _empty_fig(
            "Hourly Forecast Error & Weather Context",
            "Will populate automatically after the first 60-minute predictions are scored against actuals.",
        )

    if hours:
        cutoff = pd.Timestamp(datetime.now(timezone.utc)) - pd.Timedelta(hours=hours)
        he = he[he["hour_utc"] >= cutoff]
    if he.empty:
        return _empty_fig("Hourly Forecast Error", "No scored hours in the selected time window.")

    t_loc = he["hour_utc"].dt.tz_convert(LOCAL_TZ)
    fig = make_subplots(specs=[[{"secondary_y": True}]])

    fig.add_trace(
        go.Bar(
            x=t_loc,
            y=he["avg_precip"].fillna(0),
            name="Precipitation (mm/hr)",
            marker_color="rgba(147, 197, 253, 0.45)",
        ),
        secondary_y=True,
    )
    fig.add_trace(
        go.Scatter(
            x=t_loc,
            y=he["mae_naive"],
            mode="lines+markers",
            name="Naive Baseline MAE",
            line={"color": COLOR_NAIVE, "width": 2, "dash": "dot"},
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=t_loc,
            y=he["mae_prior"],
            mode="lines+markers",
            name="Historical Prior MAE",
            line={"color": COLOR_PRIOR, "width": 2},
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=t_loc,
            y=he["mae_served"],
            mode="lines+markers",
            name="Served Forecast MAE",
            line={"color": COLOR_MODEL, "width": 3},
        ),
        secondary_y=False,
    )

    fig.update_layout(
        template="plotly_white",
        height=360,
        title={"text": "Hourly MAE vs. Baselines (with Rainfall Context)", "font": {"size": 14}},
        hovermode="x unified",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
        margin={"l": 45, "r": 45, "t": 60, "b": 40},
    )
    fig.update_yaxes(title_text="Mean Absolute Error (bikes)", secondary_y=False)
    fig.update_yaxes(title_text="Rain (mm/hr)", secondary_y=True, showgrid=False, rangemode="tozero")
    return fig


def make_learning_curve_chart(bundle: dict) -> go.Figure:
    lc = bundle["learning"].copy()
    if lc.empty:
        return _empty_fig(
            "Self-Correction Learning Curve (Same Unseen 2-Hour Holdout)",
            "Appears once ≥ 3 hours of scored live predictions exist so we can compare training window sizes on an identical unseen holdout.",
        )

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=lc["train_hours"],
            y=lc["mae_model"],
            mode="lines+markers",
            name="Adaptive Ridge Model (Unseen Holdout MAE)",
            line={"color": COLOR_MODEL, "width": 3},
            marker={"size": 8},
            customdata=lc["n_train"],
            hovertemplate="Training window: %{x:.1f} hrs (%{customdata:,} obs)<br>Holdout MAE: <b>%{y:.4f} bikes</b><extra></extra>",
        )
    )
    prior_val = float(lc["mae_prior"].iloc[-1])
    naive_val = float(lc["mae_naive"].iloc[-1])
    fig.add_hline(
        y=prior_val,
        line_dash="dash",
        line_color=COLOR_PRIOR,
        annotation_text=f"Historical Prior ({prior_val:.3f})",
        annotation_position="top right",
    )
    fig.add_hline(
        y=naive_val,
        line_dash="dot",
        line_color=COLOR_NAIVE,
        annotation_text=f"Naive Baseline ({naive_val:.3f})",
        annotation_position="bottom right",
    )

    fig.update_layout(
        template="plotly_white",
        height=350,
        title={
            "text": "Controlled Learning Curve: More Live History → Lower Error on Same Unseen Window",
            "font": {"size": 14},
        },
        xaxis_title="Hours of Live Training Data Included",
        yaxis_title="MAE on Identical Unseen 2-Hour Holdout (bikes)",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
        margin={"l": 50, "r": 20, "t": 60, "b": 40},
    )
    return fig


def make_feature_weights_chart(bundle: dict) -> go.Figure:
    models = bundle["models"]
    if models.empty:
        return _empty_fig(
            "Learned Model Feature Weights",
            "The Ridge regression model will display its learned coefficients here after its first retrain (≥ 800 scored station-hours).",
        )

    latest = models.iloc[0]
    coefs = latest["coefs"]
    if isinstance(coefs, str):
        coefs = json.loads(coefs)
    s = pd.Series(coefs, dtype=float).sort_values()

    nice_names = {
        "prior_net": "Historical Prior Net Flow",
        "trend_30": "Recent 30-Min Trend",
        "trend_60": "Recent 60-Min Trend",
        "fill_ratio": "Current Dock Fill Ratio",
        "precip_next_hr": "Forecast Rain Next Hour",
        "temp_c": "Temperature (°C)",
        "is_hub": "SkyTrain Hub Flag",
        "station_bias": "Learned Station Residual Bias",
        "hour_sin": "Time-of-Day (sin)",
        "hour_cos": "Time-of-Day (cos)",
    }
    labels = [nice_names.get(k, k) for k in s.index]
    colors = [COLOR_MODEL if v >= 0 else COLOR_EMPTY for v in s.values]

    fig = go.Figure(
        go.Bar(
            x=s.values,
            y=labels,
            orientation="h",
            marker_color=colors,
            hovertemplate="%{y}: <b>%{x:+.4f}</b><extra></extra>",
        )
    )
    fig.update_layout(
        template="plotly_white",
        height=340,
        title={
            "text": f"Adaptive Ridge v{int(latest['version'])} Learned Weights (n = {int(latest['n_train']):,})",
            "font": {"size": 14},
        },
        xaxis_title="Weight on Predicted 60-Min Bike Change",
        yaxis_title="",
        margin={"l": 10, "r": 20, "t": 50, "b": 35},
    )
    return fig


def make_models_table(bundle: dict) -> pd.DataFrame:
    models = bundle["models"]
    if models.empty:
        return pd.DataFrame(columns=["Version", "Trained (Local)", "Train Rows", "Holdout MAE", "Prior MAE", "Naive MAE", "Active?", "Decision"])
    return pd.DataFrame(
        {
            "Version": models["version"].map(lambda v: f"v{int(v)}"),
            "Trained (Local)": models["trained_at"].map(fmt_short),
            "Train Rows": models["n_train"].astype(int),
            "Holdout MAE": models["holdout_mae"].map(lambda x: f"{x:.3f}" if pd.notna(x) else "—"),
            "Prior MAE": models["holdout_prior_mae"].map(lambda x: f"{x:.3f}" if pd.notna(x) else "—"),
            "Naive MAE": models["holdout_naive_mae"].map(lambda x: f"{x:.3f}" if pd.notna(x) else "—"),
            "Active?": models["active"].map(lambda a: "Active" if a else "Shadow"),
            "Decision": models["note"].fillna(""),
        }
    )


def make_runs_table(bundle: dict) -> pd.DataFrame:
    runs = bundle["runs"]
    if runs.empty:
        return pd.DataFrame(columns=["Run Time (Local)", "Trigger", "Stations", "Scored", "Served MAE", "Naive MAE", "Engine", "Duration (s)"])
    return pd.DataFrame(
        {
            "Run Time (Local)": runs["run_ts"].map(fmt_short),
            "Trigger": runs["trigger"].fillna(""),
            "Stations": runs["n_stations"].fillna(0).astype(int),
            "Scored": runs["n_scored"].fillna(0).astype(int),
            "Served MAE": runs["mae_model"].map(lambda x: f"{x:.3f}" if pd.notna(x) else "—"),
            "Naive MAE": runs["mae_naive"].map(lambda x: f"{x:.3f}" if pd.notna(x) else "—"),
            "Engine": runs["served_version"].map(lambda v: f"Ridge v{int(v)}" if pd.notna(v) else "Prior"),
            "Duration (s)": runs["duration_s"].map(lambda x: f"{x:.1f}s" if pd.notna(x) else "—"),
        }
    )
