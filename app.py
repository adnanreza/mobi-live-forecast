"""Mobi Vancouver — Live Rebalancing & Demand Forecast (Gradio Dashboard).

Public dashboard deployed to Hugging Face Spaces. Reads live snapshots,
weather, forecasts, and model evaluation history directly from one Neon
PostgreSQL database over HTTPS using a read-only database role.
"""
from __future__ import annotations

import gradio as gr
import pandas as pd

from src.dashboard_data import (
    build_accuracy_kpi_html,
    build_kpi_html,
    build_recommendations_markdown,
    classify_stations,
    fetch_dashboard_bundle,
    make_dispatch_table,
    make_error_over_time_chart,
    make_feature_weights_chart,
    make_learning_curve_chart,
    make_map_figure,
    make_models_table,
    make_neighborhood_chart,
    make_pred_vs_actual_chart,
    make_runs_table,
)

TIME_WINDOWS = {
    "Last 6 Hours": 6,
    "Last 24 Hours": 24,
    "Last 48 Hours": 48,
    "All Collected Data": None,
}

ARCHITECTURE_MD = """
### System Architecture & Four Unified Data Sources

All four external sources are ingested into **one PostgreSQL database (Neon)** so operational views, historical priors, and live prediction-error tracking stay consistent:

| # | Source | Type & Cadence | What It Contributes |
|---|---|---|---|
| **1** | **Mobi by Rogers GBFS v2.3** | Live API (~every 10 min via GitHub Actions) | Real-time bikes, e-bikes, open docks, and renting/returning flags across 262 stations |
| **2** | **Open-Meteo Forecast API** | Live + next-hour forecast API | Vancouver temperature, wind, current rain, and next-hour precipitation (`precip_next_hr`) |
| **3** | **City of Vancouver Open Data** | Static public GIS datasets (`local-area-boundary`, `rapid-transit-stations`) | Spatial join tagging every Mobi station with its Vancouver neighborhood and SkyTrain hub status (≤ 350 m) |
| **4** | **Mobi Historical Trip Archive** | Public monthly CSV archive (`mobibikes.ca/en/system-data`) | Per-station, per-hour weekday/weekend net arrival prior — gives an informed forecast even during cold start |

---

### How the Self-Correcting Forecast Loop Works

1. **Scheduled Refresh (GitHub Actions):** Runs every ~10 minutes (offset from `:00`/`:30` to avoid cron congestion), plus on-demand `workflow_dispatch`.
2. **Timestamp-Matched Scoring:** Matches 60-minute-ahead forecasts to the nearest actual snapshot (±10 min window), so delayed or skipped cron ticks never corrupt accuracy metrics.
3. **Honest Baseline & Gating:** Every forecast is scored alongside a **naive persistence baseline** (*"same as now"*) and the **historical prior**. The adaptive **Ridge regression** model retrains on an expanding window of live data and **only activates once it beats the prior on an unseen 2-hour holdout**.
4. **Controlled Learning Curve:** Because raw MAE rises during rush hour and drops overnight, we evaluate multiple training-window sizes on the **same unseen 2-hour holdout** — isolating true learning from time-of-day activity.
5. **Rebalancing Outlier Flagging:** Sudden jumps of `|Δ| ≥ 8 bikes/hr` indicate Mobi rebalancing vans rather than rider demand; they are flagged and excluded from rider-demand MAE (and counted transparently).
6. **Least-Privilege Live Serving:** This Hugging Face Space queries Neon over **HTTPS (port 443)** using a dedicated **read-only Postgres role** (`dashboard_reader`).
"""

CUSTOM_CSS = """
.gradio-container { max-width: 1320px !important; margin: 0 auto !important; }
.header-banner {
    background: linear-gradient(135deg, #0F172A 0%, #1E3A5F 100%);
    color: #F8FAFC;
    padding: 18px 22px;
    border-radius: 12px;
    margin-bottom: 10px;
}
.header-banner h1 { margin: 0 0 6px 0; font-size: 24px; color: #FFFFFF !important; }
.header-banner p { margin: 0; font-size: 14px; color: #CBD5E1 !important; line-height: 1.45; }
"""


def _filter_stations(classified: pd.DataFrame, neighborhood: str, hub_scope: str) -> pd.DataFrame:
    df = classified
    if df.empty:
        return df
    if neighborhood and neighborhood != "All Neighborhoods":
        df = df[df["local_area"] == neighborhood]
    if hub_scope == "SkyTrain Hubs Only (≤ 350m)":
        df = df[df["is_skytrain_hub"] == True]
    elif hub_scope == "Non-Hub Stations":
        df = df[df["is_skytrain_hub"] == False]
    return df


def _render_ops(bundle: dict, neighborhood: str, hub_scope: str, threshold: int, at_risk_only: bool):
    classified = classify_stations(bundle["latest"], threshold=int(threshold))
    filtered = _filter_stations(classified, neighborhood, hub_scope)
    kpi_html = build_kpi_html(bundle, classified, int(threshold))
    recs_md = build_recommendations_markdown(filtered, classified, bundle["weather"], int(threshold))
    map_fig = make_map_figure(filtered, bundle["skytrain"])
    nb_fig = make_neighborhood_chart(filtered)
    table = make_dispatch_table(filtered, at_risk_only)
    return kpi_html, recs_md, map_fig, table, nb_fig


def _render_accuracy(bundle: dict, station_scope: str, window_label: str):
    hours = TIME_WINDOWS.get(window_label)
    acc_kpi = build_accuracy_kpi_html(bundle)
    pva_fig = make_pred_vs_actual_chart(bundle, station_scope, hours)
    err_fig = make_error_over_time_chart(bundle, hours)
    lc_fig = make_learning_curve_chart(bundle)
    wt_fig = make_feature_weights_chart(bundle)
    m_tbl = make_models_table(bundle)
    return acc_kpi, pva_fig, err_fig, lc_fig, wt_fig, m_tbl


def refresh_all(neighborhood: str, hub_scope: str, threshold: int, at_risk_only: bool, station_scope: str, window_label: str):
    bundle = fetch_dashboard_bundle()
    latest = bundle["latest"]

    nb_choices = ["All Neighborhoods"] + (
        sorted(latest["local_area"].dropna().unique().tolist()) if not latest.empty else []
    )
    if neighborhood not in nb_choices:
        neighborhood = "All Neighborhoods"

    st_choices = [
        "System Average (All 262 Stations)",
        "SkyTrain Hubs Average (44 Stations)",
    ]
    if not latest.empty:
        # Put SkyTrain hubs first in the station picker for easy demo navigation
        ordered = latest.sort_values(["is_skytrain_hub", "bikes"], ascending=[False, False])
        st_choices += (ordered["station_id"] + " · " + ordered["name"]).tolist()
    if station_scope not in st_choices:
        station_scope = st_choices[0]

    kpi_html, recs_md, map_fig, table, nb_fig = _render_ops(
        bundle, neighborhood, hub_scope, threshold, at_risk_only
    )
    acc_kpi, pva_fig, err_fig, lc_fig, wt_fig, m_tbl = _render_accuracy(
        bundle, station_scope, window_label
    )
    runs_tbl = make_runs_table(bundle)

    return (
        bundle,
        gr.update(choices=nb_choices, value=neighborhood),
        gr.update(choices=st_choices, value=station_scope),
        kpi_html,
        recs_md,
        map_fig,
        table,
        nb_fig,
        acc_kpi,
        pva_fig,
        err_fig,
        lc_fig,
        wt_fig,
        m_tbl,
        runs_tbl,
    )


def update_ops_only(bundle: dict | None, neighborhood: str, hub_scope: str, threshold: int, at_risk_only: bool):
    if not bundle:
        bundle = fetch_dashboard_bundle()
    return _render_ops(bundle, neighborhood, hub_scope, threshold, at_risk_only)


def update_accuracy_only(bundle: dict | None, station_scope: str, window_label: str):
    if not bundle:
        bundle = fetch_dashboard_bundle()
    return _render_accuracy(bundle, station_scope, window_label)


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="Mobi Vancouver — Live Rebalancing & Demand Forecast") as demo:
        state = gr.State(value=None)

        gr.HTML(
            """
            <div class="header-banner">
                <h1>Mobi Vancouver — Live Rebalancing &amp; Demand Forecast</h1>
                <p>
                    <b>Target Audience:</b> Mobi bike-share operations dispatchers &amp; City of Vancouver transit-bike planners.<br>
                    <b>Decision Supported:</b> Which stations — especially SkyTrain hubs — will run empty or full over the next 60 minutes,
                    and where to dispatch rebalancing vans as live ridership and Vancouver weather evolve.
                </p>
            </div>
            """
        )

        kpi_strip = gr.HTML()

        with gr.Tabs():
            # ------------------------------------------------ Tab 1: Operations
            with gr.Tab("1. Live Operations & Action Plan"):
                with gr.Row():
                    neighborhood_dd = gr.Dropdown(
                        choices=["All Neighborhoods"],
                        value="All Neighborhoods",
                        label="Vancouver Neighborhood",
                        scale=2,
                    )
                    hub_scope_dd = gr.Dropdown(
                        choices=[
                            "All Stations",
                            "SkyTrain Hubs Only (≤ 350m)",
                            "Non-Hub Stations",
                        ],
                        value="All Stations",
                        label="Transit Proximity",
                        scale=2,
                    )
                    threshold_sl = gr.Slider(
                        minimum=1,
                        maximum=5,
                        step=1,
                        value=2,
                        label="Empty / Full Risk Threshold (≤ bikes or docks)",
                        scale=2,
                    )
                    at_risk_cb = gr.Checkbox(
                        value=True,
                        label="Table: At-Risk Only",
                        scale=1,
                    )
                    refresh_btn = gr.Button("Refresh Live Data", variant="primary", scale=1)

                recs_md = gr.Markdown()

                with gr.Row():
                    map_plot = gr.Plot(label="Live Vancouver Station Risk Map", scale=3)
                    nb_plot = gr.Plot(label="Neighborhood Risk Breakdown", scale=2)

                dispatch_table = gr.Dataframe(
                    label="Prioritized Rebalancing Dispatch Queue (Next 60 Minutes)",
                    interactive=False,
                    wrap=True,
                    show_search="search",
                )

            # ------------------------------------------------ Tab 2: Accuracy
            with gr.Tab("2. Prediction Accuracy & Self-Correction"):
                acc_kpi_strip = gr.HTML()

                with gr.Row():
                    station_dd = gr.Dropdown(
                        choices=[
                            "System Average (All 262 Stations)",
                            "SkyTrain Hubs Average (44 Stations)",
                        ],
                        value="System Average (All 262 Stations)",
                        label="Inspect Predicted vs. Actual For",
                        scale=3,
                    )
                    window_dd = gr.Dropdown(
                        choices=list(TIME_WINDOWS.keys()),
                        value="Last 24 Hours",
                        label="Time Window",
                        scale=1,
                    )

                pva_plot = gr.Plot(label="Predicted (+60m) vs. Actual Bikes")

                with gr.Row():
                    err_plot = gr.Plot(label="Hourly MAE vs. Baselines + Weather")
                    lc_plot = gr.Plot(label="Self-Correction Learning Curve")

                with gr.Row():
                    weights_plot = gr.Plot(label="Learned Feature Weights", scale=1)
                    models_table = gr.Dataframe(
                        label="Model Retrain & Holdout Gating Log",
                        interactive=False,
                        scale=1,
                    )

            # ------------------------------------------------ Tab 3: Sources
            with gr.Tab("3. Data Sources & Live Pipeline"):
                gr.Markdown(ARCHITECTURE_MD)
                runs_table = gr.Dataframe(
                    label="Recent Scheduled Pipeline Runs (GitHub Actions → Neon Postgres)",
                    interactive=False,
                )

        # Auto-refresh every 2 minutes so live GitHub Actions updates appear automatically
        timer = gr.Timer(value=120)

        all_inputs = [neighborhood_dd, hub_scope_dd, threshold_sl, at_risk_cb, station_dd, window_dd]
        all_outputs = [
            state,
            neighborhood_dd,
            station_dd,
            kpi_strip,
            recs_md,
            map_plot,
            dispatch_table,
            nb_plot,
            acc_kpi_strip,
            pva_plot,
            err_plot,
            lc_plot,
            weights_plot,
            models_table,
            runs_table,
        ]

        demo.load(refresh_all, inputs=all_inputs, outputs=all_outputs)
        refresh_btn.click(refresh_all, inputs=all_inputs, outputs=all_outputs)
        timer.tick(refresh_all, inputs=all_inputs, outputs=all_outputs)

        ops_inputs = [state, neighborhood_dd, hub_scope_dd, threshold_sl, at_risk_cb]
        ops_outputs = [kpi_strip, recs_md, map_plot, dispatch_table, nb_plot]
        for ctrl in (neighborhood_dd, hub_scope_dd, threshold_sl, at_risk_cb):
            ctrl.change(update_ops_only, inputs=ops_inputs, outputs=ops_outputs)

        acc_inputs = [state, station_dd, window_dd]
        acc_outputs = [acc_kpi_strip, pva_plot, err_plot, lc_plot, weights_plot, models_table]
        for ctrl in (station_dd, window_dd):
            ctrl.change(update_accuracy_only, inputs=acc_inputs, outputs=acc_outputs)

    return demo


demo = build_demo()

if __name__ == "__main__":
    demo.launch(theme=gr.themes.Soft(primary_hue="teal", neutral_hue="slate"), css=CUSTOM_CSS)
