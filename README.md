---
title: Mobi Vancouver Live Forecast
emoji: 🚲
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 6.33.0
python_version: 3.12
app_file: app.py
pinned: false
short_description: Live Mobi Vancouver bike-share rebalancing forecast
---

# Mobi Vancouver — Live Rebalancing & Demand Forecast

A live, self-correcting operational forecasting dashboard for Vancouver's **Mobi by Rogers** bike-share network. Built as a teaching portfolio project demonstrating end-to-end data integration, scheduled pipelines, transparent plain-arithmetic forecast calibration, and interactive decision support.

- **Live Public Dashboard (Hugging Face Spaces):** https://huggingface.co/spaces/adnanreza/mobi-live-forecast
- **Source Code & Scheduled Pipeline (GitHub):** https://github.com/adnanreza/mobi-live-forecast
- **Related Historical Analysis:** [Mobi Transit Explorer](https://mobi-transit-explorer.adnanreza.com/)

---

## Target Audience & Decisions Supported

- **Primary audience:** Mobi bike-share operations dispatchers deciding **which stations need bikes added or cleared over the next 60 minutes**, prioritizing high-turnover **SkyTrain-connected hubs** and accounting for live Vancouver weather.
- **Secondary audience:** City of Vancouver mobility & transit-bike planners monitoring recurring neighborhood imbalances.

---

## Four Data Sources in One Database (Neon PostgreSQL)

| # | Data Source | Cadence | Role in the Pipeline |
|---|---|---|---|
| 1 | **Mobi by Rogers GBFS v2.3** (`station_information.json`, `station_status.json`) | Live (every 15 min via GitHub Actions) | Real-time bikes, e-bikes, open docks, and station status across 262 stations |
| 2 | **Open-Meteo Weather API** | Live + next-hour forecast | Vancouver temperature, wind, current precipitation, and next-hour rain forecast |
| 3 | **City of Vancouver Open Data** (`local-area-boundary`, `rapid-transit-stations`) | Static GIS reference | Spatial join tagging every Mobi station with its Vancouver neighborhood and distance to the nearest SkyTrain station (hubs ≤ 350 m) |
| 4 | **Mobi Historical Trip Archive** (`mobibikes.ca/en/system-data`) | Historical prior (4 months of trip logs) | Per-station, per-hour weekday/weekend net flow prior so forecasts are useful from minute one |

---

## How Self-Correction & Evaluation Work

Every 15 minutes, [`.github/workflows/refresh.yml`](.github/workflows/refresh.yml) executes [`src/pipeline.py`](src/pipeline.py):

1. **Ingest:** Fetches live Mobi station status and Vancouver weather into Neon PostgreSQL.
2. **Score:** Matches 60-minute-ahead predictions against the nearest actual snapshot (±8 min tolerance). Sudden jumps of `|Δ| ≥ 8 bikes/hr` are flagged as rebalancing van events and separated from rider-demand error (while still disclosed alongside all rows).
3. **Calibrate Live Pace (Zero ML):** Every 15 minutes, scores five simple ridership pace multipliers (`0%`, `25%`, `50%`, `75%`, `100%`) against the last 4 hours of real observed outcomes (with a `0.5×` rain factor whenever next-hour rainfall is `≥ 0.2 mm`) and locks in the setting with the smallest average miss:
   $$\text{forecast} = \text{round}\big(\text{current bikes} + \text{pace} \times \text{rain factor} \times \text{typical hourly flow}\big)$$
4. **Honest Baselines:** Every forecast is tracked alongside `"same as now"` (0% pace) and 100% historical flow on both average miss (MAE) and large-miss error (RMSE).
5. **Serve:** Each scheduled run exports a compact JSON snapshot from Neon directly to the free **Hugging Face Static Space** ([`space/index.html`](space/index.html)), which auto-refreshes every 60 seconds with zero cold-start sleep. A full **Gradio** equivalent ([`app.py`](app.py)) is also included in the repository and queries Neon directly over HTTPS (port 443) using a dedicated read-only Postgres role (`dashboard_reader`).

---

## Running Locally

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt -r requirements-pipeline.txt

# Set DATABASE_URL (read-write for pipeline) and DASHBOARD_DATABASE_URL (read-only for dashboard) in .env
python src/seed_static.py     # Load City of Vancouver GIS + Mobi stations
python src/pipeline.py        # Run one ingest -> score -> calibrate -> predict cycle
python app.py                 # Launch the Gradio dashboard locally
```
