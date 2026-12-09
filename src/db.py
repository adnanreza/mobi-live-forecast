"""Database helpers: one Neon Postgres database holds every source."""
from __future__ import annotations

import os
from contextlib import contextmanager

import psycopg

SCHEMA = """
create table if not exists local_areas (
    name text primary key,
    geojson jsonb not null
);

create table if not exists skytrain_stations (
    name text primary key,
    lat double precision not null,
    lon double precision not null,
    local_area text
);

create table if not exists stations (
    station_id text primary key,
    name text not null,
    lat double precision not null,
    lon double precision not null,
    capacity int not null,
    local_area text,
    nearest_skytrain text,
    skytrain_dist_m double precision,
    is_skytrain_hub boolean not null default false,
    updated_at timestamptz not null default now()
);

-- Historical prior learned from Mobi trip archive (mobibikes.ca/en/system-data)
create table if not exists historical_prior (
    station_id text not null,
    day_type text not null,          -- weekday | weekend
    hour int not null,               -- local hour 0-23
    avg_departures real not null,
    avg_arrivals real not null,
    avg_net real not null,           -- arrivals - departures per hour
    n_days int not null,
    primary key (station_id, day_type, hour)
);

create table if not exists station_snapshots (
    snapshot_ts timestamptz not null,
    station_id text not null,
    bikes int not null,
    ebikes int not null,
    docks int not null,
    is_renting boolean not null,
    is_returning boolean not null,
    last_reported timestamptz,
    primary key (snapshot_ts, station_id)
);
create index if not exists station_snapshots_station_ts on station_snapshots (station_id, snapshot_ts);

create table if not exists weather_snapshots (
    snapshot_ts timestamptz primary key,
    temp_c real,
    precip_mm real,
    rain_mm real,
    wind_kmh real,
    weather_code int,
    precip_next_hr real,
    temp_next_hr real
);

create table if not exists model_versions (
    version serial primary key,
    trained_at timestamptz not null,
    n_train int not null,
    train_hours real not null,
    features jsonb not null,
    coefs jsonb not null,
    intercept real not null,
    active boolean not null,         -- true when Ridge is selected to serve forecasts
    holdout_mae real,
    holdout_prior_mae real,
    holdout_naive_mae real,
    note text,
    alpha real,
    coefs_raw jsonb,
    served_engine text
);
alter table model_versions add column if not exists alpha real;
alter table model_versions add column if not exists coefs_raw jsonb;
alter table model_versions add column if not exists served_engine text;

create table if not exists predictions (
    made_at timestamptz not null,
    station_id text not null,
    target_ts timestamptz not null,
    model_version int,               -- null = served by the historical prior or naive fallback
    capacity int not null,
    current_bikes int not null,
    -- features (stored so the model can retrain on exactly what it saw)
    prior_net real not null,
    trend_30 real not null,
    trend_60 real not null,
    fill_ratio real not null,
    precip_next_hr real not null,
    temp_c real not null,
    is_hub int not null,
    station_bias real not null,
    hour_sin real not null,
    hour_cos real not null,
    -- the three competing forecasts for bikes at target_ts
    naive_pred real not null,
    prior_pred real not null,
    model_pred real not null,
    served_pred real not null,
    -- filled in when the actual arrives
    actual_bikes int,
    actual_ts timestamptz,
    rebalance_flag boolean,
    scored_at timestamptz,
    primary key (made_at, station_id)
);
alter table predictions add column if not exists scored_at timestamptz;
create index if not exists predictions_target on predictions (target_ts);
create index if not exists predictions_unscored on predictions (made_at) where actual_bikes is null;
create index if not exists predictions_scored_at on predictions (scored_at) where scored_at is not null;

create table if not exists learning_curve (
    run_ts timestamptz not null,
    train_hours real not null,
    n_train int not null,
    mae_model real not null,
    mae_prior real not null,
    mae_naive real not null,
    primary key (run_ts, train_hours)
);

create table if not exists pipeline_runs (
    run_ts timestamptz primary key,
    trigger text,
    n_stations int,
    n_scored int,
    mae_model real,
    mae_prior real,
    mae_naive real,
    served_version int,
    duration_s real,
    note text,
    served_engine text
);
alter table pipeline_runs add column if not exists served_engine text;
"""


def _load_dotenv() -> None:
    path = os.path.join(os.path.dirname(__file__), "..", ".env")
    if os.path.exists(path):
        for line in open(path):
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.strip().split("=", 1)
                os.environ.setdefault(k, v.strip("'\""))


def database_url() -> str:
    _load_dotenv()
    url = os.environ.get("DATABASE_URL")
    if not url:
        raise SystemExit("DATABASE_URL is not set")
    return url


@contextmanager
def connect():
    with psycopg.connect(database_url(), connect_timeout=30) as conn:
        yield conn


def init_schema() -> None:
    with connect() as conn:
        conn.execute(SCHEMA)
        conn.commit()


if __name__ == "__main__":
    init_schema()
    print("schema ready")
