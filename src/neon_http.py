"""Read-only Neon PostgreSQL client over HTTPS (port 443).

Hugging Face Spaces restricts outbound connections to HTTP/HTTPS ports
(80, 443, 8080), which blocks direct Postgres TCP traffic on port 5432.
Neon's SQL-over-HTTPS endpoint lets the dashboard query the single Neon
database directly over port 443 using a least-privilege read-only role.
"""
from __future__ import annotations

import os
from urllib.parse import urlparse

import pandas as pd
import requests

# Postgres OIDs returned by Neon's HTTP SQL API
_INT_OIDS = {20, 21, 23}
_FLOAT_OIDS = {700, 701, 1700}
_BOOL_OIDS = {16}
_TS_OIDS = {1114, 1184}


def _load_dotenv() -> None:
    path = os.path.join(os.path.dirname(__file__), "..", ".env")
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                if "=" in line and not line.lstrip().startswith("#"):
                    k, v = line.strip().split("=", 1)
                    os.environ.setdefault(k, v.strip("'\""))


def _conn_url() -> str:
    _load_dotenv()
    url = os.environ.get("DASHBOARD_DATABASE_URL") or os.environ.get("DATABASE_URL")
    if not url:
        raise RuntimeError("Set DASHBOARD_DATABASE_URL (or DATABASE_URL) to connect to Neon.")
    return url


def _endpoint(url: str) -> str:
    host = urlparse(url).hostname
    if not host:
        raise ValueError("Invalid Postgres connection URL")
    return f"https://{host}/sql"


def _coerce(value, oid: int):
    if value is None:
        return None
    if oid in _INT_OIDS:
        return int(value)
    if oid in _FLOAT_OIDS:
        return float(value)
    if oid in _BOOL_OIDS:
        return value if isinstance(value, bool) else str(value).lower() in ("t", "true", "1")
    return value


def query_df(sql: str, params: list | None = None) -> pd.DataFrame:
    """Execute a read-only SQL query against Neon over HTTPS and return a DataFrame."""
    url = _conn_url()
    payload: dict = {"query": sql}
    if params:
        payload["params"] = params
    r = requests.post(
        _endpoint(url),
        headers={
            "Neon-Connection-String": url,
            "Content-Type": "application/json",
        },
        json=payload,
        timeout=25,
    )
    if not r.ok:
        raise RuntimeError(f"Neon SQL HTTP {r.status_code}: {r.text[:400]}")
    data = r.json()
    fields = data.get("fields", [])
    rows = data.get("rows", [])
    if not fields:
        return pd.DataFrame()
    col_oids = {f["name"]: f.get("dataTypeID", 25) for f in fields}
    cols = [f["name"] for f in fields]
    if not rows:
        return pd.DataFrame(columns=cols)
    parsed = [{k: _coerce(row.get(k), col_oids[k]) for k in cols} for row in rows]
    df = pd.DataFrame(parsed, columns=cols)
    for c, oid in col_oids.items():
        if oid in _TS_OIDS:
            df[c] = pd.to_datetime(df[c], utc=True, errors="coerce")
    return df
