from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, List

import pandas as pd
from dotenv import load_dotenv
import ast

load_dotenv()

# Paths (match extractor defaults)
RAW_DIR = Path(os.getenv("RAW_DIR", Path(__file__).resolve().parents[0] / "data" / "raw"))
STAGED_DIR = Path(os.getenv("STAGED_DIR", Path(__file__).resolve().parents[0] / "data" / "staged"))
STAGED_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_FILE = STAGED_DIR / "air_quality_transformed.csv"

# Expected pollutant keys (as returned by open-meteo air-quality hourly)
POLLUTANT_COLS = [
    "pm10",
    "pm2_5",
    "carbon_monoxide",
    "nitrogen_dioxide",
    "sulphur_dioxide",
    "ozone",
    "uv_index",
]


def _safe_load(file_path: Path) -> Dict:
    """
    Try to load JSON. If file is textual fallback (repr), try ast.literal_eval.
    Return dict on success, or raise.
    """
    with open(file_path, "r", encoding="utf-8") as f:
        text = f.read()
    try:
        return json.loads(text)
    except Exception:
        # Try literal_eval (for repr(payload) fallbacks)
        try:
            return ast.literal_eval(text)
        except Exception as e:
            raise ValueError(f"Unable to parse {file_path}: {e}") from e


def _extract_hourly_rows(payload: Dict, city_name: str) -> pd.DataFrame:
    """
    Given a parsed payload from the API, extract hourly arrays into a DataFrame.
    If payload doesn't contain 'hourly' or time, raise ValueError.
    """
    if not isinstance(payload, dict):
        raise ValueError("Payload is not a dict")

    hourly = payload.get("hourly")
    if not hourly or not isinstance(hourly, dict):
        raise ValueError("Payload missing 'hourly' dict")

    time_series = hourly.get("time")
    if not time_series:
        raise ValueError("Hourly payload missing 'time' array")

    # Build dict for DataFrame; if pollutant missing, fill with None
    data: Dict[str, List] = {"time": time_series}
    for col in POLLUTANT_COLS:
        # API uses 'pm2_5' key name already; we expect exactly these keys
        data[col] = hourly.get(col, [None] * len(time_series))

    df = pd.DataFrame(data)
    df["city"] = city_name
    return df


def _compute_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert types, compute AQI category from pm2_5, severity score, risk class, hour.
    """
    # Convert time to datetime (UTC assumed)
    df["time"] = pd.to_datetime(df["time"], errors="coerce", utc=True)

    # Convert pollutant columns to numeric
    for col in POLLUTANT_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Remove records where all pollutant readings are missing
    df = df.dropna(axis=0, how="all", subset=POLLUTANT_COLS)

    # AQI category based on PM2.5 (pm2_5)
    def aqi_cat(pm25):
        if pd.isna(pm25):
            return None
        try:
            pm = float(pm25)
        except Exception:
            return None
        if 0 <= pm <= 50:
            return "Good"
        if 51 <= pm <= 100:
            return "Moderate"
        if 101 <= pm <= 200:
            return "Unhealthy"
        if 201 <= pm <= 300:
            return "Very Unhealthy"
        if pm > 300:
            return "Hazardous"
        return None

    df["AQI_PM2_5"] = df["pm2_5"].apply(aqi_cat)

    # Pollution Severity Score:
    # severity = (pm2_5 * 5) + (pm10 * 3) +
    #            (nitrogen_dioxide * 4) + (sulphur_dioxide * 4) +
    #            (carbon_monoxide * 2) + (ozone * 3)
    df["severity"] = (
        df["pm2_5"].fillna(0) * 5
        + df["pm10"].fillna(0) * 3
        + df["nitrogen_dioxide"].fillna(0) * 4
        + df["sulphur_dioxide"].fillna(0) * 4
        + df["carbon_monoxide"].fillna(0) * 2
        + df["ozone"].fillna(0) * 3
    )

    # Risk Classification
    def risk_class(sev):
        if pd.isna(sev):
            return None
        if sev > 400:
            return "High Risk"
        if sev > 200:
            return "Moderate Risk"
        return "Low Risk"

    df["risk_class"] = df["severity"].apply(risk_class)

    # Hour-of-day feature
    df["hour"] = df["time"].dt.hour

    # Reorder columns to requested shape
    cols = [
        "city",
        "time",
        "hour",
        "pm10",
        "pm2_5",
        "carbon_monoxide",
        "nitrogen_dioxide",
        "sulphur_dioxide",
        "ozone",
        "uv_index",
        "AQI_PM2_5",
        "severity",
        "risk_class",
    ]
    # keep only columns that exist (defensive)
    cols = [c for c in cols if c in df.columns]
    return df[cols]


def transform_all(raw_dir: Path) -> pd.DataFrame:
    """
    Iterate over raw files in RAW_DIR, parse and accumulate transformed rows.
    """
    rows: List[pd.DataFrame] = []
    if not raw_dir.exists():
        raise FileNotFoundError(f"Raw directory does not exist: {raw_dir}")

    files = sorted([p for p in raw_dir.iterdir() if p.is_file() and "_raw_" in p.name])
    if not files:
        print(f"No raw files found in {raw_dir}.")
        return pd.DataFrame()

    for f in files:
        print(f"Processing {f.name} ...")
        try:
            payload = _safe_load(f)
        except Exception as e:
            print(f"  Skipping {f.name}: {e}")
            continue

        # Determine city name: prefer explicit field in payload, else from filename
        city_name = None
        # common places to look in payload
        if isinstance(payload, dict):
            city_name = payload.get("city") or payload.get("location") or payload.get("metadata", {}).get("name")
        if not city_name:
            # filename format expected like "<city>_raw_2025...json"
            parts = f.name.split("_raw_")
            city_name = parts[0].replace("_", " ").title()

        try:
            df_hourly = _extract_hourly_rows(payload, city_name)
        except Exception as e:
            print(f"  Skipping {f.name}: could not extract hourly data: {e}")
            continue

        try:
            df_trans = _compute_features(df_hourly)
        except Exception as e:
            print(f"  Error computing features for {f.name}: {e}")
            continue

        # Only append if we have rows
        if not df_trans.empty:
            rows.append(df_trans)
            print(f"  -> {len(df_trans)} rows added.")
        else:
            print(f"  -> No valid rows after cleaning for {f.name}.")

    if rows:
        result = pd.concat(rows, ignore_index=True)
    else:
        result = pd.DataFrame()
    return result


if __name__ == "__main__":
    print("Starting transform step...")
    try:
        df_out = transform_all(RAW_DIR)
    except Exception as e:
        print(f"Transform failed: {e}")
        raise

    if df_out.empty:
        print("No data transformed. Exiting.")
    else:
        # Ensure output directory exists (already created above)
        OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
        df_out.to_csv(OUTPUT_FILE, index=False)
        print(f"Transformed data saved to: {OUTPUT_FILE}")
        print(f"Total rows: {len(df_out)}")
