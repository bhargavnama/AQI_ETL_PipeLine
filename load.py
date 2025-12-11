# load.py
import os
from pathlib import Path
from time import sleep
from typing import Any, Dict, List

import pandas as pd
from dotenv import load_dotenv
from supabase import create_client

load_dotenv()

BASE_DIR = Path(__file__).resolve().parents[0]
STAGED_DIR = BASE_DIR / "data" / "staged"

SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_KEY")

if not SUPABASE_URL or not SUPABASE_KEY:
    raise SystemExit("Please set SUPABASE_URL and SUPABASE_KEY in your .env")

supabase = create_client(SUPABASE_URL, SUPABASE_KEY)

TABLE_NAME = os.getenv("SUPABASE_TABLE", "air_quality_data")

# SQL to create table if the user wants to run manually (RPC attempt is made but may not be available)
CREATE_TABLE_SQL = f"""
CREATE TABLE IF NOT EXISTS public.{TABLE_NAME} (
    id BIGSERIAL PRIMARY KEY,
    city TEXT,
    time TIMESTAMP,
    pm10 FLOAT,
    pm2_5 FLOAT,
    carbon_monoxide FLOAT,
    nitrogen_dioxide FLOAT,
    sulphur_dioxide FLOAT,
    ozone FLOAT,
    uv_index FLOAT,
    aqi_category TEXT,
    severity_score FLOAT,
    risk_flag TEXT,
    hour INTEGER
);
"""

BATCH_SIZE = int(os.getenv("BATCH_SIZE", "200"))
MAX_RETRIES = int(os.getenv("BATCH_MAX_RETRIES", "2"))
RETRY_BACKOFF_BASE = float(os.getenv("RETRY_BACKOFF_BASE", "2.0"))  # seconds base for exponential backoff


def create_table_if_not_exists():
    """
    Attempt to create table via RPC 'execute_sql' if available; otherwise print SQL for manual run.
    """
    try:
        print("🔧 Attempting to create table in Supabase via RPC (if permitted)...")
        # Many Supabase instances don't expose execute_sql RPC; handle failure gracefully
        supabase.rpc("execute_sql", {"query": CREATE_TABLE_SQL}).execute()
        print("✅ RPC executed (or table already exists).")
    except Exception as e:
        print(f"⚠️ Could not create table via RPC: {e}")
        print("ℹ️ If table doesn't exist, please run the following SQL in Supabase SQL editor:")
        print(CREATE_TABLE_SQL)


def _read_staged_csv(staged_path: Path) -> pd.DataFrame:
    """
    Read transformed CSV and normalize types:
    - Parse time to ISO strings
    - Map column names from transform output to DB column names
    - Ensure columns exist (fill missing with None)
    """
    df = pd.read_csv(staged_path)

    # Ensure we have the expected columns from transform.py and map them to DB names
    # transform.py columns: city, time, hour, pm10, pm2_5, carbon_monoxide, nitrogen_dioxide,
    # sulphur_dioxide, ozone, uv_index, AQI_PM2_5, severity, risk_class
    # DB expects: aqi_category, severity_score, risk_flag
    col_renames = {
        "AQI_PM2_5": "aqi_category",
        "severity": "severity_score",
        "risk_class": "risk_flag",
    }
    df = df.rename(columns=col_renames)

    # Convert 'time' to ISO formatted strings (or None)
    if "time" in df.columns:
        df["time"] = pd.to_datetime(df["time"], errors="coerce")
        # convert to ISO with timezone info if present, else naive ISO
        df["time"] = df["time"].apply(lambda x: x.isoformat() if pd.notna(x) else None)

    # Ensure columns needed by DB exist; if not present, create with None
    required_cols = [
        "city",
        "time",
        "pm10",
        "pm2_5",
        "carbon_monoxide",
        "nitrogen_dioxide",
        "sulphur_dioxide",
        "ozone",
        "uv_index",
        "aqi_category",
        "severity_score",
        "risk_flag",
        "hour",
    ]
    for c in required_cols:
        if c not in df.columns:
            df[c] = None

    # Convert NaN/NaT to None (so supabase-py serializes them as JSON null)
    df = df.where(pd.notnull(df), None)

    # Reorder columns to predictable order (optional but helps)
    df = df[required_cols]
    return df


def _prepare_records(df: pd.DataFrame) -> List[Dict[str, Any]]:
    """
    Convert a DataFrame to a list of dicts suitable for supabase.table().insert(...)
    """
    # to_dict orient=records will naturally produce Python types; NaN already replaced with None above
    records = df.to_dict(orient="records")
    return records


def _insert_batch_with_retries(batch: List[Dict[str, Any]], batch_no: int) -> bool:
    """
    Insert a single batch using supabase client with retries.
    Returns True if inserted (or appears inserted), False otherwise.
    """
    attempt = 0
    while attempt <= MAX_RETRIES:
        attempt += 1
        try:
            # supabase-py insert
            res = supabase.table(TABLE_NAME).insert(batch).execute()
            # Different supabase-py versions return different shapes; handle a few possibilities:
            error = None
            try:
                # v1 style: object with .error attribute
                if hasattr(res, "error") and res.error:
                    error = res.error
            except Exception:
                pass
            try:
                # Some versions return dict-like
                if isinstance(res, dict) and res.get("error"):
                    error = res.get("error")
            except Exception:
                pass

            if error:
                print(f"  ⚠️ Batch {batch_no} attempt {attempt} error: {error}")
                raise RuntimeError(error)

            # If we get here, assume success (res may contain 'data' or returned rows)
            return True
        except Exception as e:
            print(f"  ⚠️ Batch {batch_no} attempt {attempt} failed: {e}")
            if attempt <= MAX_RETRIES:
                backoff = RETRY_BACKOFF_BASE ** attempt
                print(f"  ⏳ Retrying batch {batch_no} in {backoff:.1f}s ...")
                sleep(backoff)
            else:
                print(f"  ❌ Batch {batch_no} failed after {MAX_RETRIES + 1} attempts.")
                return False
    return False


def load_to_supabase(staged_csv_path: str, batch_size: int = BATCH_SIZE) -> None:
    staged_path = Path(staged_csv_path)
    if not staged_path.exists():
        raise FileNotFoundError(f"Staged CSV not found at {staged_path}")

    df = _read_staged_csv(staged_path)
    records = _prepare_records(df)
    total = len(records)
    if total == 0:
        print("No records to insert. Exiting.")
        return

    print(f"📦 Loading {total} rows into Supabase table '{TABLE_NAME}' in batches of {batch_size} ...")

    total_inserted = 0
    total_failed_batches = 0
    batch_no = 0

    for i in range(0, total, batch_size):
        batch_no += 1
        batch = records[i : i + batch_size]
        print(f"Inserting batch {batch_no} rows {i+1}-{min(i+batch_size, total)} (size={len(batch)}) ...")
        success = _insert_batch_with_retries(batch, batch_no)
        if success:
            total_inserted += len(batch)
            print(f"  ✅ Batch {batch_no} inserted ({len(batch)} rows).")
        else:
            total_failed_batches += 1
            print(f"  ❌ Batch {batch_no} failed and will be skipped.")

    print("🎯 Load complete.")
    print(f"Total records attempted: {total}")
    print(f"Total rows inserted (attempted count): {total_inserted}")
    print(f"Total failed batches: {total_failed_batches}")
    if total_failed_batches:
        print("Some batches failed — consider re-running or inspecting failing batches manually.")


if __name__ == "__main__":
    # find latest staged air quality CSV (named air_quality_transformed.csv as transform.py saves)
    staged_file = STAGED_DIR / "air_quality_transformed.csv"
    if not staged_file.exists():
        # fallback: find any CSV in staged dir
        staged_files = sorted([p for p in STAGED_DIR.glob("*.csv")])
        if not staged_files:
            raise SystemExit("No staged CSV found. Run transform.py first.")
        staged_file = staged_files[-1]

    create_table_if_not_exists()
    load_to_supabase(str(staged_file), batch_size=BATCH_SIZE)
