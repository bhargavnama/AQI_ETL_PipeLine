#!/usr/bin/env python3
# run_pipeline.py
from __future__ import annotations

import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, List, Optional

ROOT = Path(__file__).resolve().parents[0]
RAW_DIR = ROOT / "data" / "raw"
STAGED_DIR = ROOT / "data" / "staged"
STAGED_DIR.mkdir(parents=True, exist_ok=True)
DEFAULT_STAGED_CSV = STAGED_DIR / "air_quality_transformed.csv"

# small pause between stages (seconds)
PAUSE_SECONDS = float(__import__("os").getenv("PAUSE_SECONDS", "1.0"))
# batch size forwarded to load (env or default in load.py)
BATCH_SIZE = int(__import__("os").getenv("BATCH_SIZE", "200"))


def now_iso() -> str:
    # timezone-aware UTC timestamp string
    return datetime.now(timezone.utc).isoformat()


def _exit(msg: str, code: int = 1) -> None:
    print(msg)
    sys.exit(code)


def _safe_call(fn, *args, **kwargs):
    try:
        return True, fn(*args, **kwargs)
    except Exception as e:
        return False, e


def _extract_raw_paths_from_fetch_results(results: Any) -> List[str]:
    """
    Normalise different fetch_all_cities return shapes into list of raw file paths.
    Accepts list[dict], list[str], dict, etc.
    """
    paths: List[str] = []
    if results is None:
        return paths
    if isinstance(results, dict):
        # single result dict
        p = results.get("raw_path")
        if p:
            paths.append(str(p))
        return paths
    if isinstance(results, (list, tuple)):
        for item in results:
            if isinstance(item, str):
                paths.append(item)
            elif isinstance(item, dict):
                p = item.get("raw_path") or item.get("raw")
                if p:
                    paths.append(str(p))
    return paths


def _save_df_to_staged(df, staged_path: Path) -> str:
    try:
        import pandas as pd  # type: ignore
    except Exception:
        raise RuntimeError("pandas is required to save transform DataFrame to CSV.")
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame to save.")
    staged_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(staged_path, index=False)
    return str(staged_path)


def main():
    print(f"=== RUN PIPELINE START: {now_iso()} ===")

    # 1) IMPORT stage modules and locate functions
    try:
        import extract as extract_mod  # type: ignore
    except Exception as e:
        _exit(f"❌ Could not import extract module: {e}")

    # prefer fetch_all_cities, but accept other names if present
    extract_fn = None
    for name in ("extract_weather_data", "fetch_all_cities", "fetch_all", "fetch"):
        if hasattr(extract_mod, name):
            extract_fn = getattr(extract_mod, name)
            break
    if extract_fn is None:
        _exit("❌ extract.py does not expose a known extract function (expected fetch_all_cities or extract_weather_data).")

    try:
        import transform as transform_mod  # type: ignore
    except Exception as e:
        _exit(f"❌ Could not import transform module: {e}")

    # prefer transform_all(raw_dir) but accept transform_data or transform
    transform_fn = None
    for name in ("transform_all", "transform_data", "transform"):
        if hasattr(transform_mod, name):
            transform_fn = getattr(transform_mod, name)
            break
    if transform_fn is None:
        _exit("❌ transform.py does not expose a known transform function (expected transform_all or transform_data).")

    try:
        import load as load_mod  # type: ignore
    except Exception as e:
        _exit(f"❌ Could not import load module: {e}")

    # require create_table_if_not_exists and load_to_supabase
    if not hasattr(load_mod, "create_table_if_not_exists"):
        print("⚠️ load.py missing create_table_if_not_exists() — continuing but table creation step will be skipped.")
        create_table_fn = None
    else:
        create_table_fn = getattr(load_mod, "create_table_if_not_exists")

    if not hasattr(load_mod, "load_to_supabase"):
        _exit("❌ load.py must expose load_to_supabase(staged_csv_path, batch_size).")
    load_fn = getattr(load_mod, "load_to_supabase")

    try:
        import etl_analysis as analysis_mod  # type: ignore
    except Exception as e:
        _exit(f"❌ Could not import etl_analysis module: {e}")

    # prefer main() or run_analysis()
    analysis_fn = None
    for name in ("run_analysis", "main", "run"):
        if hasattr(analysis_mod, name):
            analysis_fn = getattr(analysis_mod, name)
            break
    if analysis_fn is None:
        _exit("❌ etl_analysis.py must expose run_analysis() or main().")

    # --- Stage 1: Extract ---
    print(f"\n[{now_iso()}] ▶ STAGE 1: EXTRACT")
    ok, res = _safe_call(extract_fn)
    if not ok:
        _exit(f"❌ Extract stage failed: {res}")

    raw_paths = _extract_raw_paths_from_fetch_results(res)
    if not raw_paths:
        # attempt to discover files in RAW_DIR
        discovered = sorted([str(p) for p in RAW_DIR.glob("*_raw_*.json")])
        if discovered:
            raw_paths = discovered
            print(f"ℹ️ Extract did not return paths; discovered {len(discovered)} files in {RAW_DIR}.")
        else:
            _exit("❌ Extract returned no raw file paths and no files were found in data/raw. Aborting.")

    print(f"✅ Extraction complete — {len(raw_paths)} raw file(s).")
    time.sleep(PAUSE_SECONDS)

    # --- Stage 2: Transform ---
    print(f"\n[{now_iso()}] ▶ STAGE 2: TRANSFORM")
    # Attempt to call transform with RAW_DIR Path if signature expects a Path
    staged_csv_path: Optional[str] = None
    ok = False
    try:
        # try calling transform_all(RAW_DIR) first
        ok, out = _safe_call(transform_fn, RAW_DIR)
        if not ok:
            # try calling with list of raw_paths
            ok, out = _safe_call(transform_fn, raw_paths)
        if not ok:
            # try calling without args
            ok, out = _safe_call(transform_fn)
    except Exception as e:
        ok, out = False, e

    if not ok:
        _exit(f"❌ Transform stage failed: {out}")

    # Handle transform outputs:
    # - string path to CSV -> use it
    # - pandas DataFrame -> save to DEFAULT_STAGED_CSV
    # - None but default staged file exists -> use default
    if isinstance(out, str):
        staged_csv_path = out
    else:
        # try DataFrame
        try:
            import pandas as pd  # type: ignore
            if isinstance(out, pd.DataFrame):
                staged_csv_path = _save_df_to_staged(out, DEFAULT_STAGED_CSV)
            elif isinstance(out, (list, tuple)) and out and all(isinstance(x, str) for x in out):
                staged_csv_path = out[0]
        except Exception:
            pass

    if staged_csv_path is None:
        if DEFAULT_STAGED_CSV.exists():
            staged_csv_path = str(DEFAULT_STAGED_CSV)
            print(f"ℹ️ Using existing staged CSV: {staged_csv_path}")
        else:
            _exit("❌ Transform did not produce a staged CSV and none was found at the default location. Aborting.")

    print(f"✅ Transform complete — staged CSV at: {staged_csv_path}")
    time.sleep(PAUSE_SECONDS)

    # --- Stage 3: Load ---
    print(f"\n[{now_iso()}] ▶ STAGE 3: LOAD")
    if create_table_fn:
        ok, out = _safe_call(create_table_fn)
        if not ok:
            print(f"⚠️ create_table_if_not_exists() raised an error (continuing): {out}")
        else:
            print("✅ create_table_if_not_exists() executed (or printed SQL).")

    ok, out = _safe_call(load_fn, staged_csv_path, BATCH_SIZE)
    if not ok:
        _exit(f"❌ Load stage failed: {out}")
    print("✅ Load complete.")
    time.sleep(PAUSE_SECONDS)

    # --- Stage 4: Analysis ---
    print(f"\n[{now_iso()}] ▶ STAGE 4: ANALYSIS")
    ok, out = _safe_call(analysis_fn)
    if not ok:
        _exit(f"❌ Analysis stage failed: {out}")
    print("✅ Analysis complete.")

    print(f"\n=== RUN PIPELINE END: {now_iso()} ===")
    print("🎉 Pipeline finished successfully.")


if __name__ == "__main__":
    main()
