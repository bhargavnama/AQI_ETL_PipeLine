from pathlib import Path
import os
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(BASE_DIR, )
raw_files = sorted([str(p) for p in RAW_DIR.glob("bengaluru_*.json")])
raw_files[-1]