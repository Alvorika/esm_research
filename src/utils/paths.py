import os
from pathlib import Path

PROJECT_ROOT = Path(
    os.environ.get("ESM_WORKSPACE", Path(__file__).resolve().parents[2])
).expanduser().resolve()

DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
