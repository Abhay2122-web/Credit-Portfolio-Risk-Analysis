from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
DATA_PATH = DATA_DIR / "dataset.csv"
OUTPUT_DIR = ROOT / "outputs"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
VISUAL_DIR = ROOT / "visualizations"

DEFAULT_MAX_ROWS = 30000
DEFAULT_CLUSTERS = 4
RANDOM_STATE = 42
