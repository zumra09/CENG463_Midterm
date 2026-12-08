from pathlib import Path

SEED = 42
ROOT = Path(__file__).resolve().parent.parent
TABLES = ROOT / "results" / "tables"
FIGURES = ROOT / "results" / "figures"
DATA = ROOT / "data"

TEST_SIZE = 0.20
VAL_SIZE = 0.20