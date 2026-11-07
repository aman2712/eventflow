"""Loading raw CSVs and schema constants."""
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"
TRAIN_CSV = DATA_DIR / "eventflow_train.csv"
TEST_CSV = DATA_DIR / "eventflow_test.csv"
TEST_LABELS_CSV = DATA_DIR / "eventflow_test_labels.csv"

SEQ_ID = "sequence_id"
EVENT = "event_type"
TIME = "timestamp"
