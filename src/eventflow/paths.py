"""Where the project keeps its data, configs and results."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "raw"
CONFIG_DIR = ROOT / "configs"
RESULTS_DIR = ROOT / "results"
RUN_LOG = RESULTS_DIR / "experiments.csv"
SAMPLE_RUN_LOG = RESULTS_DIR / "experiments_sample.csv"   # quick checks on a sample (git-ignored)
PREDICTIONS_DIR = RESULTS_DIR / "oof"          # out-of-fold predictions of every run (git-ignored)
STUDIES_DIR = RESULTS_DIR / "studies"          # one comparison table per study
TUNING_DIR = RESULTS_DIR / "tuning"
VALIDATION_DESIGN_DIR = RESULTS_DIR / "validation_design"
GENERATION_DIR = RESULTS_DIR / "generation"
ERROR_ANALYSIS_DIR = RESULTS_DIR / "error_analysis"
