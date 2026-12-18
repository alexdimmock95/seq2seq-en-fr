"""Defaults for the reproducible MarianMT experiment."""
from experiment import MODEL, SEED, MAX_LENGTH, GENERATION
from pathlib import Path
ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "fra.txt"
RUN = ROOT / "runs" / "default"
