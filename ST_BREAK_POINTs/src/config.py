#src/config.py

from pathlib import Path

TRANSFORM_OPTIONS = ["log10", "none", "sqrt"]
AGG_METHODS = ["median", "mean", "geomean"]

DEFAULT_SITE_MAP = {}

BASE_DIR = Path(__file__).resolve().parent.parent