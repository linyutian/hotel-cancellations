"""Paths, data source and split dates. Every other module reads these from here."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"

# Antonio, Almeida & Nunes (2019), "Hotel booking demand datasets", Data in Brief 22:41-49,
# https://doi.org/10.1016/j.dib.2018.11.126 (CC BY 4.0). Cleaned CSV published by TidyTuesday.
SOURCE_URL = (
    "https://raw.githubusercontent.com/rfordatascience/tidytuesday/master/"
    "data/2020/2020-02-11/hotels.csv"
)
RAW_FILE = DATA_RAW / "hotels_2020-02-11.csv"
RAW_SHA256 = "7c2ae42a7353905ea136e5c2287f17c92c5435826598bfbb8491c6f0c7b1fc06"
RAW_ROWS = 119_390

# Columns recorded only after the outcome is known (leak the label): never used as inputs.
LEAKY_COLUMNS = ["reservation_status", "reservation_status_date", "assigned_room_type"]

SEED = 42
