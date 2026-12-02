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

PROCESSED_FILE = DATA_PROCESSED / "bookings.parquet"
MODEL_FILE = ROOT / "models" / "model.pkl"

# Splits by arrival date (inclusive start, exclusive end). The test period is scored once.
SPLITS = {
    "train": ("2015-07-01", "2016-07-01"),
    "valid": ("2016-07-01", "2017-01-01"),
    "test": ("2017-01-01", "2017-09-01"),
}

# Other columns dropped as possibly recorded after booking (see TECHNICAL.md §3).
SUSPECT_COLUMNS = ["required_car_parking_spaces", "country", "booking_changes"]

CATEGORICAL = [
    "hotel", "meal", "market_segment", "distribution_channel", "reserved_room_type",
    "deposit_type", "customer_type", "agent",
]
NUMERIC = [
    "lead_time", "arrival_month", "arrival_dow", "stays_in_weekend_nights", "stays_in_week_nights",
    "adults", "children", "babies", "is_repeated_guest", "previous_cancellations",
    "previous_bookings_not_canceled", "days_in_waiting_list", "adr", "total_of_special_requests",
    "has_company",
]
FEATURES = CATEGORICAL + NUMERIC
LABEL = "is_canceled"

# Business-impact assumptions (overbooking): cost of a walked guest as a multiple of the night's ADR.
WALK_COST_MULTIPLE = 2.0
WALK_COST_SENSITIVITY = [1.5, 2.0, 3.0]

# The frozen choice from notebook 02 (model choice on the validation period).
CHOSEN_MODEL = {"kind": "logreg", "C": 0.1}
