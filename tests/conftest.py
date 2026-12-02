import pandas as pd
import pytest

from hotels.config import RAW_FILE


def _row(**kw):
    base = dict(hotel="City Hotel", is_canceled=0, lead_time=30, arrival_date_year=2017,
                arrival_date_month="March", arrival_date_week_number=10, arrival_date_day_of_month=5,
                stays_in_weekend_nights=1, stays_in_week_nights=2, adults=2, children=0, babies=0,
                meal="BB", country="PRT", market_segment="Online TA", distribution_channel="TA/TO",
                is_repeated_guest=0, previous_cancellations=0, previous_bookings_not_canceled=0,
                reserved_room_type="A", assigned_room_type="A", booking_changes=0,
                deposit_type="No Deposit", agent="9", company="NULL", days_in_waiting_list=0,
                customer_type="Transient", adr=100.0, required_car_parking_spaces=0,
                total_of_special_requests=1, reservation_status="Check-Out",
                reservation_status_date="2017-03-08")
    base.update(kw)
    return base


@pytest.fixture
def make_raw():
    """Build a small raw-format table: make_raw(dict(...overrides), dict(...), ...)."""
    return lambda *rows: pd.DataFrame([_row(**r) for r in rows])


@pytest.fixture(scope="session")
def real():
    if not RAW_FILE.exists():
        pytest.skip("raw CSV not present")
    from hotels.prepare import clean
    return clean(pd.read_csv(RAW_FILE))[0]
