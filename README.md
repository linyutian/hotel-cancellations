# Which hotel bookings will cancel?

Predicting whether a hotel booking will be cancelled, using only what is known when the booking is
made, so a hotel can plan overbooking and follow up with risky bookings. Built on public data from
two hotels in Portugal.

> Work in progress. Results, figures and the project page will be added here.

## The task
- **Decision-maker:** a hotel revenue manager.
- **Unit:** one booking.
- **Label:** the booking is cancelled (`is_canceled`, about 37% of bookings).
- **Inputs:** booking details known at booking time: lead time, arrival date, length of stay, guests,
  meal plan, market segment, channel, deposit type, the guest's past cancellations, special
  requests, price per night (ADR). Columns written only after the outcome
  (`reservation_status`, `reservation_status_date`, `assigned_room_type`) are never used.
- **Held-out test:** train on arrivals in 2015–16; **2017 arrivals are scored once at the end.**
- **Compared with:** a no-ML rule and the historical cancellation rate.

## Data
[Hotel Booking Demand](https://doi.org/10.1016/j.dib.2018.11.126) (Antonio, Almeida & Nunes, 2019,
*Data in Brief*, CC BY 4.0): 119,390 bookings, arrivals July 2015 – August 2017. The CSV (16 MB) is
committed in [`data/raw/`](data/README.md) so the results reproduce without a download.

## Reproduce
```bash
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -e .
python -m hotels.download     # checks the committed CSV's SHA-256 (downloads it if missing)
pytest
```
Then run the notebooks in `notebooks/` in order.

## Repository
```
README.md        this overview
TECHNICAL.md     method, results, limitations
src/hotels/      the package (config, download, ...)
notebooks/       the analysis, run in order
tests/           pytest suite
results/         figures and metrics
docs/            the project page (GitHub Pages)
data/raw/        the dataset snapshot
```

Independent analysis of public data for a course project. MIT License.
