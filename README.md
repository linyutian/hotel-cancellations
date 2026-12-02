# Which hotel bookings will cancel?

A model that predicts, when a booking is made, how likely it is to be cancelled. A hotel can use it
to contact the riskiest bookings first and to decide how many extra rooms to sell each night. Built
on public data from two hotels in Portugal, and tested once on eight months it had never seen.

**Project page:** [linyutian.github.io/hotel-cancellations](https://linyutian.github.io/hotel-cancellations/),
covering the problem, why ML, data, model choice, evaluation, failures and limitations on one page.
Full method: [TECHNICAL.md](TECHNICAL.md).

## The task
- **Decision-maker:** a hotel revenue manager.
- **Unit:** one booking.
- **Label:** the booking is cancelled or a no-show (38.7% in the test period).
- **Inputs:** 23 facts known at booking time:
  - lead time, arrival month and weekday, length of stay;
  - guests, meal plan, room type;
  - market segment, channel, travel agent;
  - deposit type, customer type;
  - the guest's past cancellations;
  - price per night, special requests.
- **Excluded:** six columns recorded after the outcome, each checked in notebook 01. For example,
  parking spaces are only recorded on arrival, so bookings that asked for parking show 0% cancellation.
- **Compared with:** a no-ML rule (non-refundable deposit, past cancellation, or booked > 330 days
  ahead) and each hotel's historical cancellation rate.

## Data
[Hotel Booking Demand](https://doi.org/10.1016/j.dib.2018.11.126) (Antonio, Almeida & Nunes, 2019,
*Data in Brief*, CC BY 4.0): 119,390 bookings, arrivals July 2015 – August 2017. The 16 MB CSV is
committed in [`data/raw/`](data/README.md) with its SHA-256, so everything reproduces offline.

## Approach
- **Split by time:**
  - train on Jul 2015 – Jun 2016;
  - choose the model on Jul – Dec 2016;
  - refit on all of 2015–16;
  - **score Jan – Aug 2017 once.**
- **Models:** logistic regression vs LightGBM. They tie on validation (PR-AUC 0.799 each). Logistic
  regression was kept because it is better calibrated, faster and readable.
- **Metrics:**
  - PR-AUC;
  - precision and recall at the rule's number of flags;
  - capture curve;
  - calibration;
  - € cost of overbooking.
  - 95% intervals come from resampling arrival weeks.

## Results (test period, 40,619 bookings)
| | PR-AUC [95% CI] | Cancellations found by contacting the riskiest 20% |
|---|---|---|
| Random order | 0.387 | 20.0% |
| No-ML rule | 0.621 [0.573, 0.669] | 37.0% |
| **Model** | **0.800 [0.771, 0.825]** | **44.8%** |
| Perfect hindsight | 1.000 | 51.6% |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/figures/capture_curve_dark.png">
  <img src="results/figures/capture_curve_light.png" width="640" alt="Share of 2017 cancellations found when contacting bookings riskiest first. After contacting 20% of bookings the model has found 45% of cancellations, the no-ML rule 37%, random order 20%, and perfect hindsight 52%.">
</picture>

- **Flagging the same 5,553 bookings as the rule:** the model is right 94.6% of the time vs 81.6%,
  and finds more cancellations (33.4% vs 28.8%).
- **Overbooking** by the model's expected cancellations per night, rather than the hotel's
  historical rate, cuts the cost of empty rooms plus walked guests:
  - from €684k to **€359k over eight months**, a saving of €325k [€255k, €405k];
  - this assumes a walked guest costs 2× the nightly rate and every night is full, so the figure is
    an upper bound;
  - against a stronger no-ML policy added afterwards (rate per hotel × deposit type), the saving is €97k.
- **Where it fails:**
  - it under-predicts the resort hotel (22.5% vs 30.8% actual), because cancellations rose over time;
  - it can barely rank last-minute (0–7 days) and direct bookings.
- **Compared with published work:**
  - test ROC-AUC is 0.83; rerunning with post-check-in columns and a random split inflates it to 0.96 (nb04);
  - the dataset's authors report 0.82–0.93 on comparable hotels, using richer data from the hotels' systems.

## Reproduce
```bash
uv venv --python 3.14 && source .venv/bin/activate   # Python 3.11+
uv pip install -r requirements-lock.txt && uv pip install -e . --no-deps
brew install libomp                                  # macOS only, for LightGBM
python -m hotels.download    # checks the committed CSV's SHA-256 (downloads it if missing)
python -m hotels.prepare     # -> data/processed/bookings.parquet
pytest                       # 19 tests, a few seconds; includes a headline-reproduction test
python -m ipykernel install --user --name hotel-cancellations
for n in 01_data_and_leakage 02_model_choice 03_test_and_impact 04_published_comparison; do
  jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.kernel_name=hotel-cancellations notebooks/$n.ipynb
done
python -m hotels.train       # saves models/model.pkl
python -m hotels.predict my_bookings.csv   # -> my_bookings_scored.csv with p_cancel
```
Everything is deterministic (seed 42). Notebook sources are in `notebooks/src/` (percent format);
`python notebooks/src/build.py` regenerates the `.ipynb` files without outputs; execute them afterwards.

| Published number or figure | Where it comes from |
|---|---|
| Leakage table, cleaning counts, split sizes, `cancel_rate_by_month` | nb01 |
| Validation comparison, rule threshold 330, model choice | nb02 → `results/experiments.csv`, `results/choice.json` |
| Every test-period number, `capture_curve`, `calibration`, `overbooking_cost` | nb03 → `results/metrics.json`, `results/figures/` |
| Comparison with published work (leaky columns / random split) | nb04 → `results/published_comparison.csv` |

## Repository
```
README.md        this overview
TECHNICAL.md     method, results, leakage checks, error handling, limitations
src/hotels/      config, download, prepare, models, metrics, train, predict, plots
notebooks/       01 data and leakage · 02 model choice · 03 test and impact · 04 published comparison
tests/           pytest suite (cleaning, leakage, metrics, every predict error path, reproduction)
results/         metrics, experiments and figures (light and dark)
docs/            the project page (GitHub Pages, static HTML)
data/raw/        the dataset snapshot
```

Independent analysis of public data. Code under the MIT License; data CC BY 4.0 (Antonio, Almeida & Nunes, 2019).
