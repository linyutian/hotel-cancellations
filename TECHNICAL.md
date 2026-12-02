# Technical notes

How the problem was turned into a prediction task, how models are judged, and what the results rest
on. Written for a data scientist who wants to check or challenge the work. Every number comes from a
notebook (nb01–nb03) or `results/metrics.json`.

**Contents**
1. [The problem in ML terms](#1-the-problem-in-ml-terms)
2. [Data and cleaning](#2-data-and-cleaning)
3. [Leakage safeguards](#3-leakage-safeguards)
4. [Splits](#4-splits)
5. [Metrics](#5-metrics)
6. [Baselines](#6-baselines)
7. [Models and results](#7-models-and-results)
8. [Business impact: overbooking](#8-business-impact-overbooking)
9. [Where it fails](#9-where-it-fails)
10. [Error handling](#10-error-handling)
11. [Limitations](#11-limitations)
12. [Comparison with published work](#12-comparison-with-published-work)

---

## 1. The problem in ML terms
| | |
|---|---|
| **Unit** | One booking at one of two hotels in Portugal (a city hotel in Lisbon, a resort hotel in the Algarve) |
| **Label** | `is_canceled` = 1: the booking was cancelled or was a no-show (38.7% of 2017 bookings) |
| **Decision time** | When the booking is made. Every input must be known then |
| **Model output** | The probability that the booking cancels |
| **Actions** | (a) contact or ask a deposit from the riskiest bookings first; (b) set how many extra rooms to sell for each arrival night |
| **Decision-maker** | The hotel's revenue manager |

**Could it be done without ML?** Partly. Hotels overbook using an average cancellation rate, and a
rule of thumb ("non-refundable deposit, a past cancellation, or booked very far ahead") picks out
risky bookings. Both use one or two facts. A model combines about 23 booking-time facts and gives
each booking its own probability. Those probabilities can be ranked (action a) or added up per night
(action b). Both non-ML approaches are measured below on the same held-out data.

## 2. Data and cleaning
- **Source:** [Hotel Booking Demand](https://doi.org/10.1016/j.dib.2018.11.126) (Antonio, Almeida & Nunes, 2019, *Data in Brief*, CC BY 4.0),
  through the [TidyTuesday copy](https://github.com/rfordatascience/tidytuesday/tree/master/data/2020/2020-02-11).
  - 119,390 bookings, 32 columns, arrivals 2015-07-01 to 2017-08-31.
  - The file is committed with its SHA-256 (`data/README.md`).
- **Cleaning** (`hotels.prepare`, nb01):
  - 4 missing `children` → 0;
  - 180 zero-guest bookings dropped;
  - 1 negative and 1 > €1,000 ADR dropped.
  - 119,208 bookings remain.
- **Encoding:**
  - meal "Undefined" = "SC" (the data dictionary says both mean no meal);
  - `agent` kept as an ID;
  - `company` reduced to a `has_company` flag (94% missing);
  - categories seen fewer than 50 times in training are grouped as "other".
- **Duplicates:** 31,994 exact duplicate rows (mostly group blocks) are kept: they are real
  bookings. The time split stops them from appearing on both sides of train and test.
- **Features (23):**
  - hotel;
  - lead time;
  - arrival month and weekday;
  - weekend and weekday nights;
  - adults, children, babies;
  - meal;
  - market segment;
  - distribution channel;
  - repeat guest;
  - previous cancellations and previous completed stays;
  - reserved room type;
  - deposit type;
  - customer type;
  - agent;
  - has company;
  - days on the waiting list;
  - ADR (average daily rate);
  - number of special requests.

## 3. Leakage safeguards
The paper's data comes from hotel systems at the end of each booking's life, so some columns were
filled in **after** the outcome. Each candidate was checked: a booking-time input should not split
the classes almost perfectly (nb01).

| Column | Evidence | Decision |
|---|---|---|
| `reservation_status`, `reservation_status_date` | The label (Canceled / No-Show = 1) and its date | Dropped |
| `assigned_room_type` | Set at check-in; assigned ≠ reserved → 5% cancel | Dropped |
| `required_car_parking_spaces` | > 0 → **exactly 0%** cancel (7,416 rows): recorded at arrival | Dropped |
| `country` | Portugal 57% vs others 24%. The dataset's authors note that hotels often record country only at check-in (Antonio, de Almeida & Nunes, 2019, *Cornell Hospitality Quarterly*); the public file holds final values | Dropped |
| `booking_changes` | Can change up to arrival | Dropped |
| `deposit_type` = Non Refund | 99.4% cancel, but known at booking | **Kept** (see §9) |
| `total_of_special_requests`, `adr` | May be updated after booking | Kept; a limitation (§11) |

A test (`tests/test_prepare.py`) checks that changing only these columns leaves every feature
unchanged, and the prediction script ignores them with a warning.

## 4. Splits
| Set | Arrivals | Bookings | Cancel rate | Use |
|---|---|---|---|---|
| train | Jul 2015 – Jun 2016 | 49,107 | 35.8% | fit candidates; set the rule threshold |
| validation | Jul – Dec 2016 | 29,482 | 36.9% | choose the model |
| **test** | **Jan – Aug 2017** | **40,619** | **38.7%** | **scored once**, after the choice was frozen |

The chosen model is refit on train + validation (all of 2015–16) before the test. A random split
would put copies of the same group booking in train and test and would hide the drift over time.

## 5. Metrics
- **PR-AUC (main):** how well the ranking concentrates cancellations at the top. It suits a 37–39%
  positive class and a "work down the list" use. A random order scores the base rate (0.387).
- **Precision and recall at a fixed number of flags:** the model is given the same number of flags
  as the rule. This is the fair head-to-head comparison.
- **Capture curve:** the share of all cancellations found after contacting x% of bookings.
- **Calibration:** Brier score, reliability table, predicted vs actual total. This matters because
  overbooking adds probabilities up.
- **€ cost of overbooking** (§8).
- **Uncertainty:** 95% intervals from 1,000 bootstrap resamples of whole arrival weeks. Bookings in
  the same week share demand shocks and group blocks, so weeks, not rows, are the resampling unit.
- **Not accuracy:** a model that says "no cancellations" is 61% accurate and useless.

## 6. Baselines
- **Rule (no ML):** flag a booking if `deposit_type` = Non Refund, OR `previous_cancellations` > 0,
  OR `lead_time` > N days.
  - N = 330 maximises F1 on the training year (nb02); a grid from 30 to 510 was searched.
  - For ranking, the rule's score is the number of conditions met, with ties broken by lead time.
- **Historical rate (no ML):** each hotel's 2015–16 cancellation rate (City 41.4%, Resort 26.3%).
  Used for overbooking.
- **Random order:** PR-AUC = base rate.

## 7. Models and results
**Candidates (nb02, validation period).**

| Model | Settings tried | Best PR-AUC |
|---|---|---|
| Logistic regression (one-hot, log of skewed counts, L2) | C ∈ {0.01, 0.1, 1, 10} | 0.799 (C = 0.1) |
| LightGBM (native categoricals, early stopping) | leaves {15, 31, 63} × learning rate {0.03, 0.1} | 0.799 (31 leaves, 0.1) |
| Rule | N = 330 | 0.599 |

- **LightGBM minus logistic regression:** −0.0001 PR-AUC, 95% CI [−0.008, +0.009], so no difference.
- **Logistic regression was chosen:**
  - just as accurate;
  - better calibrated (Brier 0.154 vs 0.162; predicted total −15% vs −19%);
  - trains in about a second, and its coefficients can be read.
- **The tradeoff:** LightGBM would find interactions on its own (e.g. lead time × segment), but here
  they add nothing measurable. It also costs more to explain and to monitor.

**Test period (nb03, Jan–Aug 2017, 40,619 bookings, scored once).**

| | PR-AUC [95% CI] | ROC-AUC | Top 20% contacted: precision / share of cancellations found |
|---|---|---|---|
| Random order | 0.387 | 0.500 | 38.7% / 20.0% |
| No-ML rule | 0.621 [0.573, 0.669] | 0.716 | 71.6% / 37.0% |
| **Model (logistic regression)** | **0.800 [0.771, 0.825]** | **0.832** | **86.7% / 44.8%** |
| LightGBM (runner-up, shown for transparency) | 0.799 | 0.837 | 85.9% / 44.4% |
| Perfect hindsight | 1.000 | 1.000 | 100% / 51.6% |

- **Model minus rule, PR-AUC:** +0.18, 95% CI [+0.15, +0.20].
- **Same number of flags as the rule** (5,553 bookings, 13.7%):
  - rule: precision 81.6%, recall 28.8%;
  - model: precision **94.6%**, recall **33.4%**;
  - precision gap CI [+9.1, +17.5] points.
- **Excluding non-refundable bookings** (the easy case): PR-AUC model 0.612 vs rule 0.388, base rate 0.318.
  The gain does not come only from the deposit flag.
- **Strongest signals (coefficients):**
  - raise risk: non-refundable deposit (+3.1), certain travel agents, previous cancellations;
  - lower risk: no deposit, certain agents.
- **Calibration:**
  - predicted 14,165 cancellations vs 15,734 actual (−10%);
  - the bottom tenth of bookings is predicted at 2.6% but cancels at 6.4%.
  - The drift is clearest at the resort hotel (§9).

## 8. Business impact: overbooking
**Method** (`metrics.overbooking_cost`, nb03):
- For each hotel and arrival date, expected cancellations E = Σ p, and the hotel overbooks by round(E) rooms.
- Too few overbooked → empty rooms, each costing that night's average ADR.
- Too many overbooked → walked guests, each costing **k × ADR**, with **k = 2 an assumption**
  (relocation plus compensation; 1.5 and 3 shown).

**Stated simplifications:**
- every night is assumed sold out (the data has no room counts), so the costs are **upper bounds**;
- one night per booking, keyed by arrival date;
- the decision is made knowing that night's bookings.

| Policy (2 hotels × 243 nights, Jan–Aug 2017) | Empty rooms | Walked guests | Mean error per night | Cost (k = 2) | k = 1.5 | k = 3 |
|---|---|---|---|---|---|---|
| No overbooking | 15,734 | 0 | 32.4 | €1,872k | €1,872k | €1,872k |
| Historical rate per hotel (no ML) | 2,682 | 1,776 | 9.2 | €684k | €596k | €860k |
| Historical rate per hotel × deposit type (no ML, **added after the first test run**) | 2,573 | 686 | 6.7 | €456k | €428k | €514k |
| **Model** | **2,062** | **493** | **5.3** | **€359k** | **€332k** | **€414k** |

- **Model vs the historical rate:** saves **€325k over eight months** (47% of the baseline's cost),
  95% CI €255k – €405k (week bootstrap).
- **Model vs the stronger, post-hoc no-ML policy:** saves €97k (21%), point estimate only.
- **Why the model wins although its total is further off** (−10% vs −6% for the hotel rate):
  - cancellations cluster in group and tour-operator blocks on particular nights;
  - a flat rate spreads them evenly, so it overbooks quiet nights (walks guests) and under-books busy ones;
  - the model moves its forecast night by night with the bookings actually on the books.

## 9. Where it fails
| Group (test) | Bookings | Actual rate | Predicted rate | PR-AUC model | PR-AUC rule |
|---|---|---|---|---|---|
| City hotel | 27,446 | 42.6% | 40.8% | 0.830 | 0.660 |
| **Resort hotel** | 13,173 | **30.8%** | **22.5%** | 0.717 | 0.487 |
| Lead time 0–7 days | 5,776 | 8.7% | 10.3% | **0.236** | 0.132 |
| Direct bookings | 4,622 | 15.5% | 14.3% | **0.286** | 0.241 |
| Aviation crews | 108 | 21.3% | 15.7% | 0.408 | 0.416 |
| Groups | 5,845 | 58.2% | 57.5% | 0.960 | 0.838 |

- **Drift:**
  - the resort's cancellation rate rose from 25% in the training year to 31% in 2017;
  - the model, trained on the past, under-predicts it by 8 points.
  - Fix in use: refit monthly, or add a recent-rate adjustment.
- **Last-minute and direct bookings** are close to unpredictable from these columns: they rarely
  cancel, and when they do it is for reasons the data does not hold.
- **Non-refundable bookings cancel 99.4% of the time.** That runs against intuition. In the data,
  they are mostly Groups and Offline tour-operator bookings at the city hotel, which suggests
  blocks of rooms that are later released. That is our reading, not something the data's authors
  confirm. The model learns the pattern correctly, but it is specific to these two hotels; a hotel
  whose "non-refundable" really means paid would see the opposite.
- **Biggest misses:** bookings with p < 0.1 that cancelled are spread across segments (mostly resort
  travel-agent and direct bookings). There is no single fixable cause.

## 10. Error handling
`python -m hotels.predict bookings.csv` scores new bookings in the raw file's format. Bad input
stops with a one-line message and exit code 2, never a traceback. Recoverable issues print a
warning and scoring continues. Tested in `tests/test_predict.py`.

| Input problem | Behaviour |
|---|---|
| File missing, empty or not a CSV | Error |
| Required columns missing | Error naming the columns |
| Non-numeric or negative numbers (lead time, ADR, guests, …) | Error naming the rows (first 10) |
| Infinite values; `is_repeated_guest` other than 0/1 | Error naming the rows |
| Saved model unreadable or built by an older version of the code | Error with the command to rebuild it |
| Impossible arrival date (e.g. 31 April) or unknown month name | Error naming the rows |
| No saved model | Error with the build commands |
| Columns not known at booking time (e.g. `reservation_status`) present | Warning; ignored |
| Category not seen in training (new agent or segment) | Warning; scored as "other" |
| Zero guests | Warning; scored and flagged in the output |
| Blank `children` | Treated as 0 |

The pipeline also checks its own inputs:
- `hotels.download` fails if the CSV's SHA-256 changes, and a failed download leaves no partial file;
- `hotels.prepare` and `hotels.train` say which command to run when a file is missing;
- a test checks that the headline numbers reproduce from code and data.

## 11. Limitations
- **Two hotels, one country, 2015–17.** The model is a method to refit on a hotel's own data, not a
  model to deploy elsewhere as is.
- **Upper-bound € figures:**
  - every night is assumed full;
  - the walk cost is an assumption;
  - multi-night stays are counted as one night;
  - the eight-month test misses autumn.
- **Some kept inputs may be updated after booking** (special requests, ADR). The "booking time"
  claim is as good as the data's timestamps, which are only the final values.
- **Drift:** totals are under-predicted by 10%. A live system would need monthly refits and
  monitoring of predicted vs actual totals.
- **The stronger no-ML overbooking policy was added after the first test run.** It is labelled as
  post hoc and has no confidence interval.
- **No causal claim about contacting guests:** ranking shows who is likely to cancel, not whether a
  reminder or deposit request would stop them.

## 12. Comparison with published work
Exploratory, run after the headline was fixed (nb04 → `results/published_comparison.csv`). The same
models are rerun with the six post-outcome columns kept and/or a random 75/25 split instead of the
2017 test.

| Setup | LR ROC-AUC / acc. | LightGBM ROC-AUC / acc. |
|---|---|---|
| **Ours: columns dropped, test 2017** | **0.832 / 0.773** | **0.835 / 0.770** |
| Columns dropped, random split | 0.860 / 0.810 | 0.913 / 0.846 |
| Columns kept, test 2017 | 0.889 / 0.796 | 0.893 / 0.805 |
| Columns kept, random split | 0.916 / 0.836 | 0.957 / 0.885 |

- **The two shortcuts together** add about 0.12 ROC-AUC and 11 accuracy points without any gain
  that would show up at booking time.
- **A random split favours LightGBM.** Exact-duplicate group bookings land on both sides, and the
  trees memorise them.
- **[Antonio, de Almeida & Nunes (2019)](https://doi.org/10.1177/1938965519851466), the dataset's authors:**
  - XGBoost on 8 hotels' system data, taken from the bookings log as it stood before check-in or
    cancellation, plus external data that their models did not use.
  - Test on bookings ending after 31 Aug 2017.
  - Test ROC-AUC (their Table 4): city hotel C1 (40% cancellations) 0.86–0.93; resort R1 (26%)
    0.82–0.88; median across the 8 hotels 0.78.
- **Ours:** test ROC-AUC 0.837 (city) and 0.820 (resort). Their point-in-time extraction is what the
  public file lacks.
