---
title: "Which Hotel Bookings Will Cancel?"
date: 2026-12-02
url: /
draft: false
summary: "Predicting hotel booking cancellations from public data, compared with no-ML baselines and tested once on eight held-out months."
ShowToc: true
build:
  publishResources: false
---

About a third of hotel bookings are cancelled. Hotels respond by overbooking and by following up with risky bookings. Both depend on knowing which bookings will cancel. This project predicts that probability at the moment a booking is made, using public data from two hotels in Portugal. Code and data: [github.com/linyutian/hotel-cancellations](https://github.com/linyutian/hotel-cancellations).

## Key Findings

Test period January – August 2017 (40,619 bookings), scored once, with the model and rule fixed in advance:

- **The model ranks risk far better than a no-ML rule:** PR-AUC 0.80 [95% CI 0.77, 0.83] vs 0.62 for the rule and 0.39 for a random order.
- **Its flags are more often right:** when both flag the same 5,553 bookings, 95% of the model's flags cancel, against 82% of the rule's.
- **Contacting the riskiest 20% of bookings finds 45% of all cancellations**, against 37% with the rule.
- **Overbooking costs about €325k less over eight months** than overbooking by the historical cancellation rate (€359k vs €684k). This is an upper bound under stated assumptions (Section 7).
- **It fails where behaviour shifts.** It under-predicts the resort hotel, whose cancellation rate rose in 2017, and it barely ranks last-minute bookings.

## 1. The Problem and the No-ML Baseline

The decision-maker is a hotel's **revenue manager**, who needs two answers. Which bookings should be contacted for a reminder or a deposit request? How many extra rooms can be sold tonight? Overbook too little and rooms sit empty; overbook too much and guests are "walked" to another hotel at the hotel's expense.

Hotels can do this without AI:
- **Historical rate:** expect last year's share of cancellations every night (41% at the city hotel, 26% at the resort).
- **Rule of thumb:** flag a booking with a non-refundable deposit, a past cancellation, or a lead time over 330 days. The threshold was fitted on the training year to give the rule its best chance.

Both treat every flagged or unflagged booking the same. Risk depends on many facts at once: lead time, channel, travel agent, deposit, season, price, special requests. A model learns each fact's weight from 78,589 past bookings and gives every booking its own probability. That probability can be ranked (who to contact) or summed per night (how far to overbook).

## 2. Data and Leakage Checks

**Source:** [Hotel Booking Demand](https://doi.org/10.1016/j.dib.2018.11.126) (Antonio, Almeida & Nunes, 2019, *Data in Brief*, CC BY 4.0). It holds 119,390 anonymised bookings at a Lisbon city hotel and an Algarve resort hotel, arrivals July 2015 – August 2017. Removing zero-guest bookings and two impossible prices leaves 119,208.

The data was exported after each stay, so some columns were filled in after the outcome. A booking-time fact should not split cancelled from kept bookings almost perfectly. Six columns failed that test and were dropped:

| Column | What gives it away |
|---|---|
| Reservation status and its date | The label itself |
| Parking spaces | Bookings with a parking space cancel **0%** of the time: it is recorded on arrival |
| Assigned room type | Set at check-in |
| Country | Portugal 57% vs others 24%; probably confirmed at check-in |
| Booking changes | Can change up to arrival |

## 3. Inputs, Output and Splits

- **Input:** 23 facts known at booking time:
  - hotel, lead time, arrival month and weekday, nights;
  - guests, meal plan, room type;
  - market segment, channel, travel agent;
  - deposit type, customer type;
  - past cancellations and stays;
  - waiting-list days, price per night, special requests.
- **Output:** the probability that the booking cancels.
- **Label:** cancelled or no-show (38.7% of 2017 bookings).

| Set | Arrivals | Bookings | Use |
|---|---|---|---|
| Training | Jul 2015 – Jun 2016 | 49,107 | Fit models and the rule |
| Validation | Jul – Dec 2016 | 29,482 | Choose the model |
| **Test** | **Jan – Aug 2017** | **40,619** | **Scored once** |

The split is by date because a hotel learns from the past and predicts the future. A random split would put copies of the same group booking on both sides.

## 4. Model Choice

On the validation half-year, **logistic regression** and **LightGBM** (gradient-boosted trees) tie at PR-AUC 0.799 (difference −0.0001, 95% CI −0.008 to +0.009). The rule scores 0.599.

LightGBM is usually stronger on tabular data because it finds interactions on its own; here they add nothing. Logistic regression was chosen because, at equal accuracy:
- **its probabilities are closer to reality** (Brier score 0.154 vs 0.162), which matters when they are summed for overbooking;
- **it trains in about a second;**
- **its reasons can be read:** a non-refundable deposit, past cancellations and certain travel agents raise risk.

## 5. Evaluation

- **Held out:** the chosen model was refit on 2015–16 and scored once on 2017. Nothing from 2017 shaped any choice.
- **PR-AUC (main):** how well the ranking puts cancellations at the top. A random order scores 0.387.
- **Same workload:** the model gets as many flags as the rule, and the two are compared on precision and recall.
- **Calibration and euros:** overbooking sums the probabilities, so totals matter as well as ranking.
- **Uncertainty:** 95% intervals from resampling whole arrival weeks.
- **Not accuracy:** predicting "nobody cancels" is 61% accurate and useless.

## 6. Results

| Ordering (2017) | PR-AUC [95% CI] | Cancellations found in the riskiest 20% |
|---|---|---|
| Random order | 0.387 | 20% |
| No-ML rule | 0.621 [0.573, 0.669] | 37% |
| **Model** | **0.800 [0.771, 0.825]** | **45%** |
| Perfect hindsight | 1.000 | 52% |

![Share of 2017 cancellations found when contacting bookings riskiest first. After 20% of bookings, the model has found 45%, the rule 37%, random order 20% and perfect hindsight 52%.](capture-curve.png)

- **Same workload:** flagging the same 5,553 bookings, the model is right 94.6% of the time vs 81.6% for the rule (gap +9 to +17 points). It catches 33% of all cancellations vs 29%.
- **Beyond the easy case:** with non-refundable bookings removed, the model still leads, at 0.61 vs 0.39. LightGBM, scored for transparency only, matches the model (0.799).

## 7. Business Impact: Overbooking

For each hotel and night, the hotel overbooks by the expected number of cancellations:

| Policy (Jan – Aug 2017) | Empty rooms | Walked guests | Cost |
|---|---|---|---|
| No overbooking | 15,734 | 0 | €1,872k |
| Historical rate per hotel (no ML) | 2,682 | 1,776 | €684k |
| Historical rate per hotel and deposit type (no ML, added after the first test run) | 2,573 | 686 | €456k |
| **Model** | **2,062** | **493** | **€359k** |

![Cost of empty rooms plus walked guests, January to August 2017: no overbooking €1,872k, historical rate €684k, model €359k.](overbooking-cost.png)

- **Saving:** the model saves **€325k** vs the historical rate (95% CI €255k – €405k). Against the stronger, post-hoc no-ML policy it saves €97k.
- **Why:** cancellations cluster in group blocks on particular nights. A flat rate spreads them evenly; the model's forecast moves with the bookings on the books. Its average error is 5.3 rooms a night, against 9.2 for the flat rate.
- **Assumptions:**
  - an empty room costs the night's rate, and a walked guest costs **2×** (saving €264k at 1.5×, €446k at 3×);
  - every night is full, since the data has no room counts, so the figures are **upper bounds**.

## 8. Where It Fails

| Group (2017) | Actual rate | Predicted | PR-AUC model | PR-AUC rule |
|---|---|---|---|---|
| City hotel | 42.6% | 40.8% | 0.83 | 0.66 |
| Resort hotel | 30.8% | 22.5% | 0.72 | 0.49 |
| Booked 0–7 days ahead | 8.7% | 10.3% | 0.24 | 0.13 |
| Direct bookings | 15.5% | 14.3% | 0.29 | 0.24 |

![Monthly cancellation rate by hotel, July 2015 to August 2017. The resort hotel's rate rises from about 16% in January 2017 to 39% by August.](cancel-rate-by-month.png)

- **Drift:** the resort's cancellation rate rose from 25% to 31%, and the model, trained on the past, misses it. Overall it under-predicts 2017 cancellations by 10%. In use it needs monthly refits.
- **Last-minute and direct bookings** rarely cancel, and when they do, the reason is not in the data.
- **Non-refundable bookings cancel 99% of the time.** They are mostly group and tour-operator blocks, probably released when unsold. The model learns this for these two hotels, but it would not transfer to a hotel where "non-refundable" means paid.

## 9. Error Handling

`python -m hotels.predict bookings.csv` scores new bookings. Bad input stops with a one-line message and exit code 2; recoverable issues print a warning and scoring continues. Every case below is covered by a test.

| Input | Behaviour |
|---|---|
| Missing, empty or unreadable file; missing columns | Error naming the problem |
| Text or negative numbers; impossible dates (31 April) | Error naming the rows |
| No trained model | Error with the command to build it |
| Post-stay columns (e.g. reservation status) included | Warning; ignored, so they cannot leak |
| Unseen travel agent or segment | Warning; scored as "other" |
| Zero guests | Warning; scored and flagged |

The data step also refuses a file whose SHA-256 hash has changed, and a test checks that the published numbers reproduce.

## 10. Limitations

- **Two hotels, one country, 2015–17:** this is a method to refit on a hotel's own data, not a ready model.
- **Upper-bound euros:** every night is assumed full, the walk cost is assumed, and each booking counts for one night.
- **Final values only:** special requests and price may have been updated after booking.
- **One baseline added late:** the stronger no-ML overbooking policy came after the first test run, and it is labelled as such.
- **Prediction, not cause:** the model says who is likely to cancel, not whether a reminder would change that.

## Reproduce

```bash
git clone https://github.com/linyutian/hotel-cancellations.git && cd hotel-cancellations
uv venv --python 3.14 && source .venv/bin/activate   # macOS: brew install libomp
uv pip install -r requirements-lock.txt && uv pip install -e . --no-deps
python -m hotels.prepare && pytest                   # 19 tests, incl. the headline check
```

The data is in the repository and every result is deterministic. The [README](https://github.com/linyutian/hotel-cancellations#reproduce) maps each number and figure to its notebook; the full method is in [TECHNICAL.md](https://github.com/linyutian/hotel-cancellations/blob/main/TECHNICAL.md).
