# Technical notes

How the problem was turned into a prediction task, how models are judged, and what the results rest
on. Written for a data scientist who wants to check or challenge the work.

**Contents**
1. The problem in ML terms
2. Data and cleaning
3. Leakage safeguards
4. Splits
5. Metrics
6. Baselines
7. Models and results
8. Business impact
9. Where it fails
10. Error handling
11. Limitations

---

## 1. The problem in ML terms
| | |
|---|---|
| **Unit** | One booking |
| **Label** | `is_canceled` = 1 |
| **Decision time** | When the booking is made. Every input must be known then |
| **Model output** | The probability that the booking cancels |
| **Action** | Set overbooking per arrival night and flag high-risk bookings for follow-up |

## 2. Data and cleaning
_To do._

## 3. Leakage safeguards
Dropped because they are recorded after the outcome:
- `reservation_status` (Canceled / Check-Out / No-Show) is the label itself;
- `reservation_status_date` is the date of the cancellation or check-out;
- `assigned_room_type` is set at check-in.

Under review: `booking_changes` and `days_in_waiting_list`, which can change after the booking is made.

## 4. Splits
Train on arrivals in 2015–16 (with the last part as validation); test on 2017 arrivals, scored once.

## 5–11
_To do._
