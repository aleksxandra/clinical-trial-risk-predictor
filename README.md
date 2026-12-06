# clinical-trial-risk-predictor

Predict the risk that a Phase II/III interventional clinical trial is **terminated or withdrawn**,
using only information that is fixed at (or before) registration time, so that the model could
have been used in practice on the day a trial is registered.

> Work in progress. Roadmap: data client + cache, parsing, cohort/target, features, time-based
> split, LightGBM + calibration, SHAP.

## Target

`y_terminated = 1` if `overallStatus` is `TERMINATED` or `WITHDRAWN`, `0` if `COMPLETED`.
Trials in any other status (recruiting, unknown, suspended, ...) are excluded because their
outcome is not yet known.

## Data Limitations & Leakage Prevention

ClinicalTrials.gov API v2 returns the **current** version of each record, not the version from
registration day. A feasibility spike (`scripts/spike_version_history.py`, API 2.0.5, sample of
300 Phase II/III trials started 2012-2014) showed:

| Check | Result |
|---|---|
| Documented history endpoint (`/studies/{nct}/history`) | HTTP 404, does not exist |
| Internal history endpoints (`/api/int/...`) | Not documented, HTTP 403 to normal clients; not used |
| `primaryCompletionDate` type for completed trials | `ACTUAL` in 235/235: the original plan is overwritten |
| Enrollment type | `ACTUAL` in 227/235 completed, 48/48 terminated, 17/17 withdrawn |

Consequences:

- **Delay as a target is not feasible.** The original planned completion date cannot be
  recovered, so there is no `y_delayed` / combined risk target.
- **Dropped features:** current `enrollmentInfo.count`, all actual dates, planned duration derived
  from current dates, and current `locations` (site count / countries). For terminated and
  withdrawn trials these reflect what happened after registration (withdrawn trials typically
  have enrollment 0), i.e. they leak the label.
- **Also excluded:** `overallStatus` (as a feature), `whyStopped`, results, `lastUpdate*` fields.
- **Kept:** design fields (phase, allocation, masking, intervention model, primary purpose, arms),
  sponsor class, intervention types, age/sex criteria, therapeutic area (MeSH), outcome counts and
  eligibility text. These are assumed to change rarely after registration. This assumption cannot
  be verified without version history and is a known limitation.
- **Derived MeSH terms:** `mesh_terms` / `mesh_ancestors` come from the API's `derivedSection`,
  which the server computes from the *current* conditions list. They are assumed to be stable
  after registration; this cannot be verified without version history.
- **Point-in-time sponsor history:** sponsor termination rates use only trials that finished
  before the focal trial's first-submit date.
- **Evaluation:** time-based split by first-submit date, with a gap between train/validation/test.

## Cohort EDA: right-censoring and selection effects

Counts per start year come from `ctrp estimate` (API snapshot of 2026-12-06; Phase II, II/III and
III interventional trials; 2005-2020 shown for diagnosis).

| Start year | Trials with final status | % Terminated/Withdrawn | % still unfinished | UNKNOWN |
|---|---|---|---|---|
| 2005 | 3373 | 13.4 | 0.3 | 193 |
| 2008 | 4090 | 18.6 | 0.7 | 371 |
| 2012 | 3792 | 19.0 | 1.4 | 529 |
| 2016 | 3369 | 19.9 | 4.5 | 822 |
| 2018 | 3298 | 24.5 | 9.5 | 865 |
| 2019 | 3043 | 26.8 | 13.2 | 986 |
| 2020 | 3313 | 29.0 | 14.7 | 1190 |

- **Right-censoring (decision: cohort ends with 2018 starts).** The termination rate is stable at
  18-20% for 2008-2016 and then climbs to 29% for 2020 starts, in step with the share of trials
  that are still running (up to ~15%). Slow trials that would eventually complete are not yet in
  the data, which inflates the apparent risk. Starts after 2018 are therefore excluded. Even for
  2017-2018 (7-10% unfinished) the positive rate is somewhat inflated, so the test-period base
  rate will be higher than in training; this is reported rather than corrected.
- **2005-2006 starts.** The rate (13-17%) is lower than in later years and only 40 Withdrawn
  trials exist for 2005 versus ~180 for 2012. Registration of withdrawn trials was probably
  less complete early on, so labels from these years may under-count risk. Treated as a known
  data-quality limitation; the training window may be shortened in a sensitivity analysis.
- **UNKNOWN status is excluded.** These trials (status not verified for >2 years; 500-1200 per
  start year) have no known outcome. If they were stopped silently more often than completed,
  the termination rate is under-estimated; if the opposite, over-estimated. The direction of
  this selection bias cannot be determined from the public data.

## Registration timing (prospective registrations only)

`first_submit_date` of the downloaded trials reaches 2026 although all starts are before 2019:
51.7% of trials were registered after their start date. Termination rate by registration timing
(start 2005-2018, 51,507 trials with a final status):

| Registered relative to start | Trials | % Terminated/Withdrawn |
|---|---|---|
| > 12 months before | 1,802 | 41.0 |
| 1-12 months before | 15,635 | 23.1 |
| same month | 17,303 | 16.9 |
| 1-6 months after | 8,027 | 17.2 |
| 6-12 months after | 2,788 | 15.2 |
| 1-2 years after | 2,638 | 11.6 |
| 2-5 years after | 2,609 | 8.9 |
| > 5 years after | 705 | 7.8 |

Consequences and decisions:

- **Retrospective registrations are excluded** (`first_submit_date <= start_date + 1 month`,
  `cohort.max_registration_lag_months`). A trial registered years after its start is mostly
  finished by then, so its record already reveals the outcome and it is not a realistic
  prediction scenario. This removes 16,683 trials; **34,824 remain** (20.9% positive:
  27,542 Completed, 5,541 Terminated, 1,741 Withdrawn).
- **The time-based split uses `first_submit_date`**, the moment a prediction would actually be
  made, not the start date.
- **No feature may be derived from the current `start_date`** (e.g. registration lag, planned
  duration). For Withdrawn trials the start date is only a plan that never happened, and the
  >12-months-before group (41% positive) is largely such trials, so such a feature would encode
  the label. `start_date` is used for cohort selection only.
- **Residual risk:** the selection rule itself uses the current start date, which for a few
  trials may have been edited after registration. This cannot be checked without version history.
