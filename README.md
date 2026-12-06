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

## Time-based split

The split key is `first_submit_date` (configured in `split` in `configs/default.yaml`):

| Set | Registered | Trials | Positive | Rate |
|---|---|---|---|---|
| Train | 2005-2013 | 21,492 | 4,339 | 20.2% |
| *gap* | 2014 | 2,757 | - | - |
| Validation | 2015 | 2,879 | 617 | 21.4% |
| *gap* | 2016 | 2,843 | - | - |
| Test | 2017-2019 | 4,746 | 1,082 | 22.8% |

107 trials registered before 2005 are not used.

**Limitation of the gaps.** In a real deployment a model trained at time *t* only knows outcomes
resolved before *t*. Here every label is taken from the 2026 snapshot. The median time from
registration to the final outcome is 2.2-2.7 years (90th percentile 5.5-7 years), so the 3-year
distance between the end of training and the start of the test period removes most, but not all,
of this "labels from the future" effect: the slowest training trials resolved after 2017.
The rise of the base rate from 20.2% (train) to 22.8% (test) is mainly the right-censoring
effect described above and is reported, not corrected.

## Features

All features are built by `ctrp build` and validated against a whitelist
(`src/ctrp/features/registry.py`); any forbidden or unregistered column raises `LeakageError`.

| Group | Module | Count | Examples |
|---|---|---|---|
| Categorical | `structured.py` | 7 | phase, allocation, masking, sponsor class, sex |
| Design and population | `structured.py` | 16 | number of arms/outcomes, placebo arm, DMC, age limits |
| Intervention types | `structured.py` | 11 | multi-hot: drug, biological, device, ... |
| Therapeutic area | `structured.py` | 17 | 15 top-level MeSH disease categories, none, count |
| Eligibility statistics | `text.py` | 16 | number of inclusion/exclusion items, length, keyword flags (ECOG, biomarker, prior therapy, lab thresholds, pregnancy, ...) |
| Eligibility semantics | `text.py` | 50 | TF-IDF (1-2 grams) + truncated SVD, fitted on training data only |
| Sponsor track record | `historical.py` | 3 | prior resolved trials, prior terminated, smoothed termination rate |

Decisions:

- **Point-in-time sponsor history.** Another trial counts for a focal trial only if it was
  registered **and** its outcome was known before the focal trial's `first_submit_date`. The
  outcome date is the completion date rounded to the end of its month (or the last update for
  withdrawn trials) and comes from a separate table that is never used as a feature. The
  smoothing prior is the global termination rate, computed with the same point-in-time rule.
- **No "number of prior trials" feature.** The history universe contains only trials that
  later reached a final status, so such a count would depend on future outcomes.
- **History universe is left-truncated:** only downloaded trials (Phase II/III, start
  2005-2018) count, so sponsor history is thin in the early years.
- **`is_fda_regulated_*` excluded.** These fields were introduced in 2017 (79% missing). Their
  presence on older trials signals a post-registration record update.
- **No date features** (registration year, start date): they encode the time trend and
  right-censoring rather than trial risk.
- **Leakage check on real data:** the strongest single feature on the training period
  (`sponsor_term_rate_smoothed`) has a ROC-AUC of 0.58; no single feature is suspiciously
  predictive.

## Baseline results (validation period, test set untouched)

`ctrp baseline --snapshot-date 2026-12-06`. The logistic regression pipeline (median imputation
with missing-value indicators, `log1p`, standardisation, one-hot encoding, TF-IDF + SVD) is a
single sklearn `Pipeline` refitted inside every fold. `C` was chosen by mean PR-AUC over the
expanding-window folds; all values from 0.001 to 1 performed almost identically.

Expanding-window CV on the training period (validation years 2011, 2012, 2013; one-year gap):

| Model | ROC-AUC | PR-AUC | Brier |
|---|---|---|---|
| Prior (base rate) | 0.500 | 0.204 ± 0.011 | 0.163 ± 0.007 |
| Logistic regression (C=0.003) | 0.648 ± 0.005 | 0.320 ± 0.019 | 0.155 ± 0.006 |

Validation period (registered in 2015, n = 2,879, base rate 21.4%), 95% bootstrap CI:

| Model | ROC-AUC | PR-AUC | Brier | ECE | Calibration slope | Precision @ top 10% |
|---|---|---|---|---|---|---|
| Prior | 0.500 | 0.214 [0.200-0.229] | 0.1685 | 0.012 | - | 0.233 |
| Logistic regression | 0.660 [0.636-0.683] | 0.322 [0.293-0.358] | 0.1601 | 0.018 | 1.00 | 0.372 |

The 10% of trials ranked riskiest are terminated or withdrawn 1.7 times as often as the average
trial (37% vs 21%). The model is well calibrated out of the box (slope 1.00, ECE 0.018).
