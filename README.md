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
