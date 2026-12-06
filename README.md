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

## Final model and one-time test evaluation

`ctrp final --snapshot-date 2026-12-06`. Every choice was fixed before the test period was read:
model family and hyperparameters by mean CV PR-AUC on the training folds, the calibration
method on the validation period. The CLI refuses to run a second time without `--force`.

**Model selection (expanding-window CV on train, mean ± sd over 3 folds):**

| Model | ROC-AUC | PR-AUC | Brier |
|---|---|---|---|
| Logistic regression (C=0.003) | 0.648 ± 0.006 | **0.320 ± 0.023** | 0.1550 |
| LightGBM (best of 20 random configurations) | 0.653 ± 0.009 | 0.314 ± 0.038 | 0.1548 |

The pre-registered rule (highest mean CV PR-AUC) selected **logistic regression**. LightGBM
scored slightly higher on the validation year (ROC-AUC 0.670 vs 0.660, PR-AUC 0.329 vs 0.322),
but it was less stable across folds and the difference lies well inside the uncertainty. With a
weak signal and ~21k training trials, the simpler model is the defensible choice. LightGBM was
not evaluated on the test set, so the test result is not a best-of-two pick.

**Calibration (validation period, scored out-of-fold with 5-fold CV inside 2015):**

| Method | Brier | ECE | Calibration slope | PR-AUC |
|---|---|---|---|---|
| None | 0.1601 | 0.018 | 1.00 | 0.322 |
| Sigmoid (Platt) | 0.1601 | 0.018 | 0.99 | 0.321 |
| Isotonic | 0.1604 | 0.010 | 0.81 | 0.309 |

No method improved the Brier score, so **no recalibration** is applied. Isotonic lowered ECE but
made predictions over-confident (slope 0.81) and lost ranking quality. Scoring out-of-fold matters:
fitted and scored on the same rows, isotonic regression would always look best.

**Test period (registered 2017-2019, n = 4,746, base rate 22.8%), 95% bootstrap CI:**

| Model | ROC-AUC | PR-AUC | Brier | Precision @ top 10% |
|---|---|---|---|---|
| Prior (base rate) | 0.500 | 0.228 [0.217-0.240] | 0.1767 | 0.246 |
| **Logistic regression** | **0.620 [0.599-0.639]** | **0.318 [0.292-0.344]** | **0.1712** | **0.379** |

![ROC curve](assets/roc_test.png) ![Precision-recall curve](assets/pr_test.png)
![Calibration](assets/calibration_test.png)

**Reading the test result:**

- **Useful but modest signal.** The 10% of trials ranked riskiest are terminated or withdrawn
  1.7 times as often as the average trial (37.9% vs 22.8%), and PR-AUC is 1.4 times the base
  rate. That supports risk-based prioritisation (e.g. closer feasibility review), not decisions
  about individual trials.
- **Discrimination dropped from validation to test** (ROC-AUC 0.660 to 0.620). Part of this
  is expected drift over 2-4 years. Part is the right-censoring shift: test-period trials still
  running in 2026 are missing, which changes the case mix.
- **Systematic under-prediction on the test set.** The mean prediction is 20.3% against an
  observed 22.8%, almost every calibration bin lies above the diagonal, and the calibration slope
  is 0.76. The model learned the training base rate (20.2%), while the test base rate is higher
  (largely the censoring effect). In production this calls for periodic recalibration on the
  most recent resolved trials. This was diagnosed after the test evaluation and deliberately
  **not** corrected on the test set.

## Explainability (validation period; the test set is not reused)

`ctrp explain --snapshot-date 2026-12-06`. SHAP values are computed exactly, without the `shap`
package: for the logistic regression `phi = beta * (z - mean_train(z))` on the transformed
features (what `shap.LinearExplainer` computes), for LightGBM its built-in TreeSHAP. Tests check
local accuracy (base value + sum of SHAP values = logit of the prediction). Attributions of
one-hot levels, missing-value indicators and the 50 text components are summed per original
feature, which is valid because SHAP values are additive.

![Feature importance](assets/shap_importance_logreg.png)
![Coefficients](assets/coefficients_logreg.png)

- **Most influential:** eligibility text (LSA components together), number of secondary outcomes,
  the sponsor's point-in-time track record, sponsor class, number of arms and phase.
- **Directions that make sense in the domain:** academic and other non-industry sponsors
  (`sponsor_class_OTHER`) and sponsors with more past terminations carry more risk; Phase III,
  healthy-volunteer and infectious-disease trials carry less.
- **Caveats:** coefficients of correlated one-hot features (e.g. `allocation_RANDOMIZED` vs
  `allocation_NA`, which overlaps with single-group designs) should not be read in isolation.
  The attributions describe the model, not causal effects.
- **Exploratory comparison with LightGBM (not the final model):** the importance rankings agree
  (Spearman 0.73). Eligibility text and secondary outcomes rank first and second in both models.

## Ablation (expanding-window CV on the training period only)

`ctrp ablation --snapshot-date 2026-12-06`. Each variant is refitted on every fold. The delta is
relative to the full model, with a 95% paired bootstrap CI over the pooled out-of-fold
predictions (8,338 trials).

| Variant | Features dropped | ROC-AUC | PR-AUC | Δ ROC-AUC [95% CI] | Δ PR-AUC [95% CI] |
|---|---|---|---|---|---|
| Full model | 0 | 0.648 | 0.320 | - | - |
| No eligibility text (stats + LSA) | 17 | 0.643 | 0.316 | -0.006 [-0.014, 0.002] | -0.005 [-0.015, 0.005] |
| No text LSA (TF-IDF/SVD) | 1 | 0.644 | 0.313 | -0.004 [-0.011, 0.003] | -0.008 [-0.017, 0.001] |
| No text statistics | 16 | 0.649 | 0.320 | +0.000 [-0.002, 0.003] | +0.001 [-0.003, 0.005] |
| No sponsor history | 3 | 0.644 | 0.310 | -0.004 [-0.008, 0.001] | **-0.009 [-0.016, -0.003]** |
| No outcome counts | 2 | 0.639 | 0.306 | **-0.009 [-0.014, -0.004]** | **-0.014 [-0.020, -0.007]** |
| Eligibility text only | 54 | 0.606 | 0.271 | **-0.042 [-0.053, -0.031]** | **-0.048 [-0.064, -0.035]** |

- **The eligibility text carries signal but adds little on top of the structured features.**
  On its own the text reaches ROC-AUC 0.606. Removing it costs only 0.006, which is not
  significant: most of its information overlaps with structured fields (phase, disease area,
  design). The hand-crafted text statistics add nothing beyond the LSA components. A high SHAP
  importance (text is first) and a low incremental value are not a contradiction: SHAP shows how
  much the fitted model uses a feature, ablation shows what is lost when it is unavailable.
- **The point-in-time sponsor history adds significant PR-AUC** (+0.009).

## Suspected leakage: outcome counts

`n_secondary_outcomes` is the second most important feature (more secondary outcomes means lower
risk) and the only feature group whose removal costs significant ROC-AUC. A diagnostic on the
training period (using the results submission date from the status module, analysis only)
suggests that part of this signal is post-registration information:

- Trials that later posted results list twice as many secondary outcomes (7.2 vs 3.5), and
  results are posted by 59% of completed but only 44% of terminated/withdrawn trials.
- Among trials **without** posted results, whose outcome lists were not touched at results
  submission, `n_secondary_outcomes` has almost no signal (ROC-AUC 0.518). Among trials with
  results it has more (0.572).

The current record's outcome list is probably extended or restructured when results are posted,
which mostly happens for completed trials. That is a label leak of the same kind as enrollment.
It is not conclusive: well-run (often industry) trials may both register more outcomes and
post results. The features were kept in the reported model because this was found after the
one-time test evaluation.
