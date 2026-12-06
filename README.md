# clinical-trial-risk-predictor

Predicting whether a Phase II/III clinical trial will be **terminated or withdrawn**, using only
information available on the day the trial is registered on ClinicalTrials.gov. The emphasis is
on an honest, leakage-free evaluation: a time-based split, a test set that is held out until
the end, and automated tests that fail if information from the future reaches a feature.

**Headline result (test period: trials registered 2017-2019, n = 4,746, base rate 22.8%):**

| Test evaluation | ROC-AUC [95% CI] | PR-AUC [95% CI] | Precision @ top 10% |
|---|---|---|---|
| Prior (base rate) | 0.500 | 0.228 [0.217-0.240] | 0.246 |
| Round 1: logistic regression incl. outcome counts | 0.620 [0.599-0.639] | 0.318 [0.292-0.344] | 0.379 |
| **Round 2 (final): logistic regression without outcome counts + isotonic calibration** | **0.607 [0.586-0.625]** | **0.291 [0.271-0.312]** | **0.352** |

Round 2 is a declared repeat of the test evaluation. A leakage audit after round 1 found that
outcome-measure counts most likely leak the label; both rounds are reported (see
[Repeated test evaluation](#repeated-test-evaluation)). In practice the 10% of new trials ranked
riskiest are terminated or withdrawn about 1.5 times as often as the average trial. The signal is
modest and stable. It supports prioritising feasibility reviews, not decisions about individual
trials.

---

## Contents

1. [Business problem](#business-problem)
2. [Data and cohort](#data-and-cohort)
3. [Leakage prevention](#leakage-prevention)
4. [Methodology](#methodology)
5. [Results](#results)
6. [Explainability and ablation](#explainability-and-ablation)
7. [Limitations](#limitations)
8. [Reproducing the results](#reproducing-the-results)
9. [Project structure and tests](#project-structure-and-tests)

## Business problem

Roughly one in five Phase II/III trials is terminated or withdrawn before completion. Each one
represents lost investment, patients exposed without an informative result, and delayed
programmes. A sponsor, CRO or portfolio committee that could flag elevated risk **at
registration** could focus feasibility reviews, site selection or recruitment planning where
they matter most.

The model answers: *given what is known when a trial is registered, how likely is it to end as
TERMINATED or WITHDRAWN rather than COMPLETED?* Only fields fixed at registration may be used.
Anything that changes later (enrollment, sites, dates, results) would make the model look
better on historical data than it could ever be in use.

## Data and cohort

Source: the public [ClinicalTrials.gov API v2](https://clinicaltrials.gov/data-api/api), snapshot
of 2026-12-06 (API 2.0.5), downloaded by `ctrp fetch` with pagination, rate limiting, retries and
an on-disk cache with a manifest (`data/`, not committed).

| Step | Trials |
|---|---|
| Interventional, Phase II, II/III or III (Phase I/II excluded), started 2005-2020, any status | 70,179 |
| Started 2005-2018 with a final status (Completed / Terminated / Withdrawn) | 51,507 |
| **Prospectively registered** (registered no later than 1 month after start) | **34,824** |

Target: `y_terminated = 1` for TERMINATED or WITHDRAWN, `0` for COMPLETED (20.9% positive).
Statuses without a known outcome (recruiting, active, suspended, UNKNOWN) are excluded.

**Why the cohort ends with 2018 starts (right-censoring).** Termination rates by start year are
stable at 18-20% for 2008-2016, then rise to 29% for 2020. Over the same years the share of
trials that are still running grows to about 15%. Slow trials that will eventually complete are
missing from recent years, which inflates the apparent risk.

| Start year | Trials with final status | % Terminated/Withdrawn | % still unfinished | UNKNOWN status |
|---|---|---|---|---|
| 2005 | 3,373 | 13.4 | 0.3 | 193 |
| 2008 | 4,090 | 18.6 | 0.7 | 371 |
| 2012 | 3,792 | 19.0 | 1.4 | 529 |
| 2016 | 3,369 | 19.9 | 4.5 | 822 |
| 2018 | 3,298 | 24.5 | 9.5 | 865 |
| 2019 | 3,043 | 26.8 | 13.2 | 986 |
| 2020 | 3,313 | 29.0 | 14.7 | 1,190 |

**Why only prospective registrations.** 51.7% of trials were registered after they started. The
later a trial is registered, the less likely it is to be terminated: 7.8% for registrations more
than 5 years after the start, against 16.9% in the same month. A trial registered years later is
usually already finished, so its record reveals the outcome. Excluding these trials keeps the
cohort to the realistic prediction scenario.

| Registered relative to start | Trials | % Terminated/Withdrawn |
|---|---|---|
| > 12 months before | 1,802 | 41.0 |
| 1-12 months before | 15,635 | 23.1 |
| same month | 17,303 | 16.9 |
| 1-6 months after | 8,027 | 17.2 |
| 1-2 years after | 2,638 | 11.6 |
| > 5 years after | 705 | 7.8 |

## Leakage prevention

The API returns the **current** version of every record, not the version from registration day.
A feasibility spike (`scripts/spike_version_history.py`) showed that the documented API has no
version-history endpoint (HTTP 404). In completed trials the planned primary completion date has
been overwritten with the actual one (235 of 235 in a sample), and so has enrollment (227 of 235).
Most leakage decisions follow from this.

| Risk | Decision |
|---|---|
| Enrollment, sites/countries, completion dates, `whyStopped`, results and last-update fields change after registration (withdrawn trials have enrollment 0) | Never parsed (`FORBIDDEN_API_FIELDS`); a test checks that their values never reach the output |
| A delay target needs the original planned completion date, which has been overwritten | Delay target dropped; only `y_terminated` |
| Retrospective registrations | Excluded from the cohort (see above) |
| The current `start_date` of withdrawn trials is a plan that never happened (registrations > 12 months before start: 41% positive) | No feature derived from `start_date`; it is used for cohort selection only |
| `is_fda_regulated_*` fields were added in 2017; on older records their presence signals a later update | Excluded |
| **Outcome-measure counts**: lists are extended when results are posted, mostly by completed trials | Excluded after an audit (round 2, see below) |
| Sponsor track record could include outcomes not yet known at registration | Point-in-time: another trial counts only if it was registered **and** resolved before the focal trial's registration date (outcome date rounded to the end of its month) |
| Registration year and other dates encode trend and censoring, not risk | No date features |
| Encoders and TF-IDF vocabulary could see future text | Every fitted step lives in one sklearn `Pipeline` fitted on training rows only |
| Selection decisions could peek at the test period | `split_table` only returns the test period with `include_test=True`; `ctrp final` refuses to evaluate it again without `--force --reason` and archives each round |

Enforcement is in code, not only in this document:

- `src/ctrp/features/registry.py` holds a whitelist and a forbidden list. Building a feature
  table with an unregistered or forbidden column raises `LeakageError`.
- `tests/test_leakage.py` includes a **future-invariance test**. It rewrites every outcome and
  every trial registered after a cutoff, and adds new future trials. The features of every
  earlier trial must stay bit-for-bit identical (checked for three cutoffs). A control test
  confirms that changing past outcomes does change them.
- Tests check that TF-IDF and one-hot encoders never learn tokens or categories that appear only
  in later data, and that corrupting every test-period row changes nothing in model selection,
  CV or validation results.

## Methodology

**Time-based split on the registration date** (`first_submit_date`), with one-year embargo gaps.
Outcomes of trials registered shortly before a period are often not yet known within it.

| Set | Registered | Trials | Positive rate | Use |
|---|---|---|---|---|
| Train | 2005-2013 | 21,492 | 20.2% | Fitting; expanding-window CV (validation years 2011, 2012, 2013, each after a 1-year gap) for all model selection |
| *gap* | 2014 | 2,757 | | |
| Validation | 2015 | 2,879 | 21.4% | Calibration; reporting |
| *gap* | 2016 | 2,843 | | |
| Test | 2017-2019 | 4,746 | 22.8% | Final evaluation only |

The median time from registration to final outcome is 2.2-2.7 years (90th percentile 5.5-7
years). The 3-year distance between training and test removes most, but not all, of the
"labels from the future" effect, because all labels come from the 2026 snapshot.

**Features** (7 categorical, 61 numeric, plus eligibility text):

| Group | Count | Examples |
|---|---|---|
| Design | 7 categorical | phase, allocation, intervention model, masking, primary purpose, sponsor class, sex |
| Design and population | 14 | arms, interventions, collaborators, placebo/active comparator arm, DMC, age limits |
| Intervention types | 11 | multi-hot: drug, biological, device, behavioural, ... |
| Therapeutic area | 17 | 15 top-level MeSH disease categories, none, count |
| Eligibility statistics | 16 | inclusion/exclusion item counts, length, flags (ECOG, biomarker, prior therapy, lab thresholds, pregnancy, ...) |
| Eligibility semantics | 50 | TF-IDF (1-2 grams) + truncated SVD, fitted on training data only |
| Sponsor track record | 3 | prior resolved trials, prior terminated trials, smoothed termination rate (point-in-time) |

**Models.** The prior (base rate) is the reference. Two families are tuned on the
expanding-window CV:
- logistic regression: median imputation with missing-value indicators, `log1p`,
  standardisation, `C` grid;
- LightGBM: 20 random configurations; TF-IDF/SVD is fitted once per fold, and this is verified to
  give results identical to the full pipeline.

A rule fixed before any test evaluation picks the family with the higher mean CV PR-AUC.
Calibration (none / sigmoid / isotonic) is compared **out-of-fold** with 5-fold CV inside the
validation period. Scoring a calibrator on the rows it was fitted on would always favour
isotonic. A more complex method must lower the Brier score by more than 0.0005.

**Metrics:** ROC-AUC, PR-AUC (the primary metric at a ~21% base rate), Brier score, ECE,
calibration slope, and precision among the 10% highest-risk trials. All carry 95% percentile
bootstrap confidence intervals.

## Results

### Model selection (final feature set, CV on train, mean ± sd over 3 folds)

| Model | ROC-AUC | PR-AUC | Brier |
|---|---|---|---|
| Prior | 0.500 | 0.204 ± 0.011 | 0.163 |
| **Logistic regression (C = 0.01)** | 0.640 ± 0.004 | **0.306 ± 0.022** | 0.1564 |
| LightGBM (best of 20) | 0.643 ± 0.002 | 0.302 ± 0.021 | 0.1561 |

The rule selected logistic regression. LightGBM was marginally better on the validation year
(ROC-AUC 0.664 vs 0.651), but the differences are well within the uncertainty. With a weak signal
and about 21k training trials, the simpler and more transparent model is the defensible choice.
LightGBM was never evaluated on the test set.

### Calibration (validation 2015, out-of-fold)

| Method | Brier | ECE | Calibration slope | ROC-AUC |
|---|---|---|---|---|
| None | 0.1615 | 0.020 | 0.94 | 0.651 |
| Sigmoid | 0.1614 | 0.023 | 0.99 | 0.651 |
| **Isotonic (selected)** | 0.1608 | 0.011 | 0.80 | 0.642 |

### Test

| Model (round 2) | ROC-AUC | PR-AUC | Brier | ECE | Slope | Precision @ 10% |
|---|---|---|---|---|---|---|
| Prior | 0.500 | 0.228 | 0.1767 | 0.026 | - | 0.246 |
| **Final: logistic regression + isotonic** | **0.607** [0.586-0.625] | **0.291** [0.271-0.312] | 0.1729 | 0.032 | 0.52 | 0.352 |
| Same model without calibration (diagnostic, not selected) | 0.612 [0.592-0.631] | 0.314 [0.289-0.343] | 0.1717 | 0.027 | 0.71 | 0.356 |

![ROC curve](assets/roc_test.png) ![Precision-recall curve](assets/pr_test.png)

![Calibration](assets/calibration_test.png)

**Reading the test result:**

- **Discrimination is modest and lower than in validation** (0.651 to 0.612 before
  calibration). The test trials are 2-4 years later, and right-censoring changes the case mix of
  2017-2018 registrations.
- **The pre-registered calibration rule picked isotonic, and it hurt on the test set.** Isotonic
  regression maps scores onto about a dozen steps (visible in the ROC curve). The resulting ties
  cost ranking quality, and with 2,879 validation trials the steps are noisy (slope 0.52 on test,
  over-confident). The warning sign was already visible on validation: ECE improved, but the slope
  fell to 0.80 and ROC-AUC dropped. In hindsight the rule should also have constrained the slope,
  or preferred sigmoid for a validation set of this size. The selected model is reported as
  chosen. The uncalibrated row is a diagnostic, not a replacement picked on the test set.
- **Under-prediction:** the model learned the training base rate (20.2%), while the test base
  rate is 22.8%. In production this calls for periodic recalibration on recently resolved trials.

### Repeated test evaluation

| | Round 1 | Round 2 (final) |
|---|---|---|
| Features | 7 categorical + 63 numeric + eligibility text, incl. `n_primary_outcomes`, `n_secondary_outcomes` | 7 categorical + 61 numeric + eligibility text (outcome counts removed) |
| Selected model | logistic regression, C = 0.003, no calibration | logistic regression, C = 0.01, isotonic |
| Test ROC-AUC | 0.620 [0.599-0.639] | 0.607 [0.586-0.625] |
| Test PR-AUC | 0.318 [0.292-0.344] | 0.291 [0.271-0.312] |
| Precision @ top 10% | 0.379 | 0.352 |

**Why round 2 exists.** After round 1, the SHAP analysis ranked the number of secondary outcomes
second (more outcomes, lower risk). An audit on the training period, using the results
submission date as a diagnostic only, found the following:
- Trials that later posted results list twice as many secondary outcomes (7.2 vs 3.5).
- Results are posted by 59% of completed trials but only 44% of terminated/withdrawn trials.
- Among trials **without** posted results, whose outcome lists were not touched at results
  submission, the feature has almost no signal (ROC-AUC 0.518, against 0.572 among trials with
  results).

The outcome list of the current record is very likely extended when results are posted. That is
the same kind of leak as enrollment. Removing it was decided because of this audit, not because
of the test score, and `ctrp final --force --reason ...` archived round 1 and recorded the reason
in the round-2 report.

**Reading the difference.** Without calibration the round-2 model scores 0.612 on test, so
removing the outcome counts cost about 0.008 ROC-AUC. That matches the CV estimate of 0.009 and
is the price of not using a leaking feature. The remaining 0.005 comes from the isotonic
calibration choice. (Round 1 was also run a second time to regenerate its figures; all choices
were fixed and the outputs were verified identical.)

## Explainability and ablation

SHAP values are computed exactly, without the `shap` package:
- for the logistic regression, `phi = beta * (z - mean_train(z))` on the transformed features,
  which is what `shap.LinearExplainer` computes;
- for LightGBM, its built-in TreeSHAP.

Tests check local accuracy (base value + sum of SHAP values = logit of the prediction).
One-hot levels, missing-value indicators and the 50 text components are summed per original
feature, which is valid because SHAP values are additive. Explanations use the validation
period, not the test set.

![Feature importance](assets/shap_importance_logreg.png)
![Coefficients](assets/coefficients_logreg.png)

- **Most influential:** eligibility text (LSA components together), the sponsor's point-in-time
  track record (prior terminated and prior resolved trials), sponsor class, allocation, phase
  and number of arms.
- **Directions that make sense in the domain:** non-industry sponsors (`sponsor_class_OTHER`) and
  sponsors with more past terminations carry more risk. Experienced sponsors (more resolved trials),
  Phase III and multi-arm trials carry less.
- Coefficients of correlated one-hot levels (e.g. `allocation_RANDOMIZED` vs `allocation_NA`,
  which overlaps with single-group designs) should not be read in isolation. Attributions
  describe the model, not causal effects.
- **Exploratory comparison with LightGBM** (not the final model): the importance rankings agree
  (Spearman 0.69), and eligibility text ranks first in both.

**Ablation** (logistic regression, expanding-window CV on train only; paired bootstrap 95% CI
over 8,338 pooled out-of-fold predictions):

| Variant | Features dropped | ROC-AUC | PR-AUC | Δ ROC-AUC [95% CI] | Δ PR-AUC [95% CI] |
|---|---|---|---|---|---|
| Full model | 0 | 0.640 | 0.306 | - | - |
| No eligibility text (statistics + LSA) | 17 | 0.636 | 0.301 | -0.004 [-0.012, 0.005] | -0.006 [-0.016, 0.005] |
| No text LSA (TF-IDF/SVD) | 1 | 0.637 | 0.298 | -0.003 [-0.010, 0.005] | -0.008 [-0.018, 0.001] |
| No text statistics | 16 | 0.640 | 0.307 | +0.001 [-0.002, 0.004] | +0.001 [-0.004, 0.005] |
| No sponsor history | 3 | 0.634 | 0.295 | **-0.005 [-0.009, -0.000]** | **-0.010 [-0.017, -0.004]** |
| Eligibility text only | 52 | 0.605 | 0.271 | **-0.034 [-0.045, -0.024]** | **-0.036 [-0.049, -0.023]** |

- **The eligibility text carries signal but adds little beyond the structured fields.** On its
  own it reaches ROC-AUC 0.605. Removing it costs about 0.004, which is not significant, because
  its information largely overlaps with phase, disease area and design. The hand-crafted text
  statistics add nothing beyond the LSA components.
- High SHAP importance and low incremental value are not a contradiction. SHAP shows how much
  the fitted model uses a feature; ablation shows what is lost when it is unavailable.
- **The point-in-time sponsor history is the most valuable engineered feature group**
  (significant on both metrics).

## Limitations

- **No version history.** Fields kept as "fixed at registration" (design, eligibility text, MeSH
  terms derived from the current conditions list) can still have been amended later. This cannot
  be verified with the public API.
- **Labels from one snapshot.** All outcomes come from the 2026 snapshot. The embargo gaps reduce,
  but do not eliminate, the use of outcomes that were unknown at the time of the simulated
  deployment.
- **Selection effects.** Right-censoring still inflates the 2017-2018 base rate. Withdrawn trials
  appear to be under-registered in 2005-2006. Excluding trials with UNKNOWN status (500-1,200 per
  year) may bias the termination rate in either direction.
- **History universe.** Sponsor history only uses downloaded trials (Phase II/III, start
  2005-2018), so it is thin in the early years and ignores other phases.
- **Repeated test use.** The test set was evaluated twice (declared above). Round 2 should be
  read as a slightly optimistic estimate.
- **Modest signal.** ROC-AUC around 0.61 on the test set is useful for prioritisation, not for
  decisions about individual trials. Termination often has causes (funding, strategy, safety
  findings) that are invisible at registration.

## Reproducing the results

Requires Python 3.11+ (developed on 3.12).

```bash
uv venv --python 3.12 && uv pip install -e ".[dev]"
# or: python3.12 -m venv .venv && source .venv/bin/activate && pip install -e ".[dev]"

ctrp estimate                                   # record counts per start year (no bulk download)
ctrp fetch --snapshot-date 2026-12-06           # ~52 API pages, ~450 MB cache in data/raw
ctrp build --snapshot-date 2026-12-06           # cohort + feature table -> data/processed
ctrp baseline --snapshot-date 2026-12-06        # prior + logistic regression (CV + validation)
ctrp final --snapshot-date 2026-12-06           # tuning, calibration, one-time test, figures
ctrp explain --snapshot-date 2026-12-06         # SHAP on validation
ctrp ablation --snapshot-date 2026-12-06        # feature-group ablation on train CV
ctrp plots --snapshot-date 2026-12-06           # redraw figures from saved test predictions
```

The API serves current data, so a new snapshot gives slightly different numbers. The snapshot
date is part of every cache path and file name. All settings (cohort window, split boundaries,
grids, seeds) are in `configs/default.yaml`.

## Project structure and tests

```
configs/default.yaml        cohort, target, split, features, modelling and API settings
scripts/                    Step 0 feasibility spike (version history)
src/ctrp/
  data/                     API client (pagination, rate limit, retries), cache, parser, estimates
  labeling/                 cohort selection and target
  features/                 structured, eligibility text, point-in-time sponsor history,
                            registry (whitelist / forbidden list), preprocessing
  modeling/                 time split, pipelines, tuning, calibration, metrics, final
                            evaluation, explainability, ablation, figures
  cli.py                    `ctrp` command line
tests/                      230 tests, no network access (HTTP mocked with respx)
assets/                     figures used in this README
```

The test suite covers:
- API client: pagination, `totalCount` check, 429/5xx retries with `Retry-After`, cache resume
  and corruption;
- parsing: partial dates, missing modules, forbidden fields;
- cohort and target;
- leakage: registry, future invariance, fit-on-train-only, holdout invariance;
- point-in-time history;
- metrics and calibration (including the honesty of out-of-fold isotonic scoring);
- SHAP local accuracy;
- the CLI end to end on synthetic data.

GitHub Actions runs `ruff check`, `ruff format --check` and `pytest` on Python 3.11 and 3.12.

## License

MIT, see [LICENSE](LICENSE). Data: ClinicalTrials.gov, a public resource of the U.S. National Library of Medicine.
