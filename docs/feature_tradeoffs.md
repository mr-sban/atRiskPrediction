# Feature engineering tradeoffs

## Cutoff

`CUTOFF_DAY = 28` (four weeks into the presentation).

**Why day 28.** It is the most commonly used early-warning window in the
OULAD literature, gives every module–presentation at least one due
assessment, and keeps enough VLE signal (~20% of the semester's clicks)
to be informative without leaking most of the term.

**Leakage discipline.**
- VLE features use only `studentVle.date <= 28`.
- Assessment features use only submissions with
  `date_submitted <= 28` — a *stricter* rule than "assessment deadline
  ≤ 28", because late submissions would otherwise leak a score we would
  not have known on day 28.
- Labels come from `studentInfo.final_result`, i.e. end-of-term
  outcomes. Labels are constructed separately from the features and
  never merged into the feature columns before modelling.

**Label definition.** `at_risk = 1` if `final_result ∈ {Fail, Withdrawn}`,
else `0`. This is the standard binary framing for the project.
  
**Prediction cohort.** Students whose `date_unregistration` is on or before
day 28 are excluded from the primary modeling cohort: their withdrawal is
already known at prediction time. Students who withdraw after day 28 remain
positive (`at_risk = 1`), as do students who ultimately fail. Missing
unregistration dates are retained. The optional `--sensitivity` run evaluates
the same models and splits on the all-student cohort, including early
withdrawals, to show how including already-known outcomes changes the metrics.

## Feature families and tradeoffs

### Engagement (from `studentVle` + `vle`)
| Feature | Tradeoff |
|---|---|
| `total_clicks` | Simple but favours high-volume clickers regardless of usefulness. |
| `active_days` | Robust to long inactive gaps; under-rewards intense bursts. |
| `coverage_ratio = active_days / 28` | Consistency measure; goes to zero for non-engaged learners. |
| `mean_clicks_per_active_day` | Mean of total clicks across active calendar days; noisy for students with 1–2 active days. |
| `max_clicks_single_day` | Maximum total clicks across sites on one calendar day; captures cramming but is sensitive to one anomalous day. |
| `clicks_<activity_type>` | Separates qualitatively different behaviours (content vs. forum vs. quiz); adds dimensionality. Tree models handle it; linear models may need regularisation. |

### Forum (proxy)
No true forum-post table exists in OULAD — only click-level interactions.
`forum_clicks` and `forum_active_days` therefore measure *reading +
interaction with forum-like resources*, not posting. This is a dataset
limitation, not a pipeline flaw. Activity types considered "forum-like"
are controlled by `FORUM_ACTIVITY_TYPES` in `src/features.py`; after
inspecting `vle.activity_type` in notebook 01, we use `forumng`.

### Early assessment (from `assessments` + `studentAssessment`)
| Feature | Tradeoff |
|---|---|
| `early_mean_score` | Captures performance; missing for non-submitters and median-imputed within each training fold. |
| `early_min_score` | Penalises one bad early result; sensitive to a single outlier. |
| `early_max_score` | Captures best-case performance. |
| `early_submitted` | Submission *behaviour* is itself a strong risk signal. |
| `early_submission_rate` | Normalises across modules with different assessment counts. |
| `early_missing` | Explicit missingness signal. |

We did **not** use assessment `weight` in `early_mean_score` because unweighted mean is straightforward to interpret, while weighting scores would make the feature reflect each assessment's final-grade contribution. Comparing weighted and unweighted scores would be a useful sensitivity check.

### Demographics (from `studentInfo`)
Static and available at registration, so they do not introduce future information. They are included as predictors but raise fairness concerns; subgroup performance has not been evaluated. Categorical columns are imputed and one-hot encoded inside a scikit-learn `ColumnTransformer` fitted on each training fold.

## Missingness decisions (Week 9)

- **Zero VLE / forum activity** → count features filled with `0`. This is
  a real signal (a student who never clicked), not a data problem.
- **Zero early submissions** → score features (`early_mean_score`,
  `early_min_score`, `early_max_score`) remain `NaN` in the feature matrix;
  numeric median imputation and missing-value indicators are fitted within
  each training fold.
- **Missing demographics** (`highest_education`, `imd_band`) → left as
  `NaN`; the modeling pipeline imputes categorical values with the most
  frequent training-fold category before one-hot encoding.
- **Withdrawals known by day 28** → excluded from the primary cohort;
  later withdrawals remain at-risk. The all-student sensitivity run includes
  early withdrawals for comparison.
