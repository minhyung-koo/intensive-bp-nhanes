# Eligibility for intensive blood pressure trials among US adults

This study estimates how many US adults met the eligibility criteria for SPRINT, ESPRIT or BPROAD that could be assessed in NHANES 2013–March 2020. It also compares adults newly eligible under the later trials with those eligible for SPRINT.

## Reproduce the analysis

Use Python 3.12 in a virtual environment. From the repository root, install the pinned dependencies and place the [NHANES files](#nhanes-files) in `data/`. The three scripts run in the order shown.

```bash
python -m pip install -r requirements.txt
python build_cohort.py data/ --output nhanes_cohort.csv
python classify_trials.py
python analyze.py
```

| Script | Local output |
| --- | --- |
| [build_cohort.py](build_cohort.py) | `nhanes_cohort.csv` with clinical measures, survey variables and cohort indicators |
| [classify_trials.py](classify_trials.py) | `nhanes_trial_eligibility.csv` with trial decisions, reasons and sequential groups |
| [analyze.py](analyze.py) | 18 aggregate CSVs in `results/`, including observed estimates, sensitivity analyses and validation checks |

The analysis runs 20 imputations with three workers by default. Use `python analyze.py --workers 1` to reduce memory use. To retain an earlier run, choose a different directory with `--output results/replication`. Participant files and generated results stay local.

## NHANES files

Download the public SAS transport files from the CDC releases below. Keep all 51 files in one directory with their original filenames. The combined pre-pandemic release already includes 2017–2018.

| Release | File pattern | Blood pressure file |
| --- | --- | --- |
| [2013–2014](https://wwwn.cdc.gov/nchs/nhanes/continuousnhanes/default.aspx?BeginYear=2013) | `MODULE_H.XPT` | `BPX_H.XPT` |
| [2015–2016](https://wwwn.cdc.gov/nchs/nhanes/continuousnhanes/default.aspx?BeginYear=2015) | `MODULE_I.XPT` | `BPX_I.XPT` |
| [2017–March 2020](https://wwwn.cdc.gov/nchs/nhanes/continuousnhanes/default.aspx?Cycle=2017-2020) | `P_MODULE.XPT` | `P_BPXO.XPT` |

Each release requires its blood pressure file and the following 16 modules.

- Demographics and examinations — `DEMO`, `BMX`
- Laboratory measures — `GHB`, `TCHOL`, `HDL`, `BIOPRO`, `ALB_CR`
- Questionnaires and prescriptions — `BPQ`, `DIQ`, `MCQ`, `SMQ`, `ALQ`, `KIQ_U`, `HUQ`, `HIQ`, `RXQ_RX`

<details>
<summary>Alternative input using a merged participant CSV and prescription CSV</summary>

Use one row per `survey_cycle` and `SEQN` in the participant file, with NHANES column names or `MODULE__FIELD` names. The `rx_records_json` column contains each participant’s RXQ_RX records as a JSON array without the two keys. The prescription CSV contains the corresponding rows with both keys, including responses indicating no prescription use. Retain the original within-cycle row order for donor matching.

```bash
python build_cohort.py nhanes_master.csv nhanes_medications_raw.csv --output nhanes_cohort.csv
python classify_trials.py
python analyze.py nhanes_trial_eligibility.csv nhanes_medications_raw.csv
```

The first command compares the embedded prescription records with the prescription CSV. The last command uses the same CSV for the exploratory imputation of unresolved medication information.

</details>

## Study populations

Both participant files retain all 35,706 interviewees. The cohort indicators define nested domains. Counts are unweighted.

| Indicator | Criteria within the preceding population | Participants |
| --- | --- | ---: |
| `mec` | Completed examination with positive examination weight | 33,657 |
| `primary_cohort` | Age ≥18 years, valid systolic and diastolic blood pressure, no confirmed pregnancy | 19,109 |
| `htn_cohort` | Mean SBP ≥130 mm Hg, mean DBP ≥80 mm Hg or self-reported current antihypertensive treatment | 9,690 |
| `secondary_cohort` | Age 30–79 years, no established cardiovascular disease and valid PREVENT 10-year total cardiovascular risk ≥7.5% | 2,915 |
| `secondary_sbp_ge120` | SBP ≥120 mm Hg, for descriptive analyses only | 2,534 |

## Interpreting eligibility

For primary cohort members, trial status is `1` for eligible, `0` for ineligible and blank for indeterminate. A confirmed failure establishes ineligibility even if another criterion is unknown. Trial fields remain blank outside the primary cohort. The `OMITTED` list in [classify_trials.py](classify_trials.py) identifies criteria unavailable in NHANES.

| Sequential group | Definition | Adults |
| --- | --- | ---: |
| G1 | Eligible for SPRINT | 1,417 |
| G2 | Ineligible for SPRINT and eligible for ESPRIT | 1,211 |
| G3 | Ineligible for SPRINT and ESPRIT and eligible for BPROAD | 67 |
| G4 | Ineligible for all three trials | 16,025 |
| Unassigned | Insufficient information to assign G1–G4 | 389 |

Cumulative eligibility counts each adult once, at the first trial with confirmed eligibility. The gain after SPRINT includes 1,290 adults. Of these, 12 had indeterminate SPRINT status. The pooled newly eligible group requires confirmed SPRINT ineligibility and therefore includes 1,278 adults.

## Results

Start with `results/cumulative.csv` for eligibility and `results/gain.csv` for paired changes. In these files, `n` is the unweighted count, `estimate` is the weighted estimate in the indicated unit, and `lo` and `hi` are 95% confidence limits. US population counts in `us_estimate` are in millions. Absolute gains are in percentage points.

| CSV files in `results/` | Contents |
| --- | --- |
| `single`, `overlap`, `pattern`, `cumulative`, `gain` | Individual trials, intersections, all 27 decision patterns and incremental coverage |
| `group`, `profile`, `contrast`, `sbp` | Group sizes, characteristics, newly eligible minus G1 and SBP by prescription ingredient count |
| `reasons` | Overlapping failures and unknowns among 1,320 guideline cohort members in G4 |
| `rx_sensitivity` | Changes in cohort membership and eligibility under a prescription-based treatment definition |
| `mi_comparison`, `mi_pooled`, `mi_draws` | Comparison of observed and imputed eligibility, pooled estimates and individual imputation estimates |
| `missingness`, `mi_trace`, `extended_audit`, `checks` | Missingness by cycle and population, imputation diagnostics and validation results |

<details>
<summary>Methods, source files and reproducibility checks</summary>

### Measurements and trial criteria

Average valid systolic and diastolic readings separately without rounding. Count distinct systemic antihypertensive ingredients in the 30-day prescription inventory after splitting combination products. Trial entry uses these ingredient counts. For incomplete records, evaluate feasible counts from the confirmed minimum. Medication summaries distinguish zero from an unknown count.

Self-reported treatment enters the primary hypertension definition and the [Framingham](https://pubmed.ncbi.nlm.nih.gov/18212285/) and [PREVENT](https://pubmed.ncbi.nlm.nih.gov/37947085/) risk equations. PREVENT uses the [2021 CKD-EPI creatinine equation](https://pubmed.ncbi.nlm.nih.gov/34554658/). Values outside the model range leave the risk score missing. The separate prescription sensitivity analysis replaces only the treatment input and recalculates all affected classifications.

### Survey estimation

[estimates.py](analysis/estimates.py) defines the domains and estimands. [survey.py](analysis/survey.py) implements Taylor linearization, t intervals and pooling. The [pooled examination weights](https://wwwn.cdc.gov/nchs/nhanes/tutorials/weighting.aspx) apply factors of 2/7.2 to each two-year release and 3.2/7.2 to the combined release. The design retains 109 primary sampling units nested in 54 strata. Domain estimates assign zero contributions outside each domain. Relative gains use confirmed eligibility at the preceding stage as the denominator.

### Sensitivity analyses

The observed analysis retains indeterminate eligibility. [sensitivity.py](analysis/sensitivity.py) compares treatment definitions and summarizes the following imputation analyses.

1. [Clinical imputation](analysis/imputation.py) uses 20 independent chains of 10 sweeps each, with seeds 20261218–20261237. Predictive mean matching samples from five donors for sporadically missing clinical inputs.
2. [Exploratory extension](analysis/donors.py) uses the same clinical draws and seeds 20262218–20262237 for additional donor matching. It completes unresolved prescription data, the diabetes type proxy and usual source of care while preserving confirmed medication information and minimum counts.

Both analyses recompute risk, cohort membership and trial status in each draw. Structural questionnaire skips, unavailable criteria and design fields remain unchanged. Rubin’s rules combine survey estimates and variances with a small-sample degrees-of-freedom adjustment.

### Validation

Cohort construction checks keys, prescription records, reference counts and risk equations. Classification checks boundary values and all 27 trial status combinations. [validation.py](analysis/validation.py) independently reconstructs observed estimates, confidence intervals and pooled standard errors. A successful analysis writes 17 checks to `results/checks.csv`. The reference run used Python 3.12.16 and the versions in [requirements.txt](requirements.txt).

</details>
