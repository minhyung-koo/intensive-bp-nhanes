# Intensive blood pressure control in US adults

This code constructs three nested study populations from the National Health and Nutrition Examination Survey (NHANES), 2013 through March 2020. It assesses eligibility for SPRINT, ESPRIT and BPROAD using available survey measures and calculates how eligibility changes as each trial is added.

## Reproduce the cohort

The analysis was tested with Python 3.12.16. From the repository root, install the pinned dependencies.

```bash
python -m pip install -r requirements.txt
```

Download the public-use SAS transport files from the CDC pages below. Place the 51 files together in `data/` with their original filenames. Use the combined pre-pandemic release once, without adding the overlapping 2017–2018 cycle.

| NHANES release | Filename pattern | Blood pressure file |
| --- | --- | --- |
| [2013–2014](https://wwwn.cdc.gov/nchs/nhanes/continuousnhanes/default.aspx?BeginYear=2013) | `MODULE_H.XPT` | `BPX_H.XPT` |
| [2015–2016](https://wwwn.cdc.gov/nchs/nhanes/continuousnhanes/default.aspx?BeginYear=2015) | `MODULE_I.XPT` | `BPX_I.XPT` |
| [2017–March 2020](https://wwwn.cdc.gov/nchs/nhanes/continuousnhanes/default.aspx?Cycle=2017-2020) | `P_MODULE.XPT` | `P_BPXO.XPT` |

For each release, download the blood pressure file and these 16 modules.

- Demographics and examinations — `DEMO`, `BMX`
- Laboratory measures — `GHB`, `TCHOL`, `HDL`, `BIOPRO`, `ALB_CR`
- Questionnaires and prescriptions — `BPQ`, `DIQ`, `MCQ`, `SMQ`, `ALQ`, `KIQ_U`, `HUQ`, `HIQ`, `RXQ_RX`

```bash
python build_cohort.py data/ --output nhanes_cohort.csv
```

To validate the cohort in memory, omit `--output`. The script checks participant keys, prescription counts, survey design, risk calculations and sample sizes before writing the CSV. Expected counts apply to these three releases.

### Alternative input

The script also accepts a merged CSV with one row per `survey_cycle` and `SEQN`. Use NHANES field names or `MODULE__FIELD` labels. Each `rx_records_json` cell must contain a JSON array of the participant's RXQ_RX rows, including responses indicating no prescription use. Omit the participant keys inside the array. An optional second CSV provides the original prescription rows with both keys for a field-by-field comparison.

```bash
python build_cohort.py nhanes_master.csv nhanes_medications_raw.csv --output nhanes_cohort.csv
```

## Interpret the cohort

The CSV retains all 35,706 interviewed participants. The first columns identify the participant and indicate membership in each population. All counts below are unweighted.

| Indicator | Inclusion rule within the preceding population | Participants |
| --- | --- | ---: |
| `mec` | Examination completed with a positive mobile examination center (MEC) weight | 33,657 |
| `primary_cohort` | Age ≥18 years, at least one valid systolic and one valid diastolic reading, no known pregnancy | 19,109 |
| `htn_cohort` | Mean SBP ≥130 mm Hg, mean DBP ≥80 mm Hg or current self-reported antihypertensive treatment | 9,690 |
| `secondary_cohort` | Age 30–79 years, negative history for all five cardiovascular conditions and valid 10-year PREVENT total CVD risk ≥7.5% | 2,915 |
| `secondary_sbp_ge120` | Mean SBP ≥120 mm Hg, for descriptive analyses only | 2,534 |

Derived binary fields use 1 for yes and 0 for no. Empty fields denote missing values. Membership requires confirmed inclusion. The underlying clinical variables preserve unresolved responses. Original NHANES questionnaire fields retain their source codes. Four medication list columns use JSON arrays.

- **Blood pressure.** Systolic and diastolic means use all available readings separately, without rounding. A valid diastolic reading of zero is retained.
- **Medications.** Combination products are split into distinct systemic ingredients. An unspecified lipid-lowering drug establishes lipid treatment but leaves statin use unknown unless another record confirms it. An unspecified diuretic can leave the BP drug count unknown while preserving known statin status. `antihtn_n_agents_min` records the lower bound.
- **Risk.** The [Framingham general CVD equation](https://pubmed.ncbi.nlm.nih.gov/18212285/) and [PREVENT base equation](https://pubmed.ncbi.nlm.nih.gov/37947085/) return percentages. PREVENT uses [2021 CKD-EPI creatinine eGFR](https://pubmed.ncbi.nlm.nih.gov/34554658/). Inputs outside the specified ranges remain unchanged and the score is missing. `prevent_status` records the reason.
- **Survey analysis.** Define the design on all MEC participants with `weight_mec_7p2`, `strata` and `psu` nested within strata. Use the cohort flags for domain estimates. Two-year weights are scaled by 2/7.2 and the combined pre-pandemic weights by 3.2/7.2. See the [NHANES weighting tutorial](https://wwwn.cdc.gov/nchs/nhanes/tutorials/weighting.aspx).

## Assess trial eligibility

After generating the cohort with either input method, run the classification script.

```bash
python classify_trials.py nhanes_cohort.csv --output nhanes_trial_eligibility.csv
```

The output retains all participants and adds 72 columns. The script evaluates the 19,109 primary cohort members only. For these adults, each trial status is `1` for eligible, `0` for ineligible or blank for indeterminate. For all other participants, the trial fields remain empty. The analysis uses criteria measurable in NHANES. The `OMITTED` list identifies criteria excluded from the algorithm.

Each `*_check_*` column reports `passed`, `failed` or `unknown`. A confirmed failure determines ineligibility even if another criterion is unknown. When a treatment count is uncertain, the script evaluates all feasible counts starting at the confirmed minimum.

| Sequential group | Definition | Unweighted adults |
| --- | --- | ---: |
| G1 | Eligible for SPRINT | 1,417 |
| G2 | Ineligible for SPRINT and eligible for ESPRIT | 1,211 |
| G3 | Ineligible for SPRINT and ESPRIT and eligible for BPROAD | 67 |
| G4 | Ineligible for all three trials | 16,025 |
| Unassigned | Insufficient information to assign G1–G4 | 389 |

`trial_pattern` lists SPRINT, ESPRIT and BPROAD in that order, with `NA` for indeterminate status. The pooled `newly_eligible` flag requires confirmed SPRINT ineligibility and eligibility for either later trial. A pattern of `0,NA,1` therefore qualifies for this pool and remains unassigned in the sequential groups.

`coverage_s`, `coverage_se` and `coverage_all` indicate eligibility for any trial included at each stage. The `gain_*` columns measure changes in confirmed coverage. They include people whose earlier eligibility was indeterminate and whose later eligibility is confirmed.

## Estimate eligibility and treatment patterns

After trial classification, run these commands from the repository root. For the merged CSV route, replace `data/` in the second command with the path to `nhanes_medications_raw.csv`.

```bash
python impute.py nhanes_trial_eligibility.csv
python extend_mi.py data/
python analyze.py nhanes_trial_eligibility.csv
python rx_sensitivity.py nhanes_trial_eligibility.csv
```

The first two scripts prepare clinical and extended imputations in `work/`. The third script analyzes the observed data and each imputed dataset. The last script compares treatment definitions using observed data. Regenerate the caches whenever the input changes. Use only caches created locally from trusted inputs.

The primary analysis retains indeterminate eligibility. All 109 nested PSUs contribute to Taylor variance estimates, with zero contributions outside each domain. Coverage gains use paired differences in confirmed eligibility. Relative gains use earlier confirmed coverage as the denominator. Two-sided 95% t intervals use the number of represented PSUs minus the number of represented strata. Sparse domains with no residual degrees of freedom have no interval.

The sensitivity analysis uses 20 independent chains with 10 sweeps each and seeds 20261218–20261237. Predictive mean matching selects one of five donors for sporadically missing clinical inputs. The clinical analysis preserves unidentified prescriptions. An exploratory second step uses five-neighbor donor matching to complete unresolved prescription details, diabetes type and usual source of care (seeds 20262218–20262237). It preserves known medication flags and minimum ingredient counts. Neither approach imputes structural questionnaire skips, omitted criteria or design fields. Recalculate risk, cohort membership and trial status within each dataset. Rubin's rules combine survey estimates and variances with a small-sample adjustment for degrees of freedom.

Medication summaries use prescription ingredient counts. Self-reported hypertension treatment remains an input to the main hypertension definition and risk scores. The exploratory treatment analysis substitutes prescription-based use for this input and recalculates all affected classifications.

### Output files

The scripts write aggregate CSV files to `results/`. Counts are unweighted. Population estimates with the `us_` prefix and weighted denominators in `den_m` are in millions. Absolute changes in proportions are in percentage points.

| CSV file stems | Contents |
| --- | --- |
| `single`, `overlap`, `pattern`, `cumulative`, `gain` | Individual trials, intersections, all 27 patterns, cumulative coverage and gains |
| `group`, `profile`, `contrast`, `sbp` | Group sizes, characteristics, pooled newly eligible minus G1, and SBP by prescribed agent count |
| `reasons` | Observed failures and unknown shares among the 1,320 guideline cohort members in G4. Reasons can overlap. |
| `missingness`, `mi_trace`, `mi_draws`, `mi_pooled` | Missingness by cycle and population, chain diagnostics, estimates by draw and pooled results |
| `extended_audit`, `mi_comparison` | Completion checks by draw and eligibility under the observed, clinical and extended analyses |
| `rx_sensitivity` | Coverage under both treatment definitions and changes in cohort membership |
| `checks` | Expected and observed values for the analysis checks |

## Validation

The design contains 54 strata and 109 nested primary sampling units. The script compares two variance calculations for population totals and ratios. Independent scalar implementations check the vectorized risk scores to an absolute tolerance of 10⁻⁸ percentage points. The reference dataset contains 11,427 Framingham scores and 10,928 PREVENT scores across all interviewed participants.

The classification script tests blood pressure thresholds, incomplete medication counts, risk factor bounds and all 27 combinations of trial statuses. It reconstructs eligibility from the individual criteria and checks group counts in each study population.

The analysis script checks group totals, paired gains and pooled estimates. It compares centered PSU totals against pairwise differences and independently reconstructs coverage estimates and intervals from participant-level residuals.
