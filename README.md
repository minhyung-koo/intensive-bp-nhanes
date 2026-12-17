# Intensive blood pressure control in US adults

This code constructs three nested study populations from the National Health and Nutrition Examination Survey (NHANES), 2013 through March 2020. It derives blood pressure, medication, medical history, kidney function and cardiovascular risk variables for subsequent analyses of intensive blood pressure trial eligibility. Trial eligibility is outside the scope of this release.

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

## Interpret the output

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

## Validation

The design contains 54 strata and 109 nested primary sampling units. The script compares two variance calculations for population totals and ratios. Independent scalar implementations check the vectorized risk scores to an absolute tolerance of 10⁻⁸ percentage points. The reference dataset contains 11,427 Framingham scores and 10,928 PREVENT scores across all interviewed participants.
