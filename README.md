# intensive-bp-nhanes

Reproducible NHANES analysis of intensive blood pressure (BP) trial eligibility, population coverage, and treatment patterns in US adults. The current pipeline prepares participant-level data for SPRINT, ESPRIT, and BPROAD eligibility analyses. The main estimand is incremental trial coverage among US adults. The study also describes characteristics and treatment patterns among newly eligible adults.

## Run the pipeline

Use Python 3.10 or later. Run the commands from the repository root. Step 1 requires internet access to download public CDC NHANES files.

```bash
python -m pip install pandas numpy requests
python step1_build_nhanes_master.py
python step2_build_nhanes_master_derived.py --master nhanes_data/nhanes_master.csv --medications nhanes_data/nhanes_medications_raw.csv --drug-dictionary nhanes_data/nhanes_drug_dictionary.csv --output nhanes_data/nhanes_master_derived.csv
python step3_export_primary_cohort.py --input nhanes_data/nhanes_master_derived.csv --output nhanes_data/primary_cohort.csv
python step3_export_primary_cohort.py --cohort secondary --input nhanes_data/nhanes_master_derived.csv --output nhanes_data/secondary_cohort.csv
```

## Step 1 — Build the NHANES master

[`step1_build_nhanes_master.py`](step1_build_nhanes_master.py) downloads and merges the 2013–2014, 2015–2016, and 2017–March 2020 cycles. It uses the demographics file as the merge base, keeps one row per participant (`SEQN`), and writes the following files under `nhanes_data/`.

| Output | Contents |
| --- | --- |
| `nhanes_master.csv` | Participant-level raw data, with prescription records also retained as JSON |
| `nhanes_medications_raw.csv` | Prescription-level records, with multiple rows possible per participant |
| `nhanes_drug_dictionary.csv` | CDC Multum drug dictionary for product and class mapping |
| `download_merge_log.csv` | Download and merge audit by cycle and module |

Downloaded XPT files are cached in `nhanes_data/raw_xpt/`.

## Step 2 — Derive participant-level measures

[`step2_build_nhanes_master_derived.py`](step2_build_nhanes_master_derived.py) reads the master, prescription records, and drug dictionary and writes `nhanes_master_derived.csv`.

- Average valid systolic and diastolic readings within each visit, using auscultatory measurements in 2013–2016 and oscillometric measurements in 2017–March 2020.
- Map prescriptions to products, unique active ingredients, and medication classes. Preserve incomplete mapping flags.
- Derive diabetes, cardiovascular disease, smoking, kidney measures, Framingham and PREVENT risk scores, and cohort flags. Retain pooled fasting weights and original survey strata and PSU identifiers.
- Preserve participant order, original columns, and missing values.

## Step 3 — Export the analysis cohorts

[`step3_export_primary_cohort.py`](step3_export_primary_cohort.py) exports rows with a confirmed cohort flag and preserves every column, survey design variable, and missing value.

| Output | Step 2 flag |
| --- | --- |
| `primary_cohort.csv` | `primary_cohort` |
| `secondary_cohort.csv` | `secondary_cohort_no_sbp_floor` |

The primary export uses the full adult fasting analytic sample. Apply each trial's SBP thresholds during the downstream eligibility assessment. The derived master retains `hypertension_cohort` for coverage among adults with hypertension and `primary_cohort_sbp_ge120` for analyses restricted to measured SBP ≥120 mmHg.

The secondary export contains primary-cohort adults aged 30–79 with hypertension, no established clinical CVD, and a valid 10-year PREVENT-CVD score ≥7.5%. It includes all observed SBP levels. The existing `secondary_cohort_draft` flag identifies the nested subgroup with SBP ≥120 mmHg for the separate target-attainment analysis. Secondary export requires confirmed hypertension, confirmed absence of clinical CVD, and an available PREVENT score.

### Changes to the generated files

| File | Current definition or labeling |
| --- | --- |
| `nhanes_master_derived.csv` | `primary_cohort` represents the full adult fasting analysis sample. The former SBP-restricted primary definition is labeled `primary_cohort_sbp_ge120`. The master also includes `hypertension_cohort` and the two PREVENT-based flags. |
| `primary_cohort.csv` | Full adult fasting analysis sample. The export increased from 4,310 to 8,312 after removing the SBP floor. |
| `secondary_cohort.csv` | PREVENT-defined hypertension cohort across all SBP levels. The export increased from 1,144 to 1,321 after including 177 adults with SBP <120 mmHg. |

The main coverage results will use pooled fasting survey weights and a fixed adult denominator. At each cumulative stage, confirmed eligibility for any trial establishes coverage. Report unresolved eligibility in the full denominator. The pooled newly eligible group has confirmed SPRINT ineligibility and confirmed ESPRIT or BPROAD eligibility. Describe treatment patterns using that pooled group as the reference population.

## Verify the cohort flags and exports

After running Steps 1–3, run the audit with Python's standard library.

```bash
python validate_cohorts.py
```

The script expects all six CSVs in `nhanes_data/`. Use `--help` to see the individual path overrides. It returns a nonzero exit status for flag or input mismatches, missing or unexpected export IDs, duplicate export IDs, or secondary participants outside the primary cohort.

The [audit script](validate_cohorts.py) independently recalculates the blood pressure averages, fasting-weight eligibility, hypertension, and other PREVENT inputs from the merged NHANES data. It checks the three-state flags row by row by `SEQN`, then compares cohort membership with both exported CSVs. It uses the [CDC-published 10-year PREVENT-CVD base equation](https://kdss.cdc.gov/detail.aspx?Qnum=Q811&topic=1) and the project's range and missingness rules. Statin-positive records are identified independently from prescription records and drug names. Prescription-list completeness is taken from Step 2.

## Validation snapshot

The validated run produced **35,706 participants × 526 columns** at Step 1 and **35,706 participants × 606 columns** at Step 2, including **80 derived variables**. Participant IDs, order, and original values were preserved.

| Cohort flag | Criteria | Unweighted n |
| --- | --- | ---: |
| Study population | Age ≥18, completed mobile examination center exam, valid systolic and diastolic BP, positive fasting weight, and no known pregnancy at the exam | 8,312 |
| Primary | All adults in the study population | 8,312 |
| Hypertension subgroup | Primary cohort with mean SBP ≥130 mmHg, mean DBP ≥80 mmHg, or current antihypertensive treatment | 4,164 |
| Primary subgroup with SBP ≥120 mmHg | Primary cohort with mean SBP ≥120 mmHg | 4,310 |
| Secondary export | Primary cohort aged 30–79 with hypertension, no reported clinical CVD, and valid 10-year PREVENT-CVD risk ≥7.5% | 1,321 |
| Secondary subgroup with SBP ≥120 mmHg | PREVENT-defined subgroup with mean SBP ≥120 mmHg | 1,144 |

Independent audit of the **35,706** master rows found **zero discrepancies** in the study population, primary, hypertension and SBP subgroups, and both PREVENT-based flags, including missing flags. Both exports contained exactly the expected participant IDs with zero duplicates. The largest absolute PREVENT score difference was below **1 × 10⁻¹² percentage points**. Among participants meeting the secondary hypertension, age, and CVD-history screens, **292** had an unavailable PREVENT score (197 out of range and 95 missing required inputs).

The CSVs generated by the pipeline are local outputs. Trial-specific eligibility, CKM staging, multiple imputation, and weighted coverage estimates are downstream steps.
