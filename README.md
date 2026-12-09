# intensive-bp-nhanes

Reproducible NHANES analysis of intensive blood pressure (BP) trial eligibility, population coverage, and treatment patterns in US adults. The current pipeline prepares participant-level data for SPRINT, ESPRIT, and BPROAD eligibility analyses. The main estimand is incremental trial coverage among US adults. The study also describes characteristics and treatment patterns among newly eligible adults.

## Run the pipeline

Use Python 3.10 or later. Run the commands from the repository root. Step 1 requires internet access to download public CDC NHANES files.

```bash
python -m pip install pandas numpy requests matplotlib
python step1_build_nhanes_master.py
python step2_build_nhanes_master_derived.py --master nhanes_data/nhanes_master.csv --medications nhanes_data/nhanes_medications_raw.csv --drug-dictionary nhanes_data/nhanes_drug_dictionary.csv --output nhanes_data/nhanes_master_derived.csv
python step3_export_primary_cohort.py --input nhanes_data/nhanes_master_derived.csv --output nhanes_data/primary_cohort.csv
python step3_export_secondary_cohort.py --input nhanes_data/nhanes_master_derived.csv --output nhanes_data/secondary_cohort.csv
python plot_cohort_flow.py --input nhanes_data/nhanes_master_derived.csv --output nhanes_data/NHANES_Cohort_Selection_MEC.pdf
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
- Derive diabetes, cardiovascular disease, smoking, kidney measures, Framingham and PREVENT risk scores, and cohort flags.
- Keep the original survey design identifiers (`SDMVSTRA`, `SDMVPSU`). Use `weight_mec_7p2` for pooled survey analysis, calculated as `WTMEC2YR × 2/7.2` per 2013–2014 or 2015–2016 cycle and `WTMECPRP × 3.2/7.2` for 2017–March 2020.
- Preserve participant order, original columns, and missing values.

## Step 3 — Export the analysis cohorts

Run [`step3_export_primary_cohort.py`](step3_export_primary_cohort.py) and [`step3_export_secondary_cohort.py`](step3_export_secondary_cohort.py) to export rows with the corresponding confirmed flag. Both scripts preserve the original row order, every column, and missing values. Rebuild the derived master with the MEC version of Step 2 before exporting.

| Output | Step 2 flag |
| --- | --- |
| `primary_cohort.csv` | `primary_cohort` |
| `secondary_cohort.csv` | `secondary_cohort_no_sbp_floor` |

The primary export includes adults aged ≥18 with a completed MEC examination, valid mean SBP and DBP, positive MEC weight, and no known pregnancy at examination. The `hypertension_cohort` flag identifies the primary subgroup with SBP ≥130 mmHg, DBP ≥80 mmHg, or self-reported current antihypertensive treatment. Both denominators span the observed SBP range. Trial-specific SBP requirements apply during the downstream eligibility assessment. The `primary_cohort_sbp_ge120` flag is retained for compatibility and does not restrict the primary export.

The secondary export contains primary-cohort adults aged 30–79 with hypertension, no established clinical CVD, and a valid 10-year PREVENT-CVD score ≥7.5%. It includes all observed SBP levels. The existing `secondary_cohort_draft` flag identifies the nested subgroup with SBP ≥120 mmHg for the separate target-attainment analysis. Secondary export requires confirmed hypertension, confirmed absence of clinical CVD, and an available PREVENT score.

Coverage analyses will use the pooled MEC weights and fixed denominators. Confirmed eligibility for any included trial establishes cumulative coverage. Retain unresolved eligibility in the denominator. The pooled newly eligible group has confirmed SPRINT ineligibility and confirmed ESPRIT or BPROAD eligibility. Use that pooled group as the reference population when describing treatment patterns.

Trial eligibility is assessed downstream using the revised protocol. Omit the measured LDL-C route for ESPRIT and the measured LDL-C and triglyceride routes for BPROAD. The Group 4 reasons analysis applies to secondary participants confirmed ineligible for all three trials.

## Verify the cohort flags and exports

After running Steps 1–3, run the audit with Python's standard library.

```bash
python validate_cohorts.py
```

The script expects all six CSVs in `nhanes_data/`. Use `--help` to see the individual path overrides. It returns a nonzero exit status for flag or input mismatches, missing or unexpected export IDs, duplicate export IDs, or secondary participants outside the primary cohort.

The [audit script](validate_cohorts.py) independently recalculates blood pressure averages, MEC weights, hypertension, and PREVENT inputs from the merged NHANES data. It verifies the pooled design identifiers and three-state flags by `SEQN`, then compares the schema, order, and values of both cohort CSVs with the derived master. It uses the [CDC-published 10-year PREVENT-CVD base equation](https://kdss.cdc.gov/detail.aspx?Qnum=Q811&topic=1) and the project's range and missingness rules. It identifies statin-positive records independently from prescription records and drug names and uses the prescription-list completeness flags from Step 2.

## Validation snapshot

The validated run produced **35,706 participants × 526 columns** at Step 1 and **35,706 participants × 606 columns** at Step 2, including **80 derived variables**. Participant IDs, order, and original values were preserved.

| Cohort flag | Criteria | Unweighted n |
| --- | --- | ---: |
| MEC examined | Completed examination, all ages | 33,657 |
| Primary | Full adult MEC analytic cohort | 19,109 |
| Primary hypertension subgroup | Confirmed hypertension, all observed SBP levels | 9,690 |
| Primary subgroup with SBP ≥120 mmHg | Compatibility flag | 10,175 |
| Secondary | Primary participants aged 30–79, confirmed hypertension and no clinical CVD, valid 10-year PREVENT-CVD risk ≥7.5% | 2,917 |
| Secondary subgroup with SBP ≥120 mmHg | Nested descriptive subgroup | 2,536 |

The secondary cohort excludes 975 participants with an unavailable PREVENT score after the hypertension, age, and CVD-history screens. Of these, 530 had missing required inputs and 445 had out-of-range inputs. The secondary cohort includes 381 adults with SBP <120 mmHg. The primary hypertension subgroup includes 1,657 adults with SBP <120 mmHg.

The audit found zero discrepancies in cohort flags or exports. The pooled MEC design contains 54 strata and 109 PSUs, with no cross-cycle overlap in stratum codes. The largest absolute difference in independently recalculated PREVENT scores was below 1 × 10⁻¹² percentage points.

[`plot_cohort_flow.py`](plot_cohort_flow.py) generates a vector PDF with unweighted counts and the exclusions at each sequential gate. It verifies that the plotted primary, hypertension, and secondary memberships match the derived cohort flags.

The CSVs generated by the pipeline are local outputs. Trial-specific eligibility, CKM staging, multiple imputation, and weighted coverage estimates are downstream steps.
