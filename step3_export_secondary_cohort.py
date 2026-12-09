"""Export the high-risk hypertension cohort across the observed SBP range."""

from step3_export_primary_cohort import main


if __name__ == "__main__":
    main(default_cohort="secondary", description=__doc__)
