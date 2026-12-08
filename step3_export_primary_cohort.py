"""Export the primary or secondary cohort from the Step 2 NHANES derived CSV."""

import argparse
import csv
from pathlib import Path


def export_cohort(source, output, flag):
    if source.resolve() == output.resolve():
        raise ValueError("Input and output must be different files.")

    with source.open(encoding="utf-8-sig", newline="") as source_file:
        reader = csv.reader(source_file)
        header = next(reader, [])
        if flag not in header:
            raise ValueError(f"The input must contain the Step 2 {flag} flag.")
        cohort_column = header.index(flag)

        with output.open("w", encoding="utf-8", newline="") as output_file:
            writer = csv.writer(output_file)
            writer.writerow(header)
            # Keep confirmed cohort members and preserve every field, including blanks.
            count = 0
            for row in reader:
                if row[cohort_column] == "True":
                    writer.writerow(row)
                    count += 1
    return count


def export_primary_cohort(source, output):
    return export_cohort(source, output, "primary_cohort")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("nhanes_master_derived.csv"))
    parser.add_argument("--cohort", choices=("primary", "secondary"), default="primary")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or Path(f"{args.cohort}_cohort.csv")
    # Export the full PREVENT-defined subgroup across observed SBP levels.
    flag = "secondary_cohort_no_sbp_floor" if args.cohort == "secondary" else "primary_cohort"
    count = export_cohort(args.input, output, flag)
    print(f"Wrote {count:,} participants to {output}")
