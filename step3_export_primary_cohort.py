"""Export the primary cohort from the Step 2 NHANES derived CSV."""

import argparse
import csv
from pathlib import Path


def export_primary_cohort(source, output):
    if source.resolve() == output.resolve():
        raise ValueError("Input and output must be different files.")

    with source.open(encoding="utf-8-sig", newline="") as source_file:
        reader = csv.reader(source_file)
        header = next(reader, [])
        if "primary_cohort" not in header:
            raise ValueError("The input must contain the Step 2 primary_cohort flag.")
        cohort_column = header.index("primary_cohort")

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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("nhanes_master_derived.csv"))
    parser.add_argument("--output", type=Path, default=Path("primary_cohort.csv"))
    args = parser.parse_args()
    count = export_primary_cohort(args.input, args.output)
    print(f"Wrote {count:,} participants to {args.output}")
