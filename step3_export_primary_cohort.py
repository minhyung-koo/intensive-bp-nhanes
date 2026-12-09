"""Export the primary or secondary cohort from the Step 2 NHANES derived CSV."""

import argparse
import csv
from pathlib import Path
from tempfile import NamedTemporaryFile


COHORT_FLAGS = {
    "primary": "primary_cohort",
    "secondary": "secondary_cohort_no_sbp_floor",
}


def export_cohort(source, output, flag):
    if source.resolve() == output.resolve():
        raise ValueError("Input and output must be different files.")

    with source.open(encoding="utf-8-sig", newline="") as source_file:
        reader = csv.reader(source_file)
        header = next(reader, [])
        required = {flag, "weight_mec_7p2"}
        if not required.issubset(header):
            raise ValueError("Run the revised MEC Step 2 before exporting cohort CSVs.")
        cohort_column = header.index(flag)

        # Replace the destination only after all selected rows have been written.
        with NamedTemporaryFile(dir=output.parent, prefix=".cohort-", delete=False) as temporary:
            temp_path = Path(temporary.name)
        try:
            with temp_path.open("w", encoding="utf-8", newline="") as output_file:
                writer = csv.writer(output_file)
                writer.writerow(header)
                count = 0
                for row in reader:
                    if row[cohort_column] == "True":
                        writer.writerow(row)
                        count += 1
            temp_path.replace(output)
        finally:
            temp_path.unlink(missing_ok=True)
    return count


def export_primary_cohort(source, output):
    return export_cohort(source, output, COHORT_FLAGS["primary"])


def main(default_cohort="primary", description=__doc__):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--input", type=Path, default=Path("nhanes_master_derived.csv"))
    parser.add_argument("--cohort", choices=COHORT_FLAGS, default=default_cohort)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or Path(f"{args.cohort}_cohort.csv")
    count = export_cohort(args.input, output, COHORT_FLAGS[args.cohort])
    print(f"Wrote {count:,} participants to {output}")


if __name__ == "__main__":
    main()
