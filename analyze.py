"""Estimate intensive blood pressure trial eligibility in NHANES."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from analysis.estimates import estimate, missingness, reasons
from analysis.imputation import M
from analysis.sensitivity import imputation_analysis, prescription_analysis
from analysis.survey import Design
from analysis.validation import Checks, check_imputations, independent


def analyze(path, prescriptions, workers):
    """Return aggregate tables after checking the observed and imputed analyses."""
    check = Checks()
    f = pd.read_csv(path, low_memory=False, float_precision="round_trip")
    d = f.query("primary_cohort == 1").reset_index(drop=True)
    s = Design(f, d)
    check("MEC / strata / PSUs / df", (33657, 54, 109, 55),
          (int((f.weight_mec_7p2 > 0).sum()), len(set(s.h)), s.size, s.df(s.totals(np.ones(len(d))))))
    check("Adults / hypertension / guideline / SBP subset", (19109, 9690, 2915, 2534),
          tuple(int(d[k].sum()) for k in ["primary_cohort", "htn_cohort", "secondary_cohort", "secondary_sbp_ge120"]))
    check("Confirmed pregnancies in adults", 0, int(d.RIDEXPRG.eq(1).sum()))
    observed = estimate(d, s, True)
    independent(d, s, observed, check)
    profiles = observed.query('section=="profile"')
    check("Profile columns", 7, profiles.population.nunique())
    for k in ["agents", "class_count", "sbp_band", "education", "RIDRETH3"]:
        sums = profiles.loc[profiles.measure == k].groupby("population").estimate.sum()
        np.testing.assert_allclose(sums, 100)
    counts = observed.query('section=="sbp"').groupby(["population", "measure"])
    check("Within-stratum SBP partitions", 42, int((counts.n.sum() == counts.n_valid.first()).sum()))
    failure = reasons(d, s, check)
    missing = missingness(d, s)
    check("Missingness cells cross-checked", len(missing), int((missing.n_domain == missing.n_valid).sum()))

    tables = {name: frame.dropna(axis=1, how="all")
              for name, frame in observed.groupby("section")}
    tables.update(reasons=failure, missingness=missing)
    tables["rx_sensitivity"] = prescription_analysis(d, Design(f, d), observed)
    print(f"Observed estimates verified. Running {M} imputations.", flush=True)
    imputed, frames = imputation_analysis(d, s, prescriptions, workers)
    check_imputations(d, s, imputed, frames, check)
    tables.update(imputed, checks=check.table())
    return tables


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("eligibility", type=Path, nargs="?", default=Path("nhanes_trial_eligibility.csv"),
                        help="Participant CSV from classify_trials.py")
    parser.add_argument("prescriptions", type=Path, nargs="?", default=Path("data"),
                        help="NHANES XPT directory or pooled prescription CSV")
    parser.add_argument("-o", "--output", type=Path, default=Path("results"),
                        help="Directory for aggregate CSVs (default: results)")
    parser.add_argument("--workers", type=int, default=3, help="Parallel imputation workers (default: 3)")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run without -O to enable all analysis checks.")
    if args.workers < 1:
        parser.error("--workers must be positive.")
    if not args.eligibility.is_file():
        parser.error(f"Missing eligibility CSV: {args.eligibility}. Run classify_trials.py first.")
    if not args.prescriptions.exists():
        parser.error(f"Missing prescription input: {args.prescriptions}")
    if args.output.is_file():
        parser.error("Choose an output directory.")

    with threadpool_limits(limits=1):
        tables = analyze(args.eligibility, args.prescriptions, args.workers)

    # Stage all files before replacing any previous results.
    args.output.mkdir(parents=True, exist_ok=True)
    inputs = {args.eligibility.resolve(), args.prescriptions.resolve()}
    with TemporaryDirectory(dir=args.output) as temp:
        for name, frame in tables.items():
            file = Path(temp) / f"{name}.csv"
            if (args.output / file.name).resolve() in inputs:
                parser.error("An output would overwrite an input file.")
            frame.to_csv(file, index=False)
        for file in Path(temp).iterdir():
            file.replace(args.output / file.name)
    print(f"{len(tables['checks'])} checks passed. Wrote {len(tables)} CSV files to {args.output}.")


if __name__ == "__main__":
    main()
