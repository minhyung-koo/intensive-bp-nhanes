import argparse
from functools import reduce
from itertools import product
from operator import and_, or_
from pathlib import Path

import numpy as np
import pandas as pd

TRIALS = ("sprint", "esprit", "bproad")
GROUPS = ("G1", "G2", "G3", "G4", "unassigned")
KEY = ["survey_cycle", "SEQN"]

# These criteria lack comparable measurements across releases. They do not
# contribute a failure or an unknown response to any participant's decision.
OMITTED = {
    "sprint": (
        "secondary_htn lvef standing_bp recent_event indicated_drug transplant "
        "polycystic_kidney glomerulonephritis life_expectancy malignancy weight_loss "
        "cognition substance_use nursing_home cuff_size adherence other_trial household consent"
    ).split(),
    "esprit": (
        "secondary_htn lvef standing_bp recent_event revascularization indicated_drug "
        "dipstick_proteinuria transplant glomerulonephritis life_expectancy malignancy "
        "cognition substance_use cuff_size adherence other_trial household consent"
    ).split(),
    "bproad": (
        "secondary_htn lvef standing_bp recent_event polycystic_kidney glomerulonephritis "
        "active_liver_disease life_expectancy cognition substance_use cuff_size adherence "
        "other_trial household consent"
    ).split(),
}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def pressure(sbp, count, minimum, bproad=False):
    """Resolve the SBP criterion across all feasible counts, pooling five or more."""
    check(minimum.notna().all() and (minimum >= 0).all(), "Invalid minimum agent count")
    check((count.isna() | count.eq(minimum)).all(), "Inconsistent agent counts")
    can_pass = pd.Series(False, index=sbp.index)
    can_fail = can_pass.copy()
    for n, upper in enumerate([180, 180, 170, 160, 150, None]):
        possible = count.clip(upper=5).eq(n).fillna(False) | (count.isna() & minimum.clip(upper=5).le(n))
        if n == 5:
            passed = pd.Series(False, index=sbp.index, dtype="boolean")
        elif n == 0 and bproad:
            passed = sbp >= 140
        else:
            passed = sbp.between(130, upper)
        can_pass |= possible & passed.fillna(True)
        can_fail |= possible & (~passed).fillna(True)
    check((can_pass | can_fail).all(), "No feasible agent count")
    return can_pass.astype("boolean").mask(can_pass & can_fail)


def at_least_two(out, name, *factors):
    """Preserve the exact count only when all factors are known."""
    f = pd.concat(factors, axis=1)
    lo = f.fillna(False).astype(int).sum(axis=1)
    hi = lo + f.isna().sum(axis=1)
    out[name + "_min"], out[name + "_max"] = lo, hi
    out[name] = lo.astype("Int8").where(lo.eq(hi))
    return lo.ge(2).astype("boolean").mask((lo < 2) & (hi >= 2))


def group_trials(s, e, b):
    """Assign the first confirmed trial only when all earlier trials failed."""
    out = pd.DataFrame(index=s.index)
    out["trial_pattern"] = s.astype("Int8").astype("string").fillna("NA")
    for trial in [e, b]:
        out["trial_pattern"] += "," + trial.astype("Int8").astype("string").fillna("NA")
    out["sequential_group"] = "unassigned"
    for label, mask in [("G1", s), ("G2", ~s & e), ("G3", ~s & ~e & b), ("G4", ~s & ~e & ~b)]:
        out.loc[mask.fillna(False), "sequential_group"] = label
    # The pooled group requires confirmed SPRINT failure. Gains can also
    # include people with indeterminate earlier eligibility.
    out["newly_eligible"] = (~s & (e | b)).fillna(False)
    out["coverage_s"], out["coverage_se"], out["coverage_all"] = s, s | e, s | e | b
    i1, i2, i3 = [v.fillna(False).astype("int8") for v in (s, s | e, s | e | b)]
    out["gain_esprit"], out["gain_bproad"], out["gain_both"] = i2 - i1, i3 - i2, i3 - i1
    return out


def classify(d):
    """Apply each trial independently. Positive exclusion flags mean failure."""
    out = pd.DataFrame(index=d.index)

    def flag(col):
        return d[col].astype("boolean")

    age = d.RIDAGEYR.astype("Float64")
    sbp = d.sbp_mean.astype("Float64")
    n = d.antihtn_n_agents.astype("Int64")
    minimum = d.antihtn_n_agents_min.astype("Int64")
    out["age_pass"] = age >= 50
    out["sprint_sbp_pass"] = pressure(sbp, n, minimum)
    out["esprit_sbp_pass"] = out.sprint_sbp_pass
    out["bproad_sbp_pass"] = pressure(sbp, n, minimum, True)

    # Framingham is applicable only for ages 30–74 without clinical CVD.
    applicable = age.between(30, 74) & ~flag("clinical_cvd")
    out["sprint_frs_applicable"] = applicable
    out["sprint_frs_risk"] = applicable & (d.frs_10y_pct.astype("Float64") >= 15)
    out["sprint_age_risk"] = age >= 75
    out["sprint_renal_risk"] = d.egfr_mdrd.astype("Float64").between(20, 60, inclusive="left")
    out["sprint_risk"] = flag("sprint_cvd") | out.sprint_renal_risk | out.sprint_frs_risk | out.sprint_age_risk
    out["sprint_dm_excl"] = flag("dm_status") | flag("dm_med_current")

    # ESPRIT uses measured total and HDL cholesterol without medication credit.
    out["esprit_age_risk"] = age >= d.RIAGENDR.map({1: 60, 2: 65}).astype("Float64")
    out["esprit_two_factors"] = at_least_two(
        out, "esprit_risk_n", out.esprit_age_risk, flag("dm_status"),
        flag("current_smoker"), flag("dyslipidemia_esprit")
    )
    out["esprit_risk"] = flag("esprit_cvd") | out.esprit_two_factors

    # BPROAD uses one shared lipid treatment indicator in all three lipid criteria.
    treated_diabetes = flag("dm_self_report") & flag("dm_med_current")
    high_hba1c = d.hba1c_pct.astype("Float64") >= 6.5
    out["bproad_dm_pass"] = flag("t2d_status") & (treated_diabetes | high_hba1c)
    out["bproad_ldl_factor"] = out["bproad_tg_factor"] = flag("lipid_rx")
    out["bproad_hdl_factor"] = flag("lipid_rx") | (d.hdl_mg_dl.astype("Float64") < 40)
    lipid = [out.bproad_ldl_factor, out.bproad_hdl_factor, out.bproad_tg_factor]
    at_least_two(out, "bproad_lipid_n", *lipid)
    out["bproad_two_factors"] = at_least_two(
        out, "bproad_risk_n_literal", flag("current_smoker"), flag("bproad_obesity"), *lipid
    )
    out["bproad_renal_risk"] = d.egfr_bproad.astype("Float64").between(30, 60, inclusive="left")
    other = flag("bproad_cvd") | out.bproad_renal_risk | out.bproad_two_factors
    # NHANES supplies only one urine sample, so repeat confirmation is unavailable.
    out["bproad_uacr_only"] = flag("microalbuminuria") & ~other
    out["bproad_risk"] = flag("microalbuminuria") | other

    # Each retained criterion is evaluated, even when another criterion already failed.
    special = {
        "sprint": {"diabetes_or_medication": out.sprint_dm_excl, "stroke": flag("stroke"),
                   "proteinuria": flag("proteinuria_ge600"), "no_usual_care": flag("no_usual_care")},
        "esprit": {},
        "bproad": {"type1": flag("t1d_proxy"), "proteinuria": flag("proteinuria_ge600"),
                   "creatinine": flag("bproad_scr_excl"), "liver": flag("liver_enzyme_exclusion")}
    }
    reasons = {}
    for trial in TRIALS:
        entry = {"age": out.age_pass, "sbp": out[trial + "_sbp_pass"], "risk": out[trial + "_risk"]}
        if trial == "bproad":
            entry["diabetes_entry"] = out.bproad_dm_pass
        excl = {"heart_failure": flag("hf"), "dialysis": flag("dialysis_past_12m"),
                "egfr": flag(trial + "_egfr_excl"), **special[trial]}
        out[trial + "_excl"] = reduce(or_,excl.values())
        out[trial + "_status"] = reduce(and_,entry.values()) & ~out[trial + "_excl"]
        reasons[trial] = pd.DataFrame({**entry, **{k: ~v for k,v in excl.items()}})
    groups = group_trials(*(out[t + "_status"] for t in TRIALS))
    return out.join(groups), reasons

def verify_rules():
    """Check BP boundaries, uncertain counts, risk factors and all status triples."""
    points = [cut + dx for cut in range(130, 181, 10) for dx in (-0.01, 0, 0.01)]
    points += [80, 181, 230, None]
    counts = [(n, n) for n in range(8)] + [(None, m) for m in range(8)]
    cases = [(bp, n, m) for bp, (n, m) in product(points, counts)]
    frame = pd.DataFrame(cases, columns=["sbp", "n", "minimum"]).astype("Float64")
    for broad in (False, True):
        actual = pressure(frame.sbp, frame.n, frame.minimum, broad)
        for got, (bp, n, m) in zip(actual, cases):
            decisions = set()
            for k in ([n] if n is not None else range(min(m, 5), 6)):
                if k >= 5:
                    decisions.add(False)
                elif bp is None:
                    decisions.update([True, False])
                elif broad and k == 0:
                    decisions.add(bp >= 140)
                else:
                    decisions.add(130 <= bp <= 190 - 10 * max(1, k))
            expected = decisions.pop() if len(decisions) == 1 else None
            check((None if pd.isna(got) else got) == expected, f"SBP mismatch at {bp}, {n}, {m}")

    # Enumerate all completions of missing inputs, keeping the lipid exposure shared.
    values = [0, 1, None]
    combinations = list(product(values, repeat=4))
    a, b, c, d = [pd.Series(col, dtype="boolean") for col in zip(*combinations)]
    for broad, factors in [(False, [a, b, c, d]), (True, [a, b, c, c | d, c])]:
        counts = pd.DataFrame(index=a.index)
        hit = at_least_two(counts, "n", *factors)
        for i, row in enumerate(combinations):
            completions = product(*[([0, 1] if v is None else [v]) for v in row])
            possible = {x + y + 2*z + max(z, w) if broad else x + y + z + w
                        for x, y, z, w in completions}
            check((counts.n_min[i], counts.n_max[i]) == (min(possible), max(possible)),
                  "Incorrect risk factor bounds")
            check(pd.isna(counts.n[i]) == (len(possible) > 1), "Incorrect count certainty")
            expected = True if min(possible) >= 2 else False if max(possible) < 2 else None
            check((None if pd.isna(hit[i]) else hit[i]) == expected, "Incorrect risk pathway")

    triples = list(product(values, repeat=3))
    groups = group_trials(*(pd.Series(col, dtype="boolean") for col in zip(*triples)))
    for row, triple in zip(groups.itertuples(), triples):
        first = next((i for i, value in enumerate(triple) if value != 0), 3)
        expected = "unassigned" if first < 3 and triple[first] is None else GROUPS[first]
        check(row.sequential_group == expected, f"Incorrect group for {triple}")
        check(row.newly_eligible == (triple[0] == 0 and 1 in triple[1:]), "Incorrect pooled group")
        for j, actual in enumerate([row.coverage_s, row.coverage_se, row.coverage_all], 1):
            prefix = triple[:j]
            expected = 1 if 1 in prefix else None if None in prefix else 0
            check((None if pd.isna(actual) else actual) == expected, "Incorrect cumulative coverage")
        check(row.gain_esprit == int(triple[0] != 1 and triple[1] == 1), "Incorrect ESPRIT gain")
        check(row.gain_bproad == int(1 not in triple[:2] and triple[2] == 1), "Incorrect BPROAD gain")
        check(row.gain_esprit + row.gain_bproad == row.gain_both, "Inconsistent gains")


def verify_results(adults, out, reasons):
    """Reconstruct eligibility from every criterion, allowing simultaneous failures."""
    for trial in TRIALS:
        tests = reasons[trial]
        failed = tests.eq(False).fillna(False).any(axis=1)
        unknown = tests.isna().any(axis=1)
        expected = np.select([failed, unknown], [0, -1], 1)
        status = out[trial + "_status"].astype("Int8").fillna(-1)
        np.testing.assert_array_equal(status, expected, err_msg=trial)
        print(f"{trial.upper()}  eligible {(status == 1).sum()}  "
              f"ineligible {(status == 0).sum()}  indeterminate {(status == -1).sum()}")

    domains = {
        "primary_cohort": [1417, 1211, 67, 16025, 389],
        "htn_cohort": [1417, 1211, 67, 6606, 389],
        "secondary_cohort": [863, 664, 48, 1320, 20],
    }
    for name, reference in domains.items():
        subset = out.loc[adults[name].eq(1)]
        sizes = subset.sequential_group.value_counts().reindex(GROUPS, fill_value=0)
        check(sizes.tolist() == reference and sizes.sum() == len(subset), f"Unexpected counts for {name}")
        check(subset.gain_esprit.add(subset.gain_bproad).eq(subset.gain_both).all(), "Gain mismatch")
        check(subset.gain_esprit.ge(0).all() and subset.gain_bproad.ge(0).all(), "Negative gain")
        print(f"{name}  n={len(subset)}  {dict(zip(GROUPS, sizes))}")


def build_eligibility(cohort):
    """Retain the full survey design and classify only primary cohort members."""
    check(cohort[KEY].notna().all().all() and not cohort.duplicated(KEY).any(), "Invalid participant keys")
    check(len(cohort) == 35706 and cohort.mec.sum() == 33657, "Unexpected survey population")
    check(cohort.secondary_cohort.le(cohort.htn_cohort).all()
          and cohort.htn_cohort.le(cohort.primary_cohort).all(), "Inconsistent study domains")
    adults = cohort.loc[cohort.primary_cohort.eq(1)]
    out, reasons = classify(adults)
    verify_results(adults, out, reasons)

    # Criterion columns use the same direction for entry and exclusion criteria.
    # A failed exclusion check means the exclusion is present.
    for trial, tests in reasons.items():
        for criterion, passed in tests.items():
            out[f"{trial}_check_{criterion}"] = pd.Categorical.from_codes(
                passed.astype("Int8").fillna(2).to_numpy(int), ["failed", "passed", "unknown"]
            )
    for col in out.select_dtypes(include=["bool", "integer"]):
        out[col] = out[col].astype("Int8")

    # Keep trial outcomes next to the cohort flags. Empty results outside the
    # primary cohort mean that eligibility was not evaluated.
    summary = ["sprint_status", "esprit_status", "bproad_status", "trial_pattern",
               "sequential_group", "newly_eligible", "coverage_s", "coverage_se",
               "coverage_all", "gain_esprit", "gain_bproad", "gain_both"]
    first = KEY + ["mec", "primary_cohort", "htn_cohort", "secondary_cohort", "secondary_sbp_ge120"]
    result = cohort.join(out, validate="one_to_one")
    front = first + summary
    return result[front + [c for c in result if c not in front]]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Assess SPRINT, ESPRIT and BPROAD eligibility in NHANES.")
    parser.add_argument("cohort", type=Path, nargs="?", default=Path("nhanes_cohort.csv"))
    parser.add_argument("-o", "--output", type=Path, default=Path("nhanes_trial_eligibility.csv"))
    args = parser.parse_args()
    if args.output.suffix.lower() != ".csv" or args.output.resolve() == args.cohort.resolve():
        parser.error("Choose a CSV output path distinct from the input.")
    verify_rules()
    participants = pd.read_csv(args.cohort, float_precision="round_trip", low_memory=False)
    result = build_eligibility(participants)
    result.to_csv(args.output, index=False, encoding="utf-8-sig", lineterminator="\n")
    print(f"Wrote {len(result):,} participants and {len(result.columns)} columns to {args.output}")
