"""Survey-weighted coverage, treatment patterns and reasons for ineligibility."""

from itertools import combinations, product

import numpy as np
import pandas as pd

from classify_trials import GROUPS, OMITTED, TRIALS

from .imputation import targets

BANDS = ["<120", "120–<140", "≥140"]
AGENTS = ["0", "1", "2", "3", "≥4", "unknown"]
STAGES = ["coverage_s", "coverage_se", "coverage_all"]


def arr(x):
    return x.to_numpy(float, na_value=np.nan)


def populations(d):
    pops = dict(adults=np.ones(len(d), bool), htn=arr(d.htn_cohort) == 1, guideline=arr(d.secondary_cohort) == 1)
    groups = {"adults": pops["adults"], **{g: d.sequential_group.eq(g).to_numpy(bool) for g in GROUPS},
              "new": arr(d.newly_eligible) == 1}
    return pops, groups


def coverage(d, s, rows):
    """Count each adult once at the first trial with confirmed eligibility."""
    pops, groups = populations(d)
    trials = {k: arr(d[k + "_status"]) for k in TRIALS}
    stages = {k: arr(d[k]) for k in STAGES}
    overlaps = {}
    for size in (2, 3):
        for keys in combinations(trials, size):
            x = np.stack([trials[k] for k in keys])
            overlaps["+".join(keys)] = np.where((x == 0).any(0), 0, np.where((x == 1).all(0), 1, np.nan))
    patterns = d.trial_pattern.to_numpy(str)
    combos = {",".join(p): patterns == ",".join(p) for p in product(["0", "1", "NA"], repeat=3)}
    assert np.all(sum(combos.values()) == 1)
    assert np.all(sum(groups[k] for k in GROUPS) == 1)
    assert np.array_equal(groups["G4"], stages["coverage_all"] == 0)
    assert np.array_equal(groups["new"], (trials["sprint"] == 0) & (stages["coverage_all"] == 1))
    for j, k in enumerate(STAGES, 1):
        part = np.array(list(trials.values())[:j])
        assert np.array_equal(stages[k] == 1, (part == 1).any(0))
        assert np.array_equal(stages[k] == 0, (part == 0).all(0))
    for pop, mask in pops.items():
        def record(section, key, level, y, unit="%"):
            info = s.estimate(y, mask, unit)[0]
            rows.append(dict(section=section, population=pop, measure=key, level=level, **info))
            return info
        for section, items in [("single", trials), ("overlap", overlaps), ("cumulative", stages)]:
            for key, v in items.items():
                for label, y in [("eligible", v == 1), ("ineligible", v == 0), ("indeterminate", np.isnan(v))]:
                    record(section, key, label, y)
        for key, y in combos.items():
            record("pattern", "S,E,B", key, y)
        for key, y in groups.items():
            record("group", key, "member", y)
        gains = []
        for name, i, j in [("esprit", 0, 1), ("bproad", 1, 2), ("both", 0, 2)]:
            before = (stages[STAGES[i]] == 1).astype(int)
            after = (stages[STAGES[j]] == 1).astype(int)
            gain = after - before
            assert gain.min() >= 0 and np.array_equal(gain, arr(d["gain_" + name]))
            info = record("gain", name, "absolute", gain, "pp")
            gains.append([info[k] for k in ["n", "estimate", "us_estimate"]])
            base = s.totals(mask * before)
            if base.sum() > 0:
                rel = s.interval(*s.ratio(s.totals(mask * gain), base, 100), s.df(s.totals(mask)))
                rows.append(dict(section="gain", population=pop, measure=name, level="relative",
                                 unit="%", n_domain=mask.sum(), n_valid=int(before[mask].sum()),
                                 den_m=base.sum(), n=info["n"], **rel))
        np.testing.assert_allclose(np.add(*gains[:2]), gains[2], atol=1e-10)


def measures(d, agents):
    for k in ("RIDAGEYR INDFMPIR sbp_mean dbp_mean bmi waist_cm hba1c_pct drinks_per_day "
              "scr_mg_dl egfr_2021 uacr_mg_g tc_mg_dl hdl_mg_dl frs_10y_pct prevent_cvd_10y_pct "
              "antihtn_n_classes").split():
        yield k, "mean", arr(d[k]), "mean"
    flags = ("female insured usual_care dm_status prior_mi chd angina stroke hf current_smoker "
             "ckd_proxy lipid_rx glucose_rx").split()
    flags += ["antihtn_class_" + k for k in "acei arb ccb thiazide loop beta_blocker mra other".split()]
    for k in flags:
        yield k, "yes", arr(d[k]), "%"
    yield "RIDAGEYR", "80+", arr(d.RIDAGEYR) >= 80, "%"
    for k, codes in [("RIDRETH3", [1, 2, 3, 4, 6, 7]), ("education", range(1, 6))]:
        x = arr(d[k])
        for code in codes:
            yield k, str(code), np.where(np.isfinite(x), x == code, np.nan), "%"
    for band in BANDS:
        yield "sbp_band", band, d.sbp_band.eq(band).to_numpy(), "%"
    for category, mask in agents.items():
        yield "agents", category, mask, "%"
    count = arr(d.antihtn_n_classes)
    for i in range(5):
        yield "class_count", str(i) if i < 4 else "≥4", count == i if i < 4 else count >= 4, "%"
    yield "class_count", "unknown", np.isnan(count), "%"


def characteristics(d, s, rows, observed):
    groups = populations(d)[1]
    # Prescription counts define both the medication summary and SBP strata.
    agents = {k: d.antihtn_agent_band.eq(k).to_numpy() for k in AGENTS}
    assert (sum(agents.values()) == 1).all()
    for k, level, y, unit in measures(d, agents):
        parts = {}
        for pop, mask in groups.items():
            info, line, den = s.estimate(y, mask, unit, observed and unit == "mean")
            rows.append(dict(section="profile", population=pop, measure=k, level=level, **info))
            parts[pop] = line, den
        # Difference of two domain estimators with shared PSU contributions.
        (a, da), (b, db) = parts["new"], parts["G1"]
        diff = [v - w for v, w in zip(a, b)]
        df = s.df(da + db) if da.sum() * db.sum() > 0 else 0
        rows.append(dict(section="contrast", population="new-G1", measure=k, level=level,
                         unit="pp" if unit == "%" else "difference", **s.interval(*diff, df)))
    bands = {k: d.sbp_band.eq(k).to_numpy() for k in BANDS}
    assert (sum(bands.values()) == 1).all()
    for pop, mask in groups.items():
        for category, users in agents.items():
            for band, y in bands.items():
                info = s.estimate(y, mask & users)[0]
                rows.append(dict(section="sbp", population=pop, measure="agents=" + category, level=band, **info))


def estimate(d, s, observed=False):
    rows = []
    coverage(d, s, rows)
    characteristics(d, s, rows, observed)
    return pd.DataFrame(rows)


def reasons(d, s, check):
    """Use guideline G4 as the denominator even when an individual criterion is unknown."""
    mask = d.secondary_cohort.eq(1).to_numpy() & d.sequential_group.eq("G4").to_numpy()
    check("Guideline G4", 1320, mask.sum())
    applied = {k.split("_check_")[1] for k in d if "_check_" in k}
    rows = []
    for trial in TRIALS:
        failed = np.zeros(len(d), bool)
        for name in sorted(applied | set(OMITTED[trial])):
            col = trial + "_check_" + name
            meta = dict(trial=trial, criterion=name, n_domain=mask.sum(), den_m=s.w[mask].sum())
            if col not in d:
                rows.append(dict(**meta, status="omitted" if name in OMITTED[trial] else "inapplicable",
                                 level="N/A"))
                continue
            assert d.loc[mask, col].isin(["failed", "passed", "unknown"]).all()
            failed |= d[col].eq("failed").to_numpy()
            for level in ["failed", "unknown"]:
                info = s.estimate(d[col].eq(level).to_numpy(), mask)[0]
                rows.append({**meta, **info, "status": "applied", "level": level})
        check(trial + " G4 failures", int(mask.sum()), int(failed[mask].sum()))
    return pd.DataFrame(rows)


def missingness(d, s):
    """Restrict missingness estimates to participants eligible for each question."""
    data, active = targets(d)
    age20 = d.RIDAGEYR.ge(20)
    flags = {k: (data[k].isna(), active[k]) for k in data}
    for k in ("RIDAGEYR female RIDRETH3 sbp_mean dbp_mean INDFMPIR insured usual_care education "
              "drinks_per_day clinical_cvd dm_status t2d_status ckd_proxy hypertension egfr_2021 "
              "antihtn_n_agents antihtn_n_classes antihtn_use_rx statin_use lipid_rx glucose_rx "
              "frs_10y_pct sprint_status esprit_status bproad_status coverage_s coverage_se coverage_all").split():
        flags[k] = (d[k].isna(), pd.Series(True, index=d.index))
    for k in d.filter(regex="^antihtn_class_"):
        flags[k] = (d[k].isna(), d.primary_cohort.eq(1))
    flags["pregnancy_unknown"] = (d.pregnancy_status.isin(["missing", "unknown"]),
                                  d.pregnancy_status.ne("outside_universe"))
    for k in ["education", "clinical_cvd"]:
        flags[k] = (d[k].isna(), age20)
    flags["drinks_per_day"] = (d.drinks_per_day.isna(), d.ALQ130.notna())
    flags["frs_10y_pct"] = (d.frs_10y_pct.isna(), d.RIDAGEYR.between(30, 74) & d.clinical_cvd.eq(0))
    at_risk = d.RIDAGEYR.between(30, 79) & ~d.clinical_cvd.eq(1)
    for state in ["missing_inputs", "out_of_range"]:
        flags["prevent_" + state] = (d.prevent_status.eq(state), at_risk)
    flags["incomplete_rx_list"] = (d.rx_status.eq("incomplete_or_unknown"), d.primary_cohort.eq(1))
    pops, groups = populations(d)
    domains = {**pops, **groups, "guideline_G4": pops["guideline"] & groups["G4"]}
    cycles = {"all": pops["adults"], **{k: d.survey_cycle.eq(k).to_numpy() for k in sorted(d.survey_cycle.unique())}}
    rows = []
    for k, (missing, active) in flags.items():
        y, eligible = missing.to_numpy(), active.to_numpy()
        for name, pop in domains.items():
            for cycle, cy in cycles.items():
                mask = pop & cy
                valid = mask & eligible
                info = s.estimate(y, valid)[0]
                assert info["n"] == np.count_nonzero(valid & y)
                if valid.any():
                    assert abs(info["estimate"] - 100 * np.average(y[valid], weights=s.w[valid])) < 1e-9
                rows.append(dict(variable=k, population=name, cycle=cycle, n_population=mask.sum(),
                                 n_outside=mask.sum() - valid.sum(), clinical_target=k in data, **info))
    missing = pd.DataFrame(rows)
    additional = [
        "antihtn_n_agents", "antihtn_n_classes", "antihtn_use_rx", "statin_use", "glucose_rx",
        "lipid_rx", "incomplete_rx_list", "t2d_status", "usual_care",
    ]
    missing["extension_input"] = missing.variable.isin(additional) | missing.variable.str.startswith("antihtn_class_")
    return missing
