"""Sensitivity analyses for treatment definition and missing inputs."""

import numpy as np
import pandas as pd

from .donors import extend, inventory
from .estimates import arr, coverage, estimate, populations
from .imputation import M, clinical_draws, reclassify, rederive
from .survey import pool


def prescription_analysis(d, design, observed):
    """Change only the treatment input, then recalculate affected classifications."""
    main = rederive(d)
    for key in ["htn_cohort", "secondary_cohort", "sprint_status", "esprit_status",
                "bproad_status", "coverage_all", "htn_treated"]:
        np.testing.assert_equal(arr(main[key]), arr(d[key]))

    assert d.sequential_group.equals(main.sequential_group)

    # Keep measured BP, medication counts and all other clinical inputs fixed.
    rx = main.copy()
    rx["htn_treated"] = d.antihtn_use_rx.astype("boolean")
    reclassify(rx)
    for k in ["antihtn_n_agents", "esprit_status", "bproad_status", "sprint_sbp_pass"]:
        np.testing.assert_equal(arr(rx[k]), arr(main[k]))

    frames = []
    base = populations(main)[0]
    for label, frame in [("primary", main), ("inventory", rx)]:
        rows = []
        coverage(frame, design, rows)
        estimates = pd.DataFrame(rows).query("section in ['cumulative','gain','group','single']").copy()
        estimates["definition"] = label
        for name, mask in populations(frame)[0].items():
            ids = estimates.population.eq(name)
            estimates.loc[ids, "entered"] = (mask & ~base[name]).sum()
            estimates.loc[ids, "left"] = (~mask & base[name]).sum()
        frames.append(estimates)
    result = pd.concat(frames, ignore_index=True)
    for k in ["entered", "left"]:
        result[k] = result[k].astype(int)
    keys = ["population", "measure", "level"]
    for name in ("cumulative", "gain", "group", "single"):
        ref = observed.query("section == @name").set_index(keys)
        actual = frames[0].query("section==@name").set_index(keys).loc[ref.index]
        cols = ["estimate", "lo", "hi", "n", "n_domain", "us_estimate", "us_lo", "us_hi"]
        np.testing.assert_allclose(actual[cols], ref[cols], atol=1e-10)
    assert design.error.max() < 1e-8
    return result


def final_status(d, design):
    """Summarize any-trial coverage in each study population."""
    rows = []
    for pop, mask in populations(d)[0].items():
        for label, y in [("eligible", d.coverage_all.eq(1).fillna(False)),
                         ("indeterminate", d.coverage_all.isna())]:
            info = design.estimate(y.to_numpy(bool), mask)[0]
            rows.append(dict(section="cumulative", population=pop, measure="coverage_all",
                             level=label, **info))
    return pd.DataFrame(rows)


def imputation_analysis(d, design, prescriptions, workers):
    """Use each clinical draw for both sensitivity analyses before pooling."""
    source = inventory(prescriptions, d)
    identifiers = ["survey_cycle", "SEQN", "weight_mec_7p2", "strata", "psu"]
    baseline = final_status(d, design)
    for key in ("n_domain", "n"):
        baseline[key + "_min"] = baseline[key + "_max"] = baseline[key]

    clinical, extended, frames, diagnostics, audit = [], [], [], [], []
    for number, (values, mask, trace) in enumerate(clinical_draws(d, workers), 1):
        r = rederive(d, values, mask)
        clinical.append(final_status(r, design))
        audit.append(extend(d, r, source, number))
        assert d[identifiers].equals(r[identifiers])
        extended.append(final_status(r, design))
        frames.append(estimate(r, design))
        diagnostics.extend(trace)
        print(f"Completed imputation {number}/{M}", flush=True)

    comparison = pd.concat([
        baseline.assign(analysis="Observed"),
        pool(clinical).assign(analysis="Clinical MI"),
        pool(extended).assign(analysis="Extended MI"),
    ])
    columns = ("analysis population level n_domain_min n_domain_max n_min n_max "
               "estimate se lo hi us_estimate us_lo us_hi").split()
    draws = pd.concat(frames, keys=range(1, len(frames) + 1), names=["draw", "row"]).reset_index()
    tables = {
        "mi_comparison": comparison[columns],
        "mi_trace": pd.DataFrame(diagnostics, columns=["imputation", "sweep", "variable", "n", "mean", "sd"]),
        "extended_audit": pd.DataFrame(audit),
        "mi_draws": draws.query("section in ['cumulative','gain','group']").drop(columns="row"),
        "mi_pooled": pool(frames),
    }
    return tables, frames
