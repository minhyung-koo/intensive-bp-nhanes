"""Observed-data sensitivity analysis using prescription-based treatment."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from analyze import coverage, populations, arr
from clinical import add_risk
from classify_trials import classify
from impute import rederive
from survey import Design


def calculate(path):
    full = pd.read_csv(path,low_memory=False,float_precision="round_trip")
    d = full.query("primary_cohort==1").reset_index(drop=True)
    design = Design(full,d)
    main = rederive(d)
    for key in ["htn_cohort","secondary_cohort","sprint_status","esprit_status",
                "bproad_status","coverage_all","htn_treated"]:
        np.testing.assert_equal(arr(main[key]),arr(d[key]))

    # Keep measured BP, medication counts and all other clinical inputs fixed.
    rx = main.copy()
    rx["htn_treated"] = d.antihtn_use_rx.astype("boolean")
    rx["hypertension"] = (rx.sbp_mean>=130) | (rx.dbp_mean>=80) | rx.htn_treated
    rx["htn_cohort"] = rx.hypertension.fillna(False)
    add_risk(rx)
    rx["secondary_cohort"] = (rx.htn_cohort & rx.RIDAGEYR.between(30,79) & ~rx.clinical_cvd
        & rx.prevent_status.eq("valid") & rx.prevent_cvd_10y_pct.ge(7.5)).fillna(False)
    rx["secondary_sbp_ge120"] = rx.secondary_cohort & rx.sbp_mean.ge(120)
    out,_ = classify(rx)
    rx[out.columns] = out
    for k in ["antihtn_n_agents","esprit_status","bproad_status","sprint_sbp_pass"]:
        np.testing.assert_equal(arr(rx[k]),arr(main[k]))

    frames = []
    base = populations(main)[0]
    for label,frame in [("primary",main),("inventory",rx)]:
        rows = []
        coverage(frame,design,rows)
        estimates = pd.DataFrame(rows).query("section in ['cumulative','gain','group','single']").copy()
        estimates["definition"] = label
        for name,mask in populations(frame)[0].items():
            ids = estimates.population.eq(name)
            estimates.loc[ids,"entered"] = (mask & ~base[name]).sum()
            estimates.loc[ids,"left"] = (~mask & base[name]).sum()
        frames.append(estimates)
    result = pd.concat(frames,ignore_index=True)
    for k in ["entered","left"]:
        result[k] = result[k].astype(int)
    keys = ["population","measure","level"]
    for name in ("cumulative","gain","group","single"):
        ref = pd.read_csv(f"results/{name}.csv").set_index(keys)
        actual = frames[0].query("section==@name").set_index(keys).loc[ref.index]
        cols = ["estimate","lo","hi","n","n_domain","us_estimate","us_lo","us_hi"]
        np.testing.assert_allclose(actual[cols],ref[cols],atol=1e-10)
    assert design.error.max()<1e-8
    result.to_csv(Path("results")/"rx_sensitivity.csv",index=False)


if __name__=="__main__":
    calculate(sys.argv[1])
