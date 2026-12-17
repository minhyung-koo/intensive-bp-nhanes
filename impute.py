"""Chained predictive mean matching for sporadic clinical missingness."""
import contextlib
import io
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.linalg import cholesky, cho_solve, solve_triangular
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits
from clinical import add_clinical, add_risk
from classify_trials import classify, TRIALS

SEED, M, SWEEPS = 20261217, 20, 10
LAB = "LBXGH LBXTC LBDHDD LBXSCR LBXSATSI LBXSASSI URDACT BMXBMI BMXWAIST".split()
HIST = "MCQ160B MCQ160C MCQ160D MCQ160E MCQ160F".split()
LOG = {"LBXGH","LBXSCR","LBXSATSI","LBXSASSI","URDACT","BMXBMI"}


def targets(d):
    # Restricted questionnaire items use their original respondent universes.
    x = d[LAB].copy().astype(float)
    x["URDACT"] = d.uacr_mg_g
    for k in HIST + ["DIQ050","DIQ070"]:
        x[k] = d[k].map({1:1.,2:0.})
    x["DIQ010"] = d.dm_self_report
    for k in ["htn_treated","current_smoker","dialysis_past_12m"]:
        x[k] = d[k]
    x["DID040"] = d.DID040.where(d.DID040.between(0,80))
    x["insulin_years"] = d.DID060.where(d.DID060 < 666) / d.DIQ060U.map({1:12,2:1})
    eligible = pd.DataFrame(True,index=x.index,columns=x.columns)
    for k in HIST+["dialysis_past_12m"]:
        eligible[k] = d.RIDAGEYR.ge(20)
    eligible["DIQ050"] = d.SDDSRVYR.ne(66) | d.DIQ010.eq(1)
    eligible["DIQ070"] = d.DIQ010.isin([1,3]) | d.DIQ160.eq(1) | d.DIQ070.notna()
    eligible["DID040"] = d.DIQ010.eq(1) & d.DID040.ne(666)
    eligible["insulin_years"] = d.DIQ050.eq(1) & d.DID060.ne(666)
    return x, eligible


def predictors(d):
    # The design has nested indicators. Ridge regularization handles collinearity.
    age = (d.RIDAGEYR-50)/10
    x = pd.DataFrame(dict(age=age, age2=age**2, female=d.female, sex_age=d.female*age,
                          sbp=d.sbp_mean, dbp=d.dbp_mean, log_weight=np.log(d.weight_mec_7p2)))
    for k in ["glucose_rx","insulin_rx","lipid_rx","statin_use","antihtn_n_agents_min",
              "antihtn_use_rx","insured","usual_care","INDFMPIR","education"]:
        x[k+"_na"] = d[k].isna().astype(int)
        x[k] = d[k].fillna(d[k].mean())
    x = (x-x.mean()) / x.std().replace(0,1)
    ids = d[["survey_cycle","RIDRETH3","strata"]].astype(str)
    ids["nested_psu"] = ids.strata + "_" + d.psu.astype(str)
    return np.column_stack([np.ones(len(d)),x,pd.get_dummies(ids,dtype=float)])


def complete(d, number):
    """One independently initialized chain. Keep the last sweep."""
    rng = np.random.default_rng(SEED+number)
    data, active = targets(d)
    missing = data.isna() & active
    raw = data.to_numpy(float,copy=True)
    x = data.copy()
    for k in LOG:
        x[k] = np.log1p(x[k])
    x = ((x-x.mean())/x.std()).to_numpy(float)
    # Structural cells are neutral as predictors and never receive imputations.
    x[~active.to_numpy()] = 0.
    fixed = predictors(d)
    draws, plans, trace = raw.copy(), [], []
    for j,k in enumerate(data):
        dest = np.flatnonzero(missing[k])
        if not len(dest):
            continue
        obs = np.flatnonzero(data[k].notna() & active[k])
        x[dest,j] = rng.choice(x[obs,j],len(dest))
        plans.append((j,k,obs,dest,fixed[obs].T@fixed[obs]))
    for step in range(1,SWEEPS+1):
        for j,k,obs,dest,gram in plans:
            # Draw coefficients under a ridge prior with extra shrinkage for design indicators.
            other = np.arange(x.shape[1]) != j
            a, b = fixed[obs], x[obs][:,other]
            target = x[obs,j]
            cross = a.T@b
            g = np.block([[gram,cross],[cross.T,b.T@b]])
            penalty = np.ones(len(g))
            penalty[0] = 1e-7
            penalty[26:fixed.shape[1]] = 5
            g.flat[::len(g)+1] += penalty
            rhs = np.r_[a.T@target,b.T@target]
            L = cholesky(g, lower=True, check_finite=False)
            coef = cho_solve((L,True),rhs,check_finite=False)
            sigma = np.sqrt(max(target@target-rhs@coef,1e-10)/rng.chisquare(len(obs)))
            sampled = coef+sigma*solve_triangular(L.T,rng.normal(size=len(g)),check_finite=False)
            cut = fixed.shape[1]
            y0 = a@coef[:cut]+b@coef[cut:]
            y1 = fixed[dest]@sampled[:cut]+x[dest][:,other]@sampled[cut:]
            # Type-1 PMM selects one of the five closest observed donors.
            if k in ["DID040","insulin_years"]:
                donor = []
                for idx,pred in zip(dest,y1):
                    age = d.RIDAGEYR.iat[idx]
                    partner = "insulin_years" if k=="DID040" else "DID040"
                    used = draws[idx,data.columns.get_loc(partner)]
                    limit = age - (used if np.isfinite(used) else 0)
                    pool = np.flatnonzero(raw[obs,j]<=limit)
                    if not len(pool):
                        pool = np.flatnonzero(raw[obs,j]<=age)
                    donor.append(obs[rng.choice(pool[np.argsort(abs(y0[pool]-pred))[:5]])])
                donor = np.array(donor)
            else:
                near = cKDTree(y0[:,None]).query(y1[:,None],k=5)[1]
                donor = obs[near[np.arange(len(dest)),rng.integers(5,size=len(dest))]]
            x[dest,j] = x[donor,j]
            draws[dest,j] = raw[donor,j]
            trace.append((number,step,k,len(dest),draws[dest,j].mean(),draws[dest,j].std()))
    filled = pd.DataFrame(draws,index=d.index,columns=data.columns)
    assert filled.notna().equals(data.notna() | missing)
    assert data.where(~missing).equals(filled.where(~missing))
    return filled, missing, trace


def rederive(d, values=None, mask=None):
    """Reconstruct clinical fields, risk, population membership and all trial statuses."""
    r = d.copy()
    if values is not None:
        for k in LAB + HIST + ["DIQ010","DIQ050","DIQ070","DID040"]:
            vals = 2-values[k] if k in HIST+["DIQ010","DIQ050","DIQ070"] else values[k]
            r.loc[mask[k],k] = vals[mask[k]]
        duration = mask.insulin_years
        r.loc[duration,"DID060"] = values.insulin_years[duration]
        r.loc[duration,"DIQ060U"] = 2
    for k in ["glucose_rx","statin_use"]:
        r[k] = r[k].astype("boolean")
    with contextlib.redirect_stdout(io.StringIO()):
        add_clinical(r)
    # Keep skip paths fixed to what was actually asked.
    insulin = r.DIQ050.map({1:True,2:False}).astype("boolean").mask(d.insulin_skip.eq(1),False)
    pills = r.DIQ070.map({1:True,2:False}).astype("boolean").mask(d.pill_skip.eq(1),False)
    r["dm_med_current"] = r.glucose_rx | insulin | pills
    if values is not None:
        for k in ["current_smoker","htn_treated","dialysis_past_12m"]:
            r[k] = values[k].astype("boolean")
    r["hypertension"] = (r.sbp_mean>=130) | (r.dbp_mean>=80) | r.htn_treated
    add_risk(r)
    r["htn_cohort"] = r.hypertension.fillna(False)
    r["secondary_cohort"] = (r.htn_cohort & r.RIDAGEYR.between(30,79) & ~r.clinical_cvd
                             & r.prevent_status.eq("valid") & r.prevent_cvd_10y_pct.ge(7.5)).fillna(False)
    r["secondary_sbp_ge120"] = r.secondary_cohort & r.sbp_mean.ge(120)
    out,_ = classify(r)
    r[out.columns] = out
    return r


def run_one(number):
    with threadpool_limits(limits=1):
        d = pd.read_pickle("work/adults.pkl")
        values,mask,trace = complete(d,number)
        r = rederive(d,values,mask)
        cols = list(values) + ["sbp_mean","dbp_mean","RIDAGEYR","female","RIAGENDR","RIDRETH3",
                "survey_cycle","SEQN","weight_mec_7p2","psu","strata","primary_cohort",
                "secondary_cohort","htn_cohort","secondary_sbp_ge120","sequential_group",
                "newly_eligible","trial_pattern","coverage_s","coverage_se","coverage_all",
                "gain_esprit","gain_bproad","gain_both","prevent_cvd_10y_pct","frs_10y_pct",
                "dm_status","t2d_status","egfr_2021","egfr_mdrd","htn_treated","clinical_cvd",
                "bmi","waist_cm","hba1c_pct","scr_mg_dl","hdl_mg_dl","tc_mg_dl","ckd_proxy",
                "uacr_mg_g","prior_mi","chd","angina","stroke","hf","current_smoker","sbp_band"]
        cols += [t+"_status" for t in TRIALS]
        r.loc[:,r.columns.intersection(cols)].to_pickle(f"work/mi{number:02d}.pkl")
        return trace


def run(path,workers=3):
    from concurrent.futures import ProcessPoolExecutor
    Path("work").mkdir(exist_ok=True)
    Path("results").mkdir(exist_ok=True)
    d = pd.read_csv(path,low_memory=False,float_precision="round_trip").query("primary_cohort==1").reset_index(drop=True)
    original = rederive(d)
    for k in ["htn_cohort","secondary_cohort","coverage_all","sprint_status","esprit_status","bproad_status"]:
        np.testing.assert_equal(d[k].to_numpy(float),original[k].to_numpy(float,na_value=np.nan))
    assert d.sequential_group.equals(original.sequential_group)
    d.to_pickle("work/adults.pkl")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        traces = list(pool.map(run_one,range(1,M+1)))
    pd.DataFrame(sum(traces,[]),columns=["imputation","sweep","variable","n","mean","sd"]).to_csv(
        "results/mi_trace.csv",index=False)


if __name__=="__main__":
    import sys
    run(sys.argv[1])
