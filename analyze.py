"""Estimate survey coverage, characteristics, failures and missingness."""
from itertools import product, combinations
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t
from survey import Design
from impute import targets, M
from classify_trials import TRIALS, OMITTED

OUT = Path("results")
BANDS = ["<120","120–<140","≥140"]
AGENTS = ["0","1","2","3","≥4","unknown"]
GROUPS = ["G1","G2","G3","G4","unassigned"]
STAGES = ["coverage_s","coverage_se","coverage_all"]
KEY = ["section","population","measure","level"]
tests = []


def check(name,expected,actual,ok=None):
    if ok is None:
        ok = expected==actual
    tests.append([name,expected,actual,"PASS" if ok else "FAIL"])
    pd.DataFrame(tests,columns=["test","expected","actual","status"]).to_csv(OUT/"checks.csv",index=False)
    if not ok:
        raise AssertionError(tests[-1])


def arr(x):
    return x.to_numpy(float,na_value=np.nan)


def populations(d):
    pops = dict(adults=np.ones(len(d),bool),htn=arr(d.htn_cohort)==1,guideline=arr(d.secondary_cohort)==1)
    groups = {"adults":pops["adults"],**{g:d.sequential_group.eq(g).to_numpy(bool) for g in GROUPS},
              "new":arr(d.newly_eligible)==1}
    return pops,groups


def coverage(d,s,rows):
    pops,groups = populations(d)
    trials = {k:arr(d[k+"_status"]) for k in TRIALS}
    stages = {k:arr(d[k]) for k in STAGES}
    overlaps = {}
    for size in (2,3):
        for keys in combinations(trials,size):
            x = np.stack([trials[k] for k in keys])
            overlaps["+".join(keys)] = np.where((x==0).any(0),0,np.where((x==1).all(0),1,np.nan))
    patterns = d.trial_pattern.to_numpy(str)
    combos = {",".join(p):patterns==",".join(p) for p in product(["0","1","NA"],repeat=3)}
    assert np.all(sum(combos.values())==1)
    assert np.all(sum(groups[k] for k in GROUPS)==1)
    assert np.array_equal(groups["G4"],stages["coverage_all"]==0)
    assert np.array_equal(groups["new"],(trials["sprint"]==0)&(stages["coverage_all"]==1))
    for j,k in enumerate(STAGES,1):
        part = np.array(list(trials.values())[:j])
        assert np.array_equal(stages[k]==1,(part==1).any(0))
        assert np.array_equal(stages[k]==0,(part==0).all(0))
    for pop,mask in pops.items():
        def record(section,key,level,y,unit="%"):
            info = s.estimate(y,mask,unit)[0]
            rows.append(dict(section=section,population=pop,measure=key,level=level,**info))
            return info
        for section,items in [("single",trials),("overlap",overlaps),("cumulative",stages)]:
            for key,v in items.items():
                for label,y in [("eligible",v==1),("ineligible",v==0),("indeterminate",np.isnan(v))]:
                    record(section,key,label,y)
        for key,y in combos.items():
            record("pattern","S,E,B",key,y)
        for key,y in groups.items():
            record("group",key,"member",y)
        gains = []
        for name,i,j in [("esprit",0,1),("bproad",1,2),("both",0,2)]:
            before = (stages[STAGES[i]]==1).astype(int)
            after = (stages[STAGES[j]]==1).astype(int)
            gain = after-before
            assert gain.min()>=0 and np.array_equal(gain,arr(d["gain_"+name]))
            info = record("gain",name,"absolute",gain,"pp")
            gains.append([info[k] for k in ["n","estimate","us_estimate"]])
            base = s.totals(mask*before)
            if base.sum()>0:
                rel = s.interval(*s.ratio(s.totals(mask*gain),base,100),s.df(s.totals(mask)))
                rows.append(dict(section="gain",population=pop,measure=name,level="relative",
                                 unit="%",n_domain=mask.sum(),n_valid=int(before[mask].sum()),
                                 den_m=base.sum(),n=info["n"],**rel))
        np.testing.assert_allclose(np.add(*gains[:2]),gains[2],atol=1e-10)


def treatment(d):
    # Questionnaire treatment remains an input to cohort and risk definitions.
    return {"agents":{k:d.antihtn_agent_band.eq(k).to_numpy() for k in AGENTS}}


def measures(d):
    for k in ("RIDAGEYR INDFMPIR sbp_mean dbp_mean bmi waist_cm hba1c_pct drinks_per_day "
              "scr_mg_dl egfr_2021 uacr_mg_g tc_mg_dl hdl_mg_dl frs_10y_pct prevent_cvd_10y_pct "
              "antihtn_n_classes").split():
        yield k,"mean",arr(d[k]),"mean"
    flags = ("female insured usual_care dm_status prior_mi chd angina stroke hf current_smoker "
             "ckd_proxy lipid_rx glucose_rx").split()
    flags += ["antihtn_class_"+k for k in "acei arb ccb thiazide loop beta_blocker mra other".split()]
    for k in flags:
        yield k,"yes",arr(d[k]),"%"
    yield "RIDAGEYR","80+",arr(d.RIDAGEYR)>=80,"%"
    for k,codes in [("RIDRETH3",[1,2,3,4,6,7]),("education",range(1,6))]:
        x = arr(d[k])
        for code in codes:
            yield k,str(code),np.where(np.isfinite(x),x==code,np.nan),"%"
    for band in BANDS:
        yield "sbp_band",band,d.sbp_band.eq(band).to_numpy(),"%"
    for k,cats in treatment(d).items():
        assert (sum(cats.values())==1).all()
        for code,y in cats.items():
            yield k,code,y,"%"
    count = arr(d.antihtn_n_classes)
    for i in range(5):
        yield "class_count",str(i) if i<4 else "≥4",count==i if i<4 else count>=4,"%"
    yield "class_count","unknown",np.isnan(count),"%"


def characteristics(d,s,rows,observed):
    groups = populations(d)[1]
    for k,level,y,unit in measures(d):
        parts = {}
        for pop,mask in groups.items():
            info,line,den = s.estimate(y,mask,unit,observed and unit=="mean")
            rows.append(dict(section="profile",population=pop,measure=k,level=level,**info))
            parts[pop] = line,den
        # Difference of two domain estimators with shared PSU contributions.
        (a,da),(b,db) = parts["new"],parts["G1"]
        diff = [v-w for v,w in zip(a,b)]
        df = s.df(da+db) if da.sum()*db.sum()>0 else 0
        rows.append(dict(section="contrast",population="new-G1",measure=k,level=level,
                         unit="pp" if unit=="%" else "difference",**s.interval(*diff,df)))
    bands = {k:d.sbp_band.eq(k).to_numpy() for k in BANDS}
    assert (sum(bands.values())==1).all()
    for pop,mask in groups.items():
        for k,cats in treatment(d).items():
            for category,x in cats.items():
                for band,y in bands.items():
                    info = s.estimate(y,mask & x)[0]
                    rows.append(dict(section="sbp",population=pop,measure=k+"="+category,level=band,**info))


def estimate(d,s,observed=False):
    rows = []
    coverage(d,s,rows)
    characteristics(d,s,rows,observed)
    return pd.DataFrame(rows)

def reasons(d,s):
    mask = d.secondary_cohort.eq(1).to_numpy() & d.sequential_group.eq("G4").to_numpy()
    check("Guideline G4",1320,mask.sum())
    applied = {k.split("_check_")[1] for k in d if "_check_" in k}
    rows = []
    for trial in TRIALS:
        failed = np.zeros(len(d),bool)
        for name in sorted(applied | set(OMITTED[trial])):
            col = trial+"_check_"+name
            meta = dict(trial=trial,criterion=name,n_domain=mask.sum(),den_m=s.w[mask].sum())
            if col not in d:
                rows.append(dict(**meta,status="omitted" if name in OMITTED[trial] else "inapplicable",
                                 level="N/A"))
                continue
            assert d.loc[mask,col].isin(["failed","passed","unknown"]).all()
            failed |= d[col].eq("failed").to_numpy()
            for level in ["failed","unknown"]:
                info = s.estimate(d[col].eq(level).to_numpy(),mask)[0]
                rows.append({**meta,**info,"status":"applied","level":level})
        check(trial+" G4 failures",int(mask.sum()),int(failed[mask].sum()))
    return pd.DataFrame(rows)


def missingness(d,s):
    data,active = targets(d)
    age20 = d.RIDAGEYR.ge(20)
    flags = {k:(data[k].isna(),active[k]) for k in data}
    for k in ("RIDAGEYR female RIDRETH3 sbp_mean dbp_mean INDFMPIR insured usual_care education "
              "drinks_per_day clinical_cvd dm_status t2d_status ckd_proxy hypertension egfr_2021 "
              "antihtn_n_agents antihtn_n_classes antihtn_use_rx statin_use lipid_rx glucose_rx "
              "frs_10y_pct sprint_status esprit_status bproad_status coverage_s coverage_se coverage_all").split():
        flags[k] = (d[k].isna(),pd.Series(True,index=d.index))
    for k in d.filter(regex="^antihtn_class_"):
        flags[k] = (d[k].isna(),d.primary_cohort.eq(1))
    flags["pregnancy_unknown"] = (d.pregnancy_status.isin(["missing","unknown"]),
                                  d.pregnancy_status.ne("outside_universe"))
    for k in ["education","clinical_cvd"]:
        flags[k] = (d[k].isna(),age20)
    flags["drinks_per_day"] = (d.drinks_per_day.isna(),d.ALQ130.notna())
    flags["frs_10y_pct"] = (d.frs_10y_pct.isna(),d.RIDAGEYR.between(30,74)&d.clinical_cvd.eq(0))
    at_risk = d.RIDAGEYR.between(30,79)&~d.clinical_cvd.eq(1)
    for state in ["missing_inputs","out_of_range"]:
        flags["prevent_"+state] = (d.prevent_status.eq(state),at_risk)
    flags["incomplete_rx_list"] = (d.rx_status.eq("incomplete_or_unknown"),d.primary_cohort.eq(1))
    pops,groups = populations(d)
    domains = {**pops,**groups,"guideline_G4":pops["guideline"]&groups["G4"]}
    cycles = {"all":pops["adults"],**{k:d.survey_cycle.eq(k).to_numpy() for k in sorted(d.survey_cycle.unique())}}
    rows = []
    for k,(missing,active) in flags.items():
        y,eligible = missing.to_numpy(),active.to_numpy()
        for name,pop in domains.items():
            for cycle,cy in cycles.items():
                mask = pop&cy
                valid = mask&eligible
                info = s.estimate(y,valid)[0]
                assert info["n"]==np.count_nonzero(valid&y)
                if valid.any():
                    assert abs(info["estimate"]-100*np.average(y[valid],weights=s.w[valid]))<1e-9
                rows.append(dict(variable=k,population=name,cycle=cycle,n_population=mask.sum(),
                                 n_outside=mask.sum()-valid.sum(),imputation_target=k in data,**info))
    return pd.DataFrame(rows)


def pool(frames):
    # Pool estimates and their survey variances only when all M draws are estimable.
    out = frames[0][KEY+["unit"]].copy()
    for frame in frames:
        assert frame[KEY].equals(out[KEY])
    def stack(k):
        return np.stack([frame[k].to_numpy(float) for frame in frames])
    for k in ["n_domain","n_valid","n","den_m"]:
        z = stack(k)
        out[k+"_mean"],out[k+"_min"],out[k+"_max"] = z.mean(0),z.min(0),z.max(0)
    nu = stack("df").min(0)
    for prefix in ["","us_"]:
        q,u = stack(prefix+"estimate"),stack(prefix+"se")**2
        n = np.isfinite(q+u).sum(0)
        mean,within,between = q.mean(0),u.mean(0),q.var(0,ddof=1)
        between[~(np.ptp(q,axis=0)>1e-12) & (n==M)] = 0
        var = within+(1+1/M)*between
        # Barnard-Rubin small-sample degrees of freedom, using minimum domain df.
        with np.errstate(divide="ignore",invalid="ignore"):
            lam = (1+1/M)*between/var
            obs = nu*(nu+1)/(nu+3)*(1-lam)
            df = np.where(between==0,nu,1/(lam**2/(M-1)+1/obs))
            good = (n==M)&(df>0)
            half = t.ppf(.975,np.where(good,df,np.nan))*np.sqrt(var)
        for key,val in dict(estimate=mean,se=np.sqrt(var),lo=mean-half,hi=mean+half,df=df,
                            within=within,between=between).items():
            out[prefix+key] = np.where(good,val,np.nan)
        # A nonempty sparse cell can support a point even with zero domain df.
        out[prefix+"estimate"] = mean
        out[prefix+"m_valid"] = n
    return out


def independent(d,s,results):
    # Recompute observed estimates directly from person-level weighted residuals.
    from scipy.stats import t as student
    pops,groups = populations(d)
    w = d.weight_mec_7p2/1e6
    maxerr = 0
    count = 0
    for row in results.itertuples():
        if row.section in ["profile","contrast","sbp"]:
            continue
        mask = pd.Series(pops[row.population])
        den = mask.copy()
        if row.section=="gain":
            y = d["gain_"+row.measure].eq(1)
            if row.level=="relative":
                den &= d["coverage_se" if row.measure=="bproad" else "coverage_s"].eq(1)
        elif row.section=="pattern":
            y = d.trial_pattern.eq(row.level)
        elif row.section=="group":
            y = pd.Series(groups[row.measure])
        else:
            keys = row.measure.split("+") if row.section!="cumulative" else list(TRIALS)[:STAGES.index(row.measure)+1]
            a = d[[k+"_status" for k in keys]]
            yes = a.eq(1).all(axis=1) if row.section=="overlap" else a.eq(1).any(axis=1)
            no = a.eq(0).any(axis=1) if row.section=="overlap" else a.eq(0).all(axis=1)
            y = dict(eligible=yes,ineligible=no,indeterminate=~(yes|no))[row.level]
        num = mask & y
        assert row.n==num.sum()
        p = w[num].sum()/w[den].sum()
        z = pd.DataFrame({"pct":100*w*(num.astype(float)-p*den)/w[den].sum(),"total":w*num})
        by_psu = z.groupby([d.strata,d.psu]).sum()
        assert len(by_psu)==s.size
        by_h = by_psu.groupby(level=0)
        se = np.sqrt(by_h.var().mul(by_h.size(),axis=0).sum())
        for tag,pt,err in [("",100*p,se.pct),("us_",w[num].sum(),se.total)]:
            if tag and row.level=="relative":
                continue
            lo,hi = student.interval(.95,row.df,loc=pt,scale=err) if err else (pt,pt)
            actual = [getattr(row,tag+k) for k in ["estimate","se","lo","hi"]]
            maxerr = max(maxerr,np.max(np.abs(np.array(actual)-[pt,err,lo,hi])))
            count += 1
    check(f"Independent survey estimates and CIs ({count})","max error <1e-8",maxerr,maxerr<1e-8)

def compare_mi(d, design):
    """Compare identical participants and clinical draws before and after extension."""
    clinical = pd.read_pickle("work/clinical_only.pkl")
    rows = []
    for strategy in ["Observed", "Clinical MI", "Extended MI"]:
        frames = []
        for j in range(1,2 if strategy=="Observed" else M+1):
            if strategy=="Observed":
                z = d
            elif strategy=="Clinical MI":
                z = clinical.loc[j]
            else:
                z = pd.read_pickle(f"work/mi{j:02d}.pkl")
                old = clinical.loc[j]
                assert not (old.secondary_cohort & ~z.secondary_cohort).any()
                assert d.statin_use[~old.secondary_cohort & z.secondary_cohort].isna().all()
            frame = []
            for pop,field in zip(["adults","htn","guideline"],[None,"htn_cohort","secondary_cohort"]):
                mask = np.ones(len(d),bool) if not field else z[field].eq(1).to_numpy(bool)
                for label,y in [("eligible",z.coverage_all.eq(1).fillna(False)),
                                ("indeterminate",z.coverage_all.isna())]:
                    info = design.estimate(y.to_numpy(bool),mask)[0]
                    frame.append(dict(section="cumulative",population=pop,measure="coverage_all",level=label,**info))
            frames.append(pd.DataFrame(frame))
        if strategy=="Observed":
            a=frames[0]
            for key in ["n_domain","n"]:
                a[key+"_min"]=a[key+"_max"]=a[key]
        else:
            a=pool(frames)
        a["analysis"]=strategy
        rows.append(a)
    cols="analysis population level n_domain_min n_domain_max n_min n_max estimate se lo hi us_estimate us_lo us_hi".split()
    pd.concat(rows)[cols].to_csv(OUT/"mi_comparison.csv",index=False)



def main(path):
    f = pd.read_csv(path,low_memory=False,float_precision="round_trip")
    d = f.query("primary_cohort==1").reset_index(drop=True)
    assert d.equals(pd.read_pickle("work/adults.pkl"))
    s = Design(f,d)
    compare_mi(d,s)
    check("MEC / strata / PSUs / df",(33657,54,109,55),
          (int((f.weight_mec_7p2>0).sum()),len(set(s.h)),s.size,s.df(s.totals(np.ones(len(d))))))
    check("Adults / hypertension / guideline / SBP subset",(19109,9690,2915,2534),
          tuple(int(d[k].sum()) for k in ["primary_cohort","htn_cohort","secondary_cohort","secondary_sbp_ge120"]))
    check("Confirmed pregnancies in adults",0,int(d.RIDEXPRG.eq(1).sum()))
    observed = estimate(d,s,True)
    independent(d,s,observed)
    profiles = observed.query('section=="profile"')
    check("Profile columns",7,profiles.population.nunique())
    for k in ["agents","class_count","sbp_band","education","RIDRETH3"]:
        sums = profiles.loc[profiles.measure==k].groupby("population").estimate.sum()
        np.testing.assert_allclose(sums,100)
    counts = observed.query('section=="sbp"').groupby(["population","measure"])
    check("Within-stratum SBP partitions",42,int((counts.n.sum()==counts.n_valid.first()).sum()))
    failure = reasons(d,s)
    missing = missingness(d,s)
    check("Missingness cells cross-checked",len(missing),int((missing.n_domain==missing.n_valid).sum()))
    for section,table in observed.groupby("section"):
        table.dropna(axis=1,how="all").to_csv(OUT/(section+".csv"),index=False)
    failure.to_csv(OUT/"reasons.csv",index=False)
    missing = missing.rename(columns={"imputation_target":"clinical_target"})
    missing["extension_input"] = missing.variable.isin(["antihtn_n_agents","antihtn_n_classes",
        "antihtn_use_rx","statin_use","glucose_rx","lipid_rx","incomplete_rx_list","t2d_status","usual_care"]) | missing.variable.str.startswith("antihtn_class_")
    missing.to_csv(OUT/"missingness.csv",index=False)
    frames = []
    trace = pd.read_csv(OUT/"mi_trace.csv")
    x,active = targets(d)
    n_targets = int((x.isna()&active).sum().sum())
    check("Clinical imputed cells per chain",n_targets,int(trace.query("sweep==1").groupby("imputation").n.sum().min()),
          trace.groupby(["imputation","sweep"]).n.sum().eq(n_targets).all())
    for i in range(1,M+1):
        draw = pd.read_pickle(f"work/mi{i:02d}.pkl")
        assert d[["survey_cycle","SEQN","weight_mec_7p2","strata","psu"]].equals(
            draw[["survey_cycle","SEQN","weight_mec_7p2","strata","psu"]])
        r = d.copy()
        r[draw.columns] = draw
        frames.append(estimate(r,s))
    check("Observed + MI coverage monotonicity, additivity and partition",M+1,len(frames)+1)
    long = pd.concat(frames,keys=range(1,M+1),names=["draw","row"]).reset_index()
    long.query("section in ['cumulative','gain','group']").drop(columns="row").to_csv(OUT/"mi_draws.csv",index=False)
    pooled = pool(frames)
    check("All main MI coverage and gain cells",M,int(pooled.query("section in ['cumulative','gain']").m_valid.min()))
    diff = []
    for prefix in ["","us_"]:
        for j in pooled.query("section in ['cumulative','gain']").index:
            if not np.isfinite(pooled.loc[j,prefix+"se"]):
                continue
            points = [f.loc[j,prefix+"estimate"] for f in frames]
            variances = [f.loc[j,prefix+"se"]**2 for f in frames]
            from statistics import mean,variance
            total = mean(variances)+(1+1/M)*variance(points)
            diff.extend([mean(points)-pooled.loc[j,prefix+"estimate"],np.sqrt(total)-pooled.loc[j,prefix+"se"]])
    delta = max(map(abs,diff))
    check("Rubin pooled coverage and gain estimates and SEs","<1e-8",delta,delta<1e-8)
    check("Largest Taylor SE / CI difference","<1e-8",s.error.max(),s.error.max()<1e-8)
    check("Intervals checked",">0",s.checked,s.checked>0)
    pooled.to_csv(OUT/"mi_pooled.csv",index=False)


if __name__=="__main__":
    import sys
    main(sys.argv[1])
