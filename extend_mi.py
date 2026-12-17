"""Complete residual trial inputs within each clinical imputation."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from build_cohort import KEY, medication_flags
from impute import M, targets, rederive
from clinical import add_risk
from classify_trials import classify, TRIALS

RX = ["antihtn_n_agents", "antihtn_n_classes", "antihtn_use_rx", "statin_use",
      "lipid_rx", "glucose_rx", "insulin_rx"]
STATUS = [t+"_status" for t in TRIALS] + ["coverage_all"]
SPECIAL = {"h00024", "c00049", "c00040", "c00019", "c00099"}


def background_flags(other):
    return [int(other[k]) if pd.notna(other.get(k)) else 0
            for k in ["antihtn_n_agents_min", "glucose_rx", "lipid_rx"]]


def prescriptions(path):
    """Read the pooled inventory or the three public NHANES prescription files."""
    path = Path(path)
    if path.is_file():
        return pd.read_csv(path, low_memory=False)
    files = {f.stem.upper(): f for f in path.glob("*") if f.suffix.lower() == ".xpt"}
    cycles = {"RXQ_RX_H": "2013-2014", "RXQ_RX_I": "2015-2016", "P_RXQ_RX": "2017-March2020"}
    parts = []
    for name, cycle in cycles.items():
        try:
            raw = pd.read_sas(files[name], format="xport", encoding="utf-8")
        except UnicodeDecodeError:
            raw = pd.read_sas(files[name], format="xport", encoding="latin1")
        parts.append(raw.assign(survey_cycle=cycle))
    return pd.concat(parts, ignore_index=True)


def inventory(path, d):
    raw = prescriptions(path)
    raw = raw.merge(d[KEY].assign(idx=d.index), on=KEY, validate="many_to_one")
    raw = raw.astype(object).where(raw.notna(), None)
    records = [[] for _ in range(len(d))]
    for row in raw.to_dict("records"):
        records[row["idx"]].append(row)
    assert all(records)
    incomplete = d[RX].isna().any(axis=1).to_numpy()
    known = np.array([all(v["RXDUSE"]==2 or (v["RXDDRGID"] and
                      not v["RXDDRUG"].endswith("- UNSPECIFIED")) for v in a) for a in records])
    people = np.flatnonzero(known & ~incomplete)
    products, owners, classes, background = [], [], [], []
    for i in people:
        for pos,v in enumerate(records[i]):
            if v["RXDUSE"]!=1:
                continue
            item = medication_flags([dict(v,RXDCOUNT=1)])
            tags = set()
            if item["antihtn_use_rx"]:
                tags.add("h00024")
            if set(item["antihtn_classes"]) & {"loop","thiazide","mra","other_potassium_sparing"}:
                tags.add("c00049")
            if item["antihtn_use_rx"] or (v["RXDRSC1"] or "").startswith("I"):
                tags.add("c00040")
            if item["lipid_rx"]:
                tags.add("c00019")
            if item["glucose_rx"]:
                tags.add("c00099")
            other = medication_flags(records[i][:pos]+records[i][pos+1:]) if len(records[i])>1 else {}
            background.append(background_flags(other))
            products.append(v)
            owners.append(i)
            classes.append(tags)
    pools = {k:np.array([j for j,t in enumerate(classes) if k in t]) for k in SPECIAL}
    pools[None] = np.arange(len(products))
    return records, np.flatnonzero(incomplete), people, products, np.array(owners), pools, np.array(background)


def complete_inputs(r, source, number):
    records, missing, people, products, owners, pools, background = source
    rng = np.random.default_rng(20262217+number)
    # Randomize donor weights at the nested PSU level within each draw.
    idx = pd.factorize(pd.MultiIndex.from_frame(r[["strata","psu"]]))[0]
    weights = rng.exponential(size=idx.max()+1)[idx]
    def donor(distance, ids):
        k = min(5,len(ids))
        near = np.argpartition(distance,k-1)[:k]
        p = weights[ids[near]]
        return rng.choice(near,p=p/p.sum())

    # Distances reflect clinical similarity, interview cycle and the survey weight.
    def matrix(spec):
        cols = []
        for field,scale in spec.items():
            x = r[field].to_numpy(float,na_value=np.nan)
            cols.append((np.where(np.isfinite(x),x,np.nanmedian(x))-np.nanmedian(x))/scale)
        cyc = pd.get_dummies(r.survey_cycle).to_numpy(float)
        return np.column_stack([*cols,cyc*.5,np.log(r.weight_mec_7p2)*.3])

    core = dict(RIDAGEYR=15,female=1.5,bmi=8,hba1c_pct=1.5)
    x = matrix(dict(**core,htn_treated=.25,sbp_mean=25,dbp_mean=20,dm_status=.5,
                    clinical_cvd=1,hf=1,egfr_2021=35,tc_mg_dl=50,hdl_mg_dl=25))
    insulin = r.DIQ050.eq(1).to_numpy()
    pills = r.DIQ070.eq(1).to_numpy()
    x = np.column_stack([x,insulin*2,pills*2])
    sizes = np.array([len(a) if a[0]["RXDUSE"]==1 else 0 for a in records])
    fields = RX + [k for k in r if k.startswith("antihtn_class_")]
    observed = r[fields].astype(float).to_numpy()
    def compatible(i, flags):
        return all(np.isnan(observed[i,j]) or pd.isna(flags[k]) or flags[k]==observed[i,j] for j,k in enumerate(fields))

    # Replace only unknown slots. Keep observed products and class-only evidence.
    filled = []
    for i in missing:
        rows = records[i].copy()
        dist = cdist(x[i:i+1],x,"sqeuclidean")[0]
        if rows[0]["RXDUSE"]!=1:
            rows = records[people[donor(dist[people],people)]]
        else:
            dist += (np.log1p(sizes)-np.log1p(sizes[i]))**2*4
            for j,v in enumerate(rows):
                code = v["RXDDRGID"]
                if code and code not in SPECIAL:
                    continue
                pool = pools[code]
                who = owners[pool]
                delta = dist[who].copy()
                # Compare the remaining regimen when replacing one unidentified item.
                if len(rows)==1:
                    delta += 12*(sizes[who]!=1)
                else:
                    other = medication_flags(rows[:j]+rows[j+1:])
                    bg = background_flags(other)
                    delta += cdist([bg],background[pool],"sqeuclidean")[0]*3
                indication = v["RXDRSC1"]
                if indication and indication[0].isalpha():
                    delta += np.array([(products[z]["RXDRSC1"] or "")[:3]!=indication[:3]
                                       for z in pool])*5.
                for attempt in range(100):
                    a = donor(delta,who)
                    candidate = dict(products[pool[a]], RXDCOUNT=len(rows))
                    trial = rows.copy()
                    trial[j] = candidate
                    flags = medication_flags(trial)
                    if compatible(i,flags):
                        rows = trial
                        break
                    delta[a] = np.inf
                else:
                    raise ValueError("No compatible prescription donor")
        flags = medication_flags(rows)
        assert compatible(i,flags) and flags["antihtn_n_agents"]>=r.antihtn_n_agents_min.iat[i]
        filled.append({k:flags[k] for k in fields})
    updates = pd.DataFrame(filled,index=missing).astype(float)
    assert updates.notna().all().all()
    for k in fields:
        r[k] = r[k].astype(float).fillna(updates[k])
    assert not r[fields].isna().any().any()
    assert (r.antihtn_n_agents.ge(r.antihtn_n_classes)).all()
    assert r.antihtn_use_rx.eq(r.antihtn_n_agents.gt(0)).all()
    assert (r.statin_use<=r.lipid_rx).all() and (r.insulin_rx<=r.glucose_rx).all()
    r["antihtn_n_agents_min"] = r.antihtn_n_agents
    r["antihtn_agent_band"] = r.antihtn_n_agents.clip(upper=4).astype(int).astype(str).replace("4","≥4")
    r["dm_med_current"] = r.dm_med_current.fillna(r.glucose_rx.astype(bool))

    # Impute the unresolved diabetes proxy, never a trial decision or a fictitious age.
    unknown = r.t1d_proxy.isna()
    y = matrix(dict(**core,egfr_2021=40))
    onset = r.DID040.where(r.DID040.between(0,80)).fillna(r.RIDAGEYR).to_numpy()
    known = r.t1d_proxy.notna() & r.dm_self_report
    for i in r.index[unknown]:
        assert r.dm_self_report.iat[i]
        ok = known.copy()
        for k in ["DIQ050","DIQ070"]:
            if r[k].iat[i] in (1,2):
                ok &= r[k].eq(r[k].iat[i])
        ids = np.flatnonzero(ok)
        dist = cdist(y[i:i+1],y[ids],"sqeuclidean")[0]
        if 0<=r.DID040.iat[i]<=80:
            dist += ((onset[i]-onset[ids])/8)**2
        r.at[i,"t1d_proxy"] = r.t1d_proxy.iat[ids[donor(dist,ids)]]
    r["t2d_status"] = r.dm_status & ~r.t1d_proxy
    for i in r.index[r.usual_care.isna()]:
        ids = np.flatnonzero(r.usual_care.notna())
        dist = cdist(x[i:i+1],x[ids],"sqeuclidean")[0]
        r.at[i,"usual_care"] = r.usual_care.iat[ids[donor(dist,ids)]]
    r["no_usual_care"] = ~r.usual_care
    return unknown


def run(path):
    d = pd.read_pickle("work/adults.pkl")
    source = inventory(path,d)
    inputs, eligible = targets(d)
    mask = inputs.isna() & eligible
    metrics, prior = [], []
    for number in range(1,M+1):
        values = pd.read_pickle(f"work/clinical{number:02d}.pkl")
        r = rederive(d,values,mask)
        before = r[STATUS].copy()
        prior.append(r[["coverage_all","secondary_cohort","htn_cohort"]])
        proxy = complete_inputs(r,source,number)
        add_risk(r)
        r["secondary_cohort"] = (r.htn_cohort & r.RIDAGEYR.between(30,79) & ~r.clinical_cvd
            & r.prevent_status.eq("valid") & r.prevent_cvd_10y_pct.ge(7.5)).fillna(False)
        r["secondary_sbp_ge120"] = r.secondary_cohort & r.sbp_mean.ge(120)
        out, reasons = classify(r)
        r[out.columns] = out
        assert r[STATUS].notna().all().all()
        assert r.sequential_group.ne("unassigned").all()
        for k in STATUS:
            assert (before[k].isna() | before[k].eq(r[k])).all()
            assert (d[k].isna() | d[k].eq(r[k].astype(float))).all()
        for trial,criteria in reasons.items():
            assert np.array_equal(criteria.fillna(False).all(axis=1),r[trial+"_status"])
        assert not r.loc[r.RIDAGEYR.ge(50),["t1d_proxy","dm_med_current","t2d_status"]].isna().any().any()
        assert r.dm_med_current.notna().all()
        assert r.t2d_status.notna().all()
        assert (r.t1d_proxy | r.t2d_status).eq(r.dm_status).all()
        assert not (r.t1d_proxy & r.t2d_status).any()
        prev = before.coverage_all.isna()
        meds = d.antihtn_n_agents.isna()
        stats = dict(draw=number,rx_records_people=len(source[1]),unknown_agent_counts=int(meds.sum()),
                     assigned_agents=int(r.loc[meds,"antihtn_n_agents"].sum()),
                     assigned_bp_users=int(r.loc[meds,"antihtn_use_rx"].sum()),
                     unknown_type=int(proxy.sum()),assigned_type1=int(r.loc[proxy,"t1d_proxy"].sum()),
                     assigned_type2=int(r.loc[proxy,"t2d_status"].sum()),prior_unknown=int(prev.sum()),
                     now_eligible=int(r.loc[prev,"coverage_all"].sum()),now_ineligible=int((~r.loc[prev,"coverage_all"]).sum()),
                     final_unknown=int(r.coverage_all.isna().sum()),guideline_before=int(prior[-1].secondary_cohort.sum()),
                     guideline_after=int(r.secondary_cohort.sum()))
        for k in ["glucose_rx","lipid_rx","statin_use","insulin_rx","usual_care"]:
            stats["imputed_"+k] = int(d[k].isna().sum())
            stats["positive_"+k] = int(r.loc[d[k].isna(),k].sum())
        metrics.append(stats)
        cols = RX + [k for k in r if k.startswith("antihtn_class_")]
        cols += """survey_cycle SEQN strata psu weight_mec_7p2 primary_cohort htn_cohort
            secondary_cohort secondary_sbp_ge120 prevent_cvd_10y_pct frs_10y_pct
            dm_status t1d_proxy t2d_status dm_med_current egfr_2021 egfr_mdrd htn_treated
            clinical_cvd bmi waist_cm hba1c_pct scr_mg_dl hdl_mg_dl tc_mg_dl ckd_proxy
            uacr_mg_g prior_mi chd angina stroke hf current_smoker sbp_band usual_care
            antihtn_agent_band antihtn_n_agents_min""".split()
        r[cols+list(out)].to_pickle(f"work/mi{number:02d}.pkl")
        print(number,stats["prior_unknown"],stats["now_eligible"],stats["final_unknown"],flush=True)
    pd.DataFrame(metrics).to_csv("results/extended_audit.csv",index=False)
    pd.concat(prior,keys=range(1,M+1)).to_pickle("work/clinical_only.pkl")


if __name__=="__main__":
    run(sys.argv[1])
