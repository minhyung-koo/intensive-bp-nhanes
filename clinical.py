import numpy as np
import pandas as pd


def check(label, actual, expected):
    if actual != expected:
        raise ValueError(f"{label}: expected {expected}, got {actual}")
    print(f"PASS  {label}: {actual}")


def yes(s):
    return s.map({1: True, 2: False}).astype("boolean")


def add_diabetes(d):
    dx = d["dm_self_report"] = yes(d.DIQ010.replace(3, 2))
    ins, pills = yes(d.DIQ050), yes(d.DIQ070)
    high = d.hba1c_pct >= 6.5
    d["dm_status"] = dx | high

    # 666 means onset before age one or duration under one month.
    # Keep only classifications supported by the full interval of plausible delays.
    onset = d.DID040.where(d.DID040.between(0, 80)).mask(d.DID040.eq(666), 0)
    years = (d.DID060.where(d.DID060 < 777) / d.DIQ060U.map({1: 12, 2: 1})).mask(d.DID060.eq(666), 0)
    delay = d.RIDAGEYR - onset - years
    low = (delay - d.DID040.eq(666) - d.DID060.eq(666)/12).mask(onset.eq(80))
    high_delay = delay.mask(d.RIDAGEYR.eq(80), np.inf)
    d["insulin_start_delay_years"] = delay.where(low.eq(high_delay) & (low >= 0))
    early = pd.Series(pd.NA, index=d.index, dtype="boolean")
    early[(low >= 0) & (high_delay <= 1)] = True
    early[low > 1] = False
    d["t1d_proxy"] = dx & ins & ~pills & early
    d["t2d_status"] = d.dm_status & ~d.t1d_proxy
    d["t2d_lab_only_assumption"] = ~dx & high

    # Omit inapplicable questionnaire branches only when combining medication evidence.
    d["insulin_skip"] = d.SDDSRVYR.eq(66) & d.DIQ010.isin([2, 3, 7, 9]) & d.DIQ050.isna()
    d["pill_skip"] = d.DIQ010.isin([2, 7, 9]) & d.DIQ160.ne(1) & d.DIQ070.isna()
    d["dm_med_current"] = d.glucose_rx | ins.mask(d.insulin_skip, False) | pills.mask(d.pill_skip, False)


def add_clinical(d):
    """Derive measurements, medical history and clinical indicators at examination."""
    age, late = d.RIDAGEYR, d.SDDSRVYR.eq(66)
    check("missing or invalid sex codes", int((~d.RIAGENDR.isin([1, 2])).sum()), 0)
    female = d["female"] = d.RIAGENDR.map({1: False, 2: True}).astype("boolean")
    eligible = female & age.between(20, 44) & d.RIDSTATR.eq(2)
    pregnancy = d.RIDEXPRG.map({1: "pregnant", 2: "not_pregnant", 3: "unknown"})
    d["pregnancy_status"] = pregnancy.fillna("missing").where(eligible, "outside_universe")

    # Average SBP and DBP separately. Retain valid zero DBP and never round.
    for label, kind in [("sbp", "SY"), ("dbp", "DI")]:
        old = d.filter(regex=f"^BPX{kind}[1-4]$").where(~late, axis=0)
        new = d.filter(regex=f"^BPXO{kind}[1-3]$").where(late, axis=0)
        readings = pd.concat([old, new], axis=1)
        d["n_"+label] = readings.count(axis=1)
        d[label+"_mean"] = readings.mean(axis=1).astype("Float64")
    d["sbp_band"] = pd.cut(d.sbp_mean, [-np.inf, 120, 140, np.inf], right=False,
                           labels=["<120", "120–<140", "≥140"])
    d["bp_skip"] = d.BPQ050A.isna() & (d.BPQ020.eq(2) | d.BPQ040A.eq(2))
    d["htn_treated"] = yes(d.BPQ050A).mask(d.bp_skip, False)
    d["hypertension"] = (d.sbp_mean >= 130) | (d.dbp_mean >= 80) | d.htn_treated

    d["history_in_universe"] = age >= 20
    history = {"prior_mi": "MCQ160E", "chd": "MCQ160C", "angina": "MCQ160D",
               "stroke": "MCQ160F", "hf": "MCQ160B"}
    for name, field in history.items():
        d[name] = yes(d[field]).where(d.history_in_universe)
    d["coronary_cvd"] = d.prior_mi | d.chd | d.angina
    d["clinical_cvd"] = d.coronary_cvd | d.stroke | d.hf
    smoking_now = d.SMQ040.map({1: True, 2: True, 3: False}).astype("boolean")
    d["current_smoker"] = yes(d.SMQ020) & smoking_now
    d["usual_care"] = yes(d.HUQ030.replace(3, 1))
    d["no_usual_care"] = ~d.usual_care
    d["insured"] = yes(d.HIQ011)
    d["education"] = d.DMDEDUC2.where((age >= 20) & d.DMDEDUC2.between(1, 5))
    d["drinks_per_day"] = d.ALQ130.where(d.ALQ130.between(1, 25)).clip(upper=15)
    d["dialysis_past_12m"] = yes(d.KIQ025).mask(d.KIQ025.isna() & d.KIQ022.eq(2), False)
    for name, src in zip("bmi waist_cm hba1c_pct scr_mg_dl tc_mg_dl hdl_mg_dl".split(),
                         "BMXBMI BMXWAIST LBXGH LBXSCR LBXTC LBDHDD".split()):
        d[name] = d[src].astype("Float64")
    add_diabetes(d)

    # CKD-EPI 2021 for PREVENT, ESPRIT and BPROAD. Historical MDRD for SPRINT only.
    scr = d.scr_mg_dl.where((age >= 18) & (d.scr_mg_dl > 0) & female.notna())
    q = scr / np.where(female, .7, .9)
    d["egfr_2021"] = (142 * q.clip(upper=1)**np.where(female, -.241, -.302)
                      * q.clip(lower=1)**-1.2 * .9938**age * np.where(female, 1.012, 1))
    mdrd = 175 * scr**-1.154 * age.where(age >= 18)**-.203
    mdrd *= np.where(female, .742, 1)
    mdrd *= np.where(d.RIDRETH1.eq(4), 1.212, 1)
    d["egfr_mdrd"] = mdrd.where(d.RIDRETH1.notna())
    d["egfr_esprit"] = d["egfr_bproad"] = d.egfr_2021
    ratio = 100*d.URXUMA / d.URXUCR.where(d.URXUCR > 0)
    uacr = d["uacr_mg_g"] = d.URDACT.fillna(ratio).astype("Float64")
    d["microalbuminuria"] = uacr.between(30, 300, inclusive="left")
    d["proteinuria_ge600"] = uacr >= 600
    d["ckd_proxy"] = (d.egfr_2021 < 60) | (uacr >= 30)
    d["alt_uln"] = pd.Series(np.where(late, np.where(female, 31, 40), np.where(female, 30, 47))).where(age>=50)
    d["ast_uln"] = pd.Series(np.where(late, np.where(female, 31, 37), 33)).where(age>=50)
    d["liver_enzyme_exclusion"] = ((d.LBXSATSI.astype("Float64") > 2*d.alt_uln)
                                   | (d.LBXSASSI.astype("Float64") > 2*d.ast_uln)).where(age>=50)
    d["dyslipidemia_esprit"] = (d.tc_mg_dl > 200) | (d.hdl_mg_dl < 40)
    d["bproad_obesity"] = (d.bmi >= 28) | (d.waist_cm >= np.where(female, 85, 90))
    d["sprint_cvd"] = d.coronary_cvd
    d["esprit_cvd"] = d["bproad_cvd"] = d.coronary_cvd | d.stroke
    d["sprint_egfr_excl"] = d.egfr_mdrd < 20
    d["esprit_egfr_excl"] = d.egfr_esprit < 45
    d["bproad_egfr_excl"] = d.egfr_bproad < 30
    d["bproad_scr_excl"] = d.scr_mg_dl > 2


# Both scores use 10-year total CVD risk in percentage points.
def add_risk(d):
    cols = """RIDAGEYR tc_mg_dl hdl_mg_dl sbp_mean egfr_2021 dm_status current_smoker
              htn_treated statin_use""".split()
    values = d[cols].to_numpy(float, na_value=np.nan)
    age, tc, hdl, sbp, gfr, dm, smoke, tx, statin = values.T
    free = d.clinical_cvd.eq(False).fillna(False)
    female = d.female.to_numpy(bool)

    # D'Agostino 2008 laboratory model. The SBP coefficient depends on treatment.
    def sex(men, women):
        return np.where(female, women, men)

    valid = free & d.RIDAGEYR.between(30, 74) & (tc>0) & (hdl>0) & (sbp>0) & np.isfinite(tx)
    beta = np.where(tx == 1, sex(1.99881, 2.82263), sex(1.93303, 2.76157))
    lp = (sex(3.06117, 2.32888)*np.log(d.RIDAGEYR.where(valid))
          + sex(1.12370, 1.20904)*np.log(tc) - sex(.93263, .70833)*np.log(hdl)
          + beta*np.log(sbp) + sex(.65451, .52873)*smoke + sex(.57367, .69154)*dm
          - sex(23.9802, 26.1931))
    d["frs_10y_pct"] = (100*(1-sex(.88936, .95012)**np.exp(lp))).where(valid)

    # Khan 2024 PREVENT base model. Transform lipids once. Do not clip inputs.
    within = (d.sbp_mean.between(90, 200) & d.tc_mg_dl.between(130, 320)
              & d.hdl_mg_dl.between(20, 100) & d.egfr_2021.between(15, 140))
    missing = d[cols].isna().any(axis=1) | d.clinical_cvd.isna()
    d["prevent_status"] = np.select(
        [d.clinical_cvd.fillna(False).to_numpy(bool), ~d.RIDAGEYR.between(30, 79),
         missing, ~within.fillna(False).to_numpy(bool)],
        ["prevalent_cvd", "age_out_of_range", "missing_inputs", "out_of_range"], "valid")
    # Center age, non-HDL and HDL. Use separate slopes above and below
    # 110 mm Hg for systolic pressure and 60 mL/min/1.73 m² for eGFR.
    a, n, h = (age-55)/10, (tc-hdl)*.02586-3.5, (hdl*.02586-1.3)/.3
    low, high = (np.minimum(sbp, 110)-110)/20, (np.maximum(sbp, 110)-130)/20
    k, e = (60-np.minimum(gfr, 60))/15, (90-np.maximum(gfr, 60))/15
    # Both coefficient vectors follow the same order as these model terms.
    terms = np.column_stack([np.ones(len(d)), a, n, h, low, high, dm, smoke, k, e, tx, statin,
                             tx*high, statin*n, a*n, a*h, a*high, a*dm, a*smoke, a*k])
    men = [-3.031168, .7688528, .0736174, -.0954431, -.4347345, .3362658, .7692857, .4386871,
           .5378979, .0164827, .288879, -.1337349, -.0475924, .150273, -.0517874, .0191169,
           -.1049477, -.2251948, -.0895067, -.1543702]
    women = [-3.307728, .7939329, .0305239, -.1606857, -.2394003, .360078, .8667604, .5360739,
             .6045917, .0433769, .3151672, -.1477655, -.0663612, .1197879, -.0819715, .0306769,
             -.0946348, -.27057, -.078715, -.1637806]
    eta = sex(terms @ men, terms @ women)
    d["prevent_cvd_10y_pct"] = pd.Series(100/(1+np.exp(-eta))).where(d.prevent_status.eq("valid"))
