import argparse
import json
from itertools import combinations
from math import exp, log
from pathlib import Path

import numpy as np
import pandas as pd

KEY = ["survey_cycle", "SEQN"]


def check(label, actual, expected):
    if actual != expected:
        raise ValueError(f"{label}: expected {expected}, got {actual}")
    print(f"PASS  {label}: {actual}")


def merge_releases(folder):
    """Assemble the participant file from locally downloaded NHANES transport files."""
    releases = [("2013-2014", "H"), ("2015-2016", "I"), ("2017-March2020", "P")]
    modules = "BPQ DIQ GHB TCHOL HDL BIOPRO ALB_CR BMX MCQ SMQ ALQ KIQ_U HUQ HIQ".split()
    files = {p.stem.upper(): p for p in folder.iterdir() if p.suffix.lower() == ".xpt"}
    frames = []
    for cycle, suffix in releases:
        def read(module):
            name = f"P_{module}" if suffix == "P" else f"{module}_{suffix}"
            if name not in files:
                raise FileNotFoundError(f"Missing NHANES module {name}.XPT")
            try:
                return pd.read_sas(files[name], format="xport", encoding="utf-8")
            except UnicodeDecodeError:
                return pd.read_sas(files[name], format="xport", encoding="cp1252")

        # Left joins retain participants with no measurements in a given module.
        people = read("DEMO").set_index("SEQN", verify_integrity=True)
        people["survey_cycle"] = cycle
        bp_module = "BPXO" if suffix == "P" else "BPX"
        for module in [bp_module, *modules]:
            data = read(module).set_index("SEQN", verify_integrity=True)
            if not data.index.isin(people.index).all():
                raise ValueError(f"Unmatched participant in {cycle} {module}")
            people = people.join(data.add_prefix(module + "__"), how="left")
        rx = read("RXQ_RX").set_index("SEQN")
        if set(rx.index) != set(people.index):
            raise ValueError(f"Prescription records do not match DEMO in {cycle}")
        people["rx_records_json"] = pd.Series({
            seqn: group.to_json(orient="records", double_precision=15)
            for seqn, group in rx.groupby(level=0, sort=False)
        })
        frames.append(people.reset_index())
    return pd.concat(frames, ignore_index=True)


def read_master(path):
    """Read the required variables and construct the pooled examination design."""
    fields = """survey_cycle SEQN SDDSRVYR RIDSTATR RIDAGEYR RIAGENDR RIDRETH1 RIDRETH3
        RIDEXPRG DMDEDUC2 INDFMPIR HIQ011 HUQ030 WTMEC2YR WTMECPRP SDMVSTRA SDMVPSU
        BPQ020 BPQ040A BPQ050A DIQ010 DIQ160 DID040 DIQ050 DID060 DIQ060U DIQ070
        MCQ160B MCQ160C MCQ160D MCQ160E MCQ160F KIQ022 KIQ025 SMQ020 SMQ040 ALQ130
        LBXGH LBXTC LBDHDD LBXSCR LBXSATSI LBXSASSI BMXBMI BMXWAIST URDACT URXUMA
        URXUCR rx_records_json""".split()
    for prefix, count in [("BPX", 4), ("BPXO", 3)]:
        fields += [f"{prefix}{kind}{i}" for kind in ("SY", "DI") for i in range(1, count+1)]

    def short(name):
        return name.split("__")[-1]

    if Path(path).is_dir():
        source = merge_releases(Path(path))
        d = source.loc[:, [c for c in source if short(c) in fields]]
    else:
        d = pd.read_csv(path, usecols=lambda c: short(c) in fields)
    d = d.rename(columns=short)
    if not d.columns.is_unique or set(d) != set(fields) or d[KEY].isna().any().any():
        raise ValueError("Check master columns and participant keys.")
    check("rows / duplicate keys", (len(d), int(d.duplicated(KEY).sum())), (35706, 0))

    # Some XPT zeros were exported as 2**-260, including valid zero DBP readings.
    numeric = d.select_dtypes("number")
    zeros = numeric.eq(2.0**-260)
    d[numeric.columns] = numeric.mask(zeros, 0)
    check("zero MEC weights", int(d[["WTMEC2YR", "WTMECPRP"]].eq(0).sum().sum()), 2049)
    late = d.SDDSRVYR.eq(66)
    d["weight_mec_7p2"] = (2*d.WTMEC2YR).where(~late, 3.2*d.WTMECPRP) / 7.2
    d["strata"], d["psu"] = d.SDMVSTRA, d.SDMVPSU
    d["mec"] = d.weight_mec_7p2.gt(0) & d.RIDSTATR.eq(2)
    design = d.loc[d.mec, ["strata", "psu"]]
    if (design.isna().any().any() or d.weight_mec_7p2.isna().any()
            or not d.RIDSTATR.eq(2).equals(d.weight_mec_7p2.gt(0))):
        raise ValueError("Incomplete design or inconsistent MEC status.")
    strata, psus = design.strata.nunique(), len(design.drop_duplicates())
    check("MEC / strata / nested PSUs / df", (len(design), strata, psus, psus-strata),
          (33657, 54, 109, 55))
    check("strata by release", design.groupby(d.SDDSRVYR).strata.nunique().tolist(), [15, 15, 24])
    return d


# Exact ingredient matches avoid counting eye drops and topical products.
BP_CLASSES = {
    "acei": "BENAZEPRIL CAPTOPRIL ENALAPRIL FOSINOPRIL LISINOPRIL PERINDOPRIL QUINAPRIL RAMIPRIL TRANDOLAPRIL",
    "arb": "AZILSARTAN CANDESARTAN EPROSARTAN IRBESARTAN LOSARTAN OLMESARTAN TELMISARTAN VALSARTAN",
    "ccb": "AMLODIPINE DILTIAZEM FELODIPINE NIFEDIPINE NISOLDIPINE VERAPAMIL",
    "thiazide": "CHLORTHALIDONE HYDROCHLOROTHIAZIDE INDAPAMIDE METHYCLOTHIAZIDE METOLAZONE",
    "loop": "BUMETANIDE FUROSEMIDE TORSEMIDE",
    "beta_blocker": "ACEBUTOLOL ATENOLOL BETAXOLOL BISOPROLOL CARVEDILOL LABETALOL METOPROLOL NADOLOL NEBIVOLOL PROPRANOLOL TIMOLOL",
    "mra": "EPLERENONE SPIRONOLACTONE",
    "central": "CLONIDINE GUANFACINE METHYLDOPA",
    "peripheral": "DOXAZOSIN PRAZOSIN TERAZOSIN",
    "direct_vasodilator": "HYDRALAZINE MINOXIDIL",
    "renin_inhibitor": "ALISKIREN",
    "other_potassium_sparing": "AMILORIDE TRIAMTERENE",
}
BP = {drug: cls for cls, drugs in BP_CLASSES.items() for drug in drugs.split()}
BP["ETHACRYNIC ACID"] = "loop"
OTHER = {"central", "peripheral", "direct_vasodilator", "renin_inhibitor", "other_potassium_sparing"}
STATINS = set("ATORVASTATIN FLUVASTATIN LOVASTATIN PITAVASTATIN PRAVASTATIN ROSUVASTATIN SIMVASTATIN".split())
LIPIDS = set("""ALIROCUMAB BEZAFIBRATE CHOLESTYRAMINE COLESEVELAM COLESTIPOL EVOLOCUMAB
    EZETIMIBE FENOFIBRATE GEMFIBROZIL ICOSAPENT NIACIN""".split())
LIPIDS.update({"FENOFIBRIC ACID", "OMEGA-3 POLYUNSATURATED FATTY ACIDS"})
GLUCOSE = set("""ACARBOSE ALBIGLUTIDE ALOGLIPTIN CANAGLIFLOZIN CHLORPROPAMIDE DAPAGLIFLOZIN
    DULAGLUTIDE EMPAGLIFLOZIN ERTUGLIFLOZIN EXENATIDE GLIMEPIRIDE GLIPIZIDE GLYBURIDE
    LINAGLIPTIN LIRAGLUTIDE LIXISENATIDE METFORMIN MIGLITOL NATEGLINIDE PIOGLITAZONE
    REPAGLINIDE SAXAGLIPTIN SEMAGLUTIDE SITAGLIPTIN""".split())


def medication_flags(rows):
    """Summarize one person's inventory. Unknowns affect only relevant drug groups."""
    codes, drugs, review = set(), set(), set()
    none = len(rows) == 1 and rows[0]["RXDUSE"] == 2
    complete, class_only, dm_indication = True, False, False
    for row in rows:
        name = (row["RXDDRUG"] or "").strip().upper()
        code = (row["RXDDRGID"] or "").strip().lower()
        codes.add(code)
        complete &= row["RXDUSE"] == 1 and row["RXDCOUNT"] == len(rows) and bool(code and name)
        class_only |= name.endswith("- UNSPECIFIED")
        if not code or not name or name.endswith("- UNSPECIFIED"):
            if not none:
                review.add(code or name or "unknown")
            continue
        parts = {s.strip() for s in name.split(";")}
        drugs.update(parts)
        reasons = [row[f"RXDRSC{i}"] or "" for i in (1, 2, 3)]
        if parts & {"BROMOCRIPTINE", "COLESEVELAM"}:
            dm_indication |= any(c.startswith(("E10", "E11", "E12", "E13")) for c in reasons)
        # Flag ambiguous uses. Count systemic BP ingredients independently of reported reason.
        if parts & BP.keys() and not any(c.startswith(("I10", "I11", "I12", "I13", "I14", "I15")) for c in reasons):
            review.add(code)
        if parts & {"ALFUZOSIN", "SILODOSIN", "TAMSULOSIN", "SOTALOL", "NIMODIPINE"}:
            review.add(code)

    def use(positive, ambiguous=False):
        if positive:
            return True
        return False if none or (complete and not ambiguous) else pd.NA

    # Unspecified antihypertensive, diuretic or cardiovascular products can hide BP agents.
    agents = drugs & BP.keys()
    classes = {BP[a] for a in agents}
    bp_unknown = bool(codes & {"h00024", "c00049", "c00040"})
    exact = none or (complete and not bp_unknown)
    minimum = max(len(agents), int("h00024" in codes))
    statin = bool(drugs & STATINS) or "c00173" in codes
    insulin = any(a.startswith("INSULIN") for a in drugs)
    # A partly identified inventory can still resolve a specific drug class.
    status = "mapped" if complete and not class_only else "incomplete_or_unknown"
    out = {
        "rx_status": "none_reported" if none else status,
        "rx_review_ids": sorted(review), "rx_ingredients": sorted(drugs),
        "antihtn_ingredients": sorted(agents), "antihtn_classes": sorted(classes),
        "antihtn_n_agents_min": minimum, "antihtn_n_agents": len(agents) if exact else pd.NA,
        "antihtn_n_classes": len(classes) if exact else pd.NA,
        "antihtn_use_rx": use(minimum > 0, bp_unknown),
        # c00019 establishes lipid treatment but cannot establish statin status.
        "statin_use": use(statin, bool(codes & {"c00019", "c00040"})),
        "lipid_rx": use(statin or drugs & LIPIDS or "c00019" in codes, "c00040" in codes),
        "insulin_rx": use(insulin, "c00099" in codes),
        "glucose_rx": use(insulin or drugs & GLUCOSE or dm_indication or "c00099" in codes),
    }
    for cls in BP_CLASSES:
        out["antihtn_class_"+cls] = use(cls in classes, bp_unknown)
    out["antihtn_class_other"] = use(classes & OTHER, bp_unknown)
    return out


def add_medications(d, raw_path):
    records = d.pop("rx_records_json").map(json.loads)
    rows = records.explode()
    rx = pd.DataFrame(rows.tolist()).join(d.loc[rows.index, KEY].reset_index(drop=True))
    check("linked prescription rows", len(rx), 72803)
    products = rx.loc[rx.RXDDRGID.fillna("").ne(""), ["RXDDRGID", "RXDDRUG"]].drop_duplicates()
    counts = (products.RXDDRGID.nunique(), products.RXDDRUG.nunique(), len(products))
    check("medication codes / names / pairs", counts, (963, 963, 963))
    if raw_path:
        raw = pd.read_csv(raw_path)
        if set(raw) != set(rx):
            raise ValueError("Prescription CSV and embedded JSON have different fields.")

        def ordered(frame):
            return frame[raw.columns].replace("", np.nan).sort_values(list(raw)).reset_index(drop=True)

        pd.testing.assert_frame_equal(ordered(rx), ordered(raw), check_exact=True)
        print("PASS  all prescription fields match the external CSV")
    else:
        print("SKIP  external CSV comparison (embedded records used)")
    med = pd.DataFrame.from_records(records.map(medication_flags).tolist()).convert_dtypes()
    med["antihtn_agent_band"] = (med.antihtn_n_agents.clip(upper=4).astype("string")
                                 .replace("4", "≥4").fillna("unknown"))
    return d.join(med, validate="one_to_one")


# Nullable Boolean operations preserve unknown answers unless the result is certain.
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
def add_risk(d, *, validate=True):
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
    # Reference counts apply only to the full, observed cohort.
    if validate:
        verify_scores(d, cols)


def verify_scores(d, cols):
    """Check the vector formulas against independent scalar calculations."""
    errors = [0., 0.]
    names = cols + ["female", "frs_10y_pct", "prevent_cvd_10y_pct"]
    for age, tc, hdl, bp, g, dm, s, tx, z, female, frs, risk in d[names].itertuples(index=False, name=None):
        if pd.notna(frs):
            if female:
                v = 2.32888*log(age)+1.20904*log(tc)-.70833*log(hdl)+(2.82263 if tx else 2.76157)*log(bp)
                p = 1-.95012**exp(v+.52873*s+.69154*dm-26.1931)
            else:
                v = 3.06117*log(age)+1.12370*log(tc)-.93263*log(hdl)+(1.99881 if tx else 1.93303)*log(bp)
                p = 1-.88936**exp(v+.65451*s+.57367*dm-23.9802)
            errors[0] = max(errors[0], abs(100*p-frs))
        if pd.isna(risk):
            continue
        a, n, h = age/10-5.5, tc*.02586-hdl*.02586-3.5, (hdl*.02586-1.3)/.3
        low, high = min(bp-110, 0)/20, max(bp-130, -20)/20
        k, e = max(60-g, 0)/15, min(90-g, 30)/15
        if female:
            v = (-3.307728+.7939329*a+(.0305239+.1197879*z-.0819715*a)*n
                 +(-.1606857+.0306769*a)*h-.2394003*low+(.360078-.0663612*tx-.0946348*a)*high
                 +(.8667604-.27057*a)*dm+(.5360739-.078715*a)*s
                 +(.6045917-.1637806*a)*k+.0433769*e+.3151672*tx-.1477655*z)
        else:
            v = (-3.031168+.7688528*a+(.0736174+.150273*z-.0517874*a)*n
                 +(-.0954431+.0191169*a)*h-.4347345*low+(.3362658-.0475924*tx-.1049477*a)*high
                 +(.7692857-.2251948*a)*dm+(.4386871-.0895067*a)*s
                 +(.5378979-.1543702*a)*k+.0164827*e+.288879*tx-.1337349*z)
        errors[1] = max(errors[1], abs(100/(1+exp(-v))-risk))
    np.testing.assert_allclose(errors, 0, atol=1e-8, rtol=0)
    check("scores (FRS / PREVENT)", (int(d.frs_10y_pct.count()), int(d.prevent_cvd_10y_pct.count())),
          (11427, 10928))
    print(f"PASS  maximum absolute errors (percentage points): {errors[0]:.2e}, {errors[1]:.2e}")


def add_cohorts(d):
    """Derive nested study populations and verify unweighted counts by release."""
    steps = {
        "interviewed": (d.SEQN.notna(), [10175, 9971, 15560]),
        "MEC": (d.mec, [9813, 9544, 14300]),
        "age >=18": (d.RIDAGEYR >= 18, [5924, 5735, 8965]),
        "BP measured": ((d.n_sbp > 0) & (d.n_dbp > 0), [5716, 5571, 8024]),
        "primary_cohort": (d.RIDEXPRG.ne(1), [5657, 5504, 7948]),
        "htn_cohort": (d.hypertension, [2630, 2755, 4305]),
        "age 30-79": (d.RIDAGEYR.between(30, 79), [2235, 2308, 3671]),
        "CVD absent": (~d.clinical_cvd, [1900, 1924, 2998]),
        "valid PREVENT": (d.prevent_status.eq("valid"), [1665, 1670, 2510]),
        "secondary_cohort": (d.prevent_cvd_10y_pct >= 7.5, [843, 831, 1241]),
        "secondary_sbp_ge120": (d.sbp_mean >= 120, [730, 730, 1074]),
    }
    # Each step narrows the previous population. The SBP threshold applies only
    # to the descriptive subset, after the guideline cohort is defined.
    keep = pd.Series(True, index=d.index)
    flags = {}
    for name, (condition, expected) in steps.items():
        keep = keep & condition.fillna(False).astype(bool)
        flags[name] = keep
        actual = keep.groupby(d.SDDSRVYR).sum().reindex([8, 9, 66]).tolist()
        check(f"{name} (2013–14 / 2015–16 / 2017–Mar 2020 / pooled)",
              actual + [int(keep.sum())], expected + [sum(expected)])
    for name in ["primary_cohort", "htn_cohort", "secondary_cohort", "secondary_sbp_ge120"]:
        d[name] = flags[name]
    d["study_population"] = d.primary_cohort
    check("unknown hypertension status among adults", int(d.hypertension[d.primary_cohort].isna().sum()), 12)
    check("unknown CVD history among hypertensive adults aged 30–79",
          int(d.clinical_cvd[flags["age 30-79"]].isna().sum()), 47)
    status = d.prevent_status[flags["CVD absent"]]
    check("PREVENT inputs missing / out of range", (int(status.eq("missing_inputs").sum()),
                                         int(status.eq("out_of_range").sum())), (532, 445))


def verify_design(d):
    """Compare two Taylor variance formulas for totals and nested proportions."""
    totals = d[["primary_cohort", "htn_cohort", "secondary_cohort"]].mul(d.weight_mec_7p2, axis=0)
    for num, den in [("htn_cohort", "primary_cohort"), ("secondary_cohort", "primary_cohort"),
                     ("secondary_cohort", "htn_cohort")]:
        ratio = totals[num].sum() / totals[den].sum()
        totals[num+"/"+den] = (totals[num]-ratio*totals[den]) / totals[den].sum()
    # Include zero-contribution PSUs by restricting only to the full MEC design.
    psus = totals.loc[d.mec].groupby([d.strata, d.psu]).sum()
    centered = pairwise = 0
    for _, block in psus.groupby(level=0):
        z = block.to_numpy()
        n = len(z)
        centered += n/(n-1) * ((z-z.mean(axis=0))**2).sum(axis=0)
        pairwise += sum((i-j)**2 for i, j in combinations(z, 2))/(n-1)
    np.testing.assert_allclose(centered, pairwise, rtol=1e-12, atol=0)
    print("PASS  design variances for three totals and three ratios")


def build_cohort(master_path, medication_path=None):
    """Return all participants with derived measures and cohort membership flags."""
    d = read_master(master_path)
    d = add_medications(d, medication_path)
    add_clinical(d)
    add_risk(d)
    add_cohorts(d)
    verify_design(d)
    return d


def write_cohort(cohort, path):
    """Encode binary values as 0/1 and retain missing values as empty CSV fields."""
    flags = ["mec", "primary_cohort", "htn_cohort", "secondary_cohort", "secondary_sbp_ge120"]
    first = KEY + flags
    out = cohort[first + [col for col in cohort if col not in first]].copy()
    for col in out.select_dtypes(include="bool"):
        out[col] = out[col].astype("Int8")
    for col in ["rx_review_ids", "rx_ingredients", "antihtn_ingredients", "antihtn_classes"]:
        out[col] = out[col].map(json.dumps)
    out["SEQN"] = out.SEQN.astype("int64")
    out.to_csv(path, index=False, encoding="utf-8-sig", lineterminator="\n")
    print(f"Wrote {len(out):,} participants and {len(out.columns)} columns to {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Construct NHANES blood pressure study cohorts.")
    parser.add_argument("master", type=Path, help="NHANES XPT directory or merged participant CSV")
    parser.add_argument("medications", nargs="?", type=Path, help="Optional prescription CSV for comparison")
    parser.add_argument("-o", "--output", type=Path, help="Save the validated participant table as CSV")
    args = parser.parse_args()
    if args.output:
        if args.output.suffix.lower() != ".csv":
            parser.error("The output must be a CSV file.")
        if args.output.resolve() in {p.resolve() for p in (args.master, args.medications) if p}:
            parser.error("Choose an output path different from both inputs.")
    cohort = build_cohort(args.master, args.medications)
    if args.output:
        write_cohort(cohort, args.output)
