"""Step 2: NHANES 원자료에 파생변수를 붙이는 검토용 코드.

실행 시 Python 3.10 이상과 pandas, NumPy가 필요합니다. 기본 입력은 Step 1 CSV 세 개이고,
--master, --medications, --drug-dictionary로 경로를 바꿀 수 있습니다.
모든 원본 열과 행을 유지하고, 중복 별칭은 저장하지 않습니다.
코호트 플래그와 시험 판정에 필요한 입력까지만 만듭니다.
*_draft 열은 부록 A7의 잠정 정의입니다.
"""

import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd


CYCLES = {"2013-2014": 2.0, "2015-2016": 2.0, "2017-March2020": 3.2}
LATE_CYCLE = "2017-March2020"

# Multum 분류에서 성분 단위로 적용할 계열. 복합제 자체의 분류명은
# 개별 성분과 일대일 대응하지 않으므로 성분 단일제의 분류를 참조합니다.
BP_CLASSES = {
    "ANGIOTENSIN CONVERTING ENZYME (ACE) INHIBITORS": "acei",
    "ANGIOTENSIN II INHIBITORS": "arb",
    "CALCIUM CHANNEL BLOCKING AGENTS": "ccb",
    "THIAZIDE AND THIAZIDE-LIKE DIURETICS": "thiazide",
    "LOOP DIURETICS": "loop",
    "BETA-ADRENERGIC BLOCKING AGENTS": "beta_blocker",
    "ALDOSTERONE RECEPTOR ANTAGONISTS": "mra",
    "POTASSIUM-SPARING DIURETICS": "other_potassium_sparing",
    "ANTIADRENERGIC AGENTS, CENTRALLY ACTING": "central",
    "ANTIADRENERGIC AGENTS, PERIPHERALLY ACTING": "peripheral",
    "RENIN INHIBITORS": "renin_inhibitor",
}
BP_INGREDIENT_OVERRIDES = {
    "HYDRALAZINE": "direct_vasodilator",
    "MINOXIDIL": "direct_vasodilator",  # 국소 제품은 별도 사전 항목으로 제외합니다.
}
ROUTE_EXCLUSIONS = {"TOPICAL AGENTS", "OPHTHALMIC PREPARATIONS", "OTIC PREPARATIONS"}
ROUTE_WORDS = (" TOPICAL", " OPHTHALMIC", " OTIC")
MED_GROUPS = ("antihtn_use_rx", "statin_use", "lipid_rx", "glucose_rx", "insulin_rx")


def compare(values, operation, threshold):
    """결측값을 False로 바꾸지 않고 기준값과 비교합니다."""
    return getattr(values.astype("Float64"), operation)(threshold)


def yes_no(values, yes=(1,), no=(2,)):
    return values.map({**dict.fromkeys(yes, True), **dict.fromkeys(no, False)}).astype("boolean")


def any_flags(*flags):
    """하나라도 충족하면 True, 전부 아니면 False, 그 외에는 NA입니다."""
    flags = pd.concat(flags, axis=1).astype("boolean")
    known_true = flags.fillna(False).any(axis=1)
    return known_true.astype("boolean").mask(~known_true & flags.isna().any(axis=1))


def count_at_least(lower, upper, threshold):
    return lower.ge(threshold).astype("boolean").mask(lower.lt(threshold) & upper.ge(threshold))


def positive(values):
    # SAS XPT의 0이 아주 작은 양수로 보존된 경우를 먼저 0으로 정리합니다.
    values = values.mask(values.abs().lt(1e-60), 0)
    return values.where(np.isfinite(values) & values.gt(0))


def drug_name(value):
    return " ".join(str(value).upper().split())


def classify_ingredient(name, classes):
    if any(word in name for word in ROUTE_WORDS):
        return None, set()
    bp_class = BP_INGREDIENT_OVERRIDES.get(name)
    # MRA는 사전에 potassium-sparing으로도 분류될 수 있습니다.
    for label, candidate in BP_CLASSES.items():
        if bp_class is None and label in classes:
            bp_class = candidate
    groups = set()
    if "HMG-COA REDUCTASE INHIBITORS (STATINS)" in classes:
        groups.add("statin_use")
    if "ANTIHYPERLIPIDEMIC AGENTS" in classes or "statin_use" in groups:
        groups.add("lipid_rx")
    if "INSULIN" in classes:
        groups.add("insulin_rx")
    if "ANTIDIABETIC AGENTS" in classes or "insulin_rx" in groups:
        groups.add("glucose_rx")
    return bp_class, groups


def build_drug_map(dictionary):
    """Multum 제품 ID를 성분 목록과 연결하고 분류 불확실성을 기록합니다."""
    if dictionary["RXDDRGID"].isna().any() or dictionary["RXDDRGID"].duplicated().any():
        raise ValueError("약물 사전의 RXDDRGID는 비어 있거나 중복될 수 없습니다.")
    class_columns = dictionary.filter(regex=r"^RXD[DI]CN\d[ABC]$").columns
    if not len(class_columns):
        raise ValueError("약물 사전에 Multum 계열명 열이 없습니다.")

    products = {}
    singles = {}
    for row in dictionary.itertuples(index=False):
        ingredients = tuple(drug_name(x) for x in str(row.RXDDRUG).split(";")
                            if x.strip()) if pd.notna(row.RXDDRUG) else ()
        classes = {drug_name(getattr(row, col)) for col in class_columns
                   if pd.notna(getattr(row, col))}
        products[row.RXDDRGID] = (ingredients, classes)
        if len(ingredients) == 1 and classes and not classes.intersection(ROUTE_EXCLUSIONS):
            singles.setdefault(ingredients[0], set()).update(classes)

    result = {}
    for code, (ingredients, classes) in products.items():
        bp, groups = {}, set()
        unresolved = not ingredients or not classes
        bp_candidate = (bool(classes.intersection(BP_CLASSES))
                        or "ANTIHYPERTENSIVE COMBINATIONS" in classes
                        or "VASODILATORS" in classes
                        or "ANGIOTENSIN RECEPTOR BLOCKERS AND NEPRILYSIN INHIBITORS" in classes)
        if not classes.intersection(ROUTE_EXCLUSIONS):
            # 제품 자체의 계열은 어떤 성분인지를 알려주지 않아도 약물 사용
            # 여부는 확인할 수 있습니다. 특히 statin과 insulin 복합제에 유용합니다.
            _, product_flags = classify_ingredient("", classes)
            groups.update(product_flags)
            for ingredient in ingredients:
                component_classes = classes if len(ingredients) == 1 else singles.get(ingredient)
                if not component_classes:
                    unresolved |= bp_candidate
                    continue
                bp_class, flags = classify_ingredient(ingredient, component_classes)
                if bp_class:
                    bp[ingredient] = bp_class
                groups.update(flags)
            if not bp and classes.intersection(BP_CLASSES):
                unresolved = True
        result[code] = (ingredients, bp, groups, unresolved)
    return result


def derive_medications(master, prescriptions, dictionary):
    """RXQ_RX의 30일 처방약 목록을 참가자 단위로 집계합니다."""
    all_ids = master.set_index("SEQN")["survey_cycle"]
    rx_cycles = prescriptions["SEQN"].map(all_ids)
    if rx_cycles.isna().any() or not rx_cycles.eq(prescriptions["survey_cycle"]).all():
        raise ValueError("처방약 파일의 SEQN 또는 조사 주기가 master와 다릅니다.")
    drug_map = build_drug_map(dictionary)
    rows = []
    for seqn, records in prescriptions.groupby("SEQN", sort=False):
        explicitly_none = records["RXDUSE"].eq(2).all()
        reported_counts = records["RXDCOUNT"].dropna().unique()
        consistent_count = len(reported_counts) == 0 or (
            len(reported_counts) == 1 and reported_counts[0] == len(records)
        )
        complete = explicitly_none or (records["RXDUSE"].eq(1).all() and consistent_count)
        ingredients, bp_products, groups, review_ids = set(), set(), set(), set()
        bp = {}
        for rx in records.loc[records["RXDUSE"].eq(1)].itertuples(index=False):
            mapped = drug_map.get(rx.RXDDRGID)
            if mapped is None:
                complete = False
                review_ids.add(str(rx.RXDDRGID) if pd.notna(rx.RXDDRGID) else str(rx.RXDDRUG))
                continue
            names, bp_components, flags, unresolved = mapped
            ingredients.update(names)
            bp.update(bp_components)
            groups.update(flags)
            if bp_components:
                bp_products.add(rx.RXDDRGID)
                # RX 사유 코드는 복수·결측이 가능하므로 출처 확인용으로만 기록합니다.
                reasons = {str(getattr(rx, f"RXDRSC{i}")).strip().upper() for i in (1, 2, 3)}
                if not any(code.startswith(("I10", "I11", "I12", "I13", "I15")) for code in reasons):
                    groups.add("antihtn_indication_review")
            if unresolved:
                complete = False
                review_ids.add(str(rx.RXDDRGID))

        classes = set(bp.values())
        row = {
            "SEQN": seqn,
            "rx_status": "none_reported" if explicitly_none else (
                "mapped" if complete else "incomplete_or_unknown"
            ),
            "rx_ingredients": " | ".join(sorted(ingredients)),
            "rx_review_ids": " | ".join(sorted(review_ids)),
            "antihtn_ingredients": " | ".join(sorted(bp)),
            "antihtn_classes": " | ".join(sorted(classes)),
            "antihtn_n_products": len(bp_products) if complete else pd.NA,
            "antihtn_n_agents": len(bp) if complete else pd.NA,
            "antihtn_n_classes": len(classes) if complete else pd.NA,
            "antihtn_n_agents_min": len(bp),
        }
        if bp:
            groups.add("antihtn_use_rx")
        for flag in (*MED_GROUPS, "antihtn_indication_review"):
            row[flag] = True if flag in groups else (False if complete else pd.NA)
        for name in sorted(set(BP_CLASSES.values()) | set(BP_INGREDIENT_OVERRIDES.values())):
            row[f"antihtn_class_{name}"] = True if name in classes else (False if complete else pd.NA)
        rows.append(row)

    result = pd.DataFrame(rows).set_index("SEQN").reindex(master["SEQN"])
    result.index = master.index
    result["rx_status"] = result["rx_status"].fillna("no_rx_record")
    for name in ("antihtn_n_products", "antihtn_n_agents", "antihtn_n_classes", "antihtn_n_agents_min"):
        result[name] = result[name].astype("Int64")
    for name in result:
        if name in (*MED_GROUPS, "antihtn_indication_review") or name.startswith("antihtn_class_"):
            result[name] = result[name].astype("boolean")
    return result


def derive_observed(raw, d):
    """설문과 검사 원자료를 공통 임상 변수로 변환합니다."""
    late = raw["survey_cycle"].eq(LATE_CYCLE)
    age = raw["RIDAGEYR"]
    d["female"] = yes_no(raw["RIAGENDR"], yes=(2,), no=(1,))
    for measure, suffix, minimum in (("sbp", "SY", 1), ("dbp", "DI", 0)):
        auscultatory = raw[[f"BPX__BPX{suffix}{i}" for i in range(1, 5)]]
        oscillometric = raw[[f"BPXO__BPXO{suffix}{i}" for i in range(1, 4)]]
        auscultatory = auscultatory.where(auscultatory.abs().ge(1e-60) | auscultatory.isna(), 0)
        auscultatory = auscultatory.where(np.isfinite(auscultatory) & auscultatory.ge(minimum))
        oscillometric = oscillometric.where(np.isfinite(oscillometric) & oscillometric.gt(0))
        d[f"{measure}_mean"] = auscultatory.mean(axis=1).where(~late, oscillometric.mean(axis=1))
        d[f"n_{measure}"] = auscultatory.count(axis=1).where(~late, oscillometric.count(axis=1))
    d["sbp_band"] = pd.cut(d["sbp_mean"], [-np.inf, 120, 130, 140, 160, np.inf],
                           labels=["<120", "120–129", "130–139", "140–159", "≥160"], right=False)

    # BPQ040A와 BPQ020에서 코드북상 명시적으로 건너뛴 응답만 현재 치료 '아니오'로 봅니다.
    bp_now = raw["BPQ__BPQ050A"]
    bp_skip_no = raw["BPQ__BPQ040A"].eq(2) | raw["BPQ__BPQ020"].eq(2)
    d["htn_treated"] = yes_no(bp_now).mask(bp_now.isna() & bp_skip_no, False)
    d["hypertension"] = any_flags(compare(d["sbp_mean"], "ge", 130),
                                  compare(d["dbp_mean"], "ge", 80), d["htn_treated"])

    hba1c = positive(raw["GHB__LBXGH"])
    d["dm_self_report"] = yes_no(raw["DIQ__DIQ010"], no=(2, 3))
    d["dm_status"] = any_flags(d["dm_self_report"], compare(hba1c, "ge", 6.5))

    # DID060은 진단 후 인슐린 시작까지의 시간이 아니라 조사 시점까지의
    # 인슐린 사용 기간입니다. 두 기간의 차이로 시작 시점을 근사합니다.
    insulin_duration = raw["DIQ__DID060"]
    unit = raw["DIQ__DIQ060U"]
    insulin_years = insulin_duration.where(insulin_duration.between(1, 150))
    insulin_years = (insulin_years.where(unit.isin([1, 2]))
                     .where(~unit.eq(1), insulin_years / 12).mask(insulin_duration.eq(666), 0))
    dx_age = raw["DIQ__DID040"].replace(666, 0).where(
        raw["DIQ__DID040"].between(0, 80) | raw["DIQ__DID040"].eq(666)
    )
    delay = (age - dx_age - insulin_years).where(age.lt(80))
    # 정수 나이 때문에 추정 차이가 1년 이내로 음수가 될 수 있습니다.
    d["insulin_start_delay_years_draft"] = delay.where(delay.ge(-1))
    early_insulin = compare(d["insulin_start_delay_years_draft"], "le", 1)
    d["t1d_proxy_draft"] = (d["dm_self_report"] & yes_no(raw["DIQ__DIQ050"])
                            & ~yes_no(raw["DIQ__DIQ070"]) & early_insulin)
    d["t2d_lab_only_assumption"] = ~d["dm_self_report"] & compare(hba1c, "ge", 6.5)
    d["t2d_status_draft"] = d["dm_status"] & ~d["t1d_proxy_draft"]

    for name, item in {"prior_mi": "E", "chd": "C", "angina": "D", "stroke": "F", "hf": "B"}.items():
        d[name] = yes_no(raw[f"MCQ__MCQ160{item}"])
    d["coronary_cvd"] = any_flags(d["prior_mi"], d["chd"], d["angina"])
    d["clinical_cvd"] = any_flags(d["coronary_cvd"], d["stroke"], d["hf"])
    ever_smoked = yes_no(raw["SMQ__SMQ020"])
    d["current_smoker"] = ever_smoked & yes_no(raw["SMQ__SMQ040"], yes=(1, 2), no=(3,))

    fasting = raw["TRIGLY__WTSAF2YR"].where(~late, raw["TRIGLY__WTSAFPRP"])
    fasting_glu = raw["GLU__WTSAF2YR"].where(~late, raw["GLU__WTSAFPRP"])
    both = fasting.notna() & fasting_glu.notna()
    if not np.isclose(fasting[both], fasting_glu[both], rtol=1e-8, atol=1e-60).all():
        raise ValueError("GLU와 TRIGLY에 공통으로 있는 공복 가중치가 서로 다릅니다.")
    fasting = fasting.combine_first(fasting_glu)
    d["weight_fasting_raw"] = fasting.mask(fasting.abs().lt(1e-60), 0)
    d["weight_fasting_7p2"] = d["weight_fasting_raw"] * raw["survey_cycle"].map(CYCLES) / sum(CYCLES.values())

    pregnancy = raw["RIDEXPRG"]
    in_universe = d["female"] & compare(age, "ge", 20) & compare(age, "le", 44)
    d["pregnancy_status"] = np.select(
        [pregnancy.eq(1), pregnancy.eq(2), in_universe.eq(False).fillna(False).to_numpy(dtype=bool)],
        ["pregnant", "not_pregnant", "outside_reportable_universe"], default="unknown"
    )
    d["study_population"] = (compare(age, "ge", 18) & raw["RIDSTATR"].eq(2)
                             & d["n_sbp"].gt(0) & d["n_dbp"].gt(0)
                             & compare(d["weight_fasting_raw"], "gt", 0) & ~pregnancy.eq(1))
    # The main denominator includes all adults in the fasting analysis sample.
    d["primary_cohort"] = d["study_population"]
    d["hypertension_cohort"] = d["primary_cohort"] & d["hypertension"]
    d["primary_cohort_sbp_ge120"] = d["primary_cohort"] & compare(d["sbp_mean"], "ge", 120)


def derive_kidney(raw, d):
    """신기능 및 알부민뇨는 단일 시점 검사값에서 계산합니다."""
    scr, age, female = positive(raw["BIOPRO__LBXSCR"]), raw["RIDAGEYR"], d["female"]
    valid = age.ge(18) & female.notna() & scr.notna()
    kappa = np.where(female.fillna(False), 0.7, 0.9)
    alpha = np.where(female.fillna(False), -0.241, -0.302)
    ratio = scr / kappa
    d["egfr_2021"] = (142 * np.minimum(ratio, 1)**alpha * np.maximum(ratio, 1)**-1.2
                       * 0.9938**age * np.where(female.fillna(False), 1.012, 1)).where(valid)
    race = raw["RIDRETH1"].where(raw["RIDRETH1"].isin(range(1, 6)))
    d["egfr_mdrd"] = (175 * scr**-1.154 * age.where(age.ge(18))**-0.203
                      * np.where(female.fillna(False), 0.742, 1)
                      * np.where(race.eq(4), 1.212, 1)).where(valid & race.notna())

    reported = raw["ALB_CR__URDACT"].where(raw["ALB_CR__URDACT"].ge(0))
    albumin = raw["ALB_CR__URXUMA"].where(raw["ALB_CR__URXUMA"].ge(0))
    urine_cr = positive(raw["ALB_CR__URXUCR"])
    d["uacr_mg_g"] = reported.combine_first(100 * albumin / urine_cr)
    d["uacr_source"] = np.select([reported.notna(), d["uacr_mg_g"].notna()],
                                 ["URDACT", "reconstructed"], default="missing")
    d["microalbuminuria"] = (compare(d["uacr_mg_g"], "ge", 30)
                             & compare(d["uacr_mg_g"], "lt", 300))
    d["severe_albuminuria"] = compare(d["uacr_mg_g"], "ge", 600)
    d["ckd_proxy"] = any_flags(compare(d["egfr_2021"], "lt", 60),
                               compare(d["uacr_mg_g"], "ge", 30))
    d["kdigo_g"] = pd.cut(d["egfr_2021"], [-np.inf, 15, 30, 45, 60, 90, np.inf],
                          labels=["G5", "G4", "G3b", "G3a", "G2", "G1"], right=False)
    d["kdigo_a"] = pd.cut(d["uacr_mg_g"], [-np.inf, 30, 300, np.inf],
                          labels=["A1", "A2", "A3"], right=False)
    risk_rows = {
        "G1": ("low", "moderate", "high"), "G2": ("low", "moderate", "high"),
        "G3a": ("moderate", "high", "very_high"), "G3b": ("high", "very_high", "very_high"),
        "G4": ("very_high",) * 3, "G5": ("very_high",) * 3,
    }
    risk_map = {f"{g}/{a}": risk for g, row in risk_rows.items()
                for a, risk in zip(("A1", "A2", "A3"), row)}
    d["kdigo_risk"] = (d["kdigo_g"].astype("string") + "/" + d["kdigo_a"].astype("string")).map(risk_map)


def derive_risk(raw, d):
    """Framingham 2008 general CVD와 PREVENT base total CVD를 %로 저장합니다."""
    age = raw["RIDAGEYR"]
    female = d["female"].fillna(False)
    sbp, egfr = d["sbp_mean"], d["egfr_2021"]
    tc = positive(raw["TCHOL__LBXTC"])
    hdl = positive(raw["HDL__LBDHDD"])
    dm = d["dm_status"].astype(float)
    smoke = d["current_smoker"].astype(float)
    treated = d["htn_treated"].astype(float)
    statin = d["statin_use"].astype(float)
    valid_sex = d["female"].notna()
    no_cvd = d["clinical_cvd"].eq(False).fillna(False)
    log_age = np.log(positive(age))
    log_tc, log_hdl, log_sbp = np.log(tc), np.log(hdl), np.log(positive(sbp))

    # D'Agostino 2008 Table 2 및 부록의 평균 linear predictor.
    frs_male = (3.06117*log_age + 1.12370*log_tc - 0.93263*log_hdl
                + (1.93303 + (1.99881-1.93303)*treated)*log_sbp
                + 0.65451*smoke + 0.57367*dm)
    frs_female = (2.32888*log_age + 1.20904*log_tc - 0.70833*log_hdl
                  + (2.76157 + (2.82263-2.76157)*treated)*log_sbp
                  + 0.52873*smoke + 0.69154*dm)
    frs = 100 * (1 - np.where(female, 0.95012, 0.88936)**np.exp(
        frs_female.where(female, frs_male) - np.where(female, 26.1931, 23.9802)
    ))
    d["frs_10y_pct"] = frs.where(valid_sex & no_cvd & age.between(30, 74))

    # PREVENT 10년 total CVD base 모형의 성별 계수와 입력항은 같은 순서입니다.
    # BMI는 total CVD base 계수식에 들어가지 않습니다.
    a = (age - 55) / 10
    non_hdl = (tc - hdl) * 0.02586 - 3.5
    h = (hdl * 0.02586 - 1.3) / 0.3
    sbp_low = (sbp.clip(upper=110) - 110) / 20
    sbp_high = (sbp.clip(lower=110) - 130) / 20
    egfr_low = (egfr.clip(upper=60) - 60) / -15
    egfr_high = (egfr.clip(lower=60) - 90) / -15
    terms = (a, non_hdl, h, sbp_low, sbp_high, dm, smoke, egfr_low, egfr_high,
             treated, statin, treated*sbp_high, statin*non_hdl, a*non_hdl, a*h,
             a*sbp_high, a*dm, a*smoke, a*egfr_low)
    female_coefficients = (
        .7939329, .0305239, -.1606857, -.2394003, .360078, .8667604, .5360739,
        .6045917, .0433769, .3151672, -.1477655, -.0663612, .1197879,
        -.0819715, .0306769, -.0946348, -.27057, -.078715, -.1637806,
    )
    male_coefficients = (
        .7688528, .0736174, -.0954431, -.4347345, .3362658, .7692857, .4386871,
        .5378979, .0164827, .288879, -.1337349, -.0475924, .150273,
        -.0517874, .0191169, -.1049477, -.2251948, -.0895067, -.1543702,
    )
    log_odds = np.where(female, -3.307728, -3.031168) + sum(
        term * np.where(female, b_f, b_m)
        for term, b_f, b_m in zip(terms, female_coefficients, male_coefficients, strict=True)
    )
    valid_age = age.between(30, 79)
    inputs_missing = pd.concat([sbp, tc, hdl, egfr, dm, smoke, treated, statin], axis=1).isna().any(axis=1)
    in_range = sbp.between(90, 200) & tc.between(130, 320) & hdl.between(20, 100) & egfr.between(15, 140)
    d["prevent_status"] = np.select(
        [d["clinical_cvd"].fillna(False).to_numpy(dtype=bool), ~valid_age & age.notna(),
         ~valid_sex | age.isna() | d["clinical_cvd"].isna() | inputs_missing, ~in_range],
        ["prevalent_cvd", "age_out_of_range", "missing_inputs", "out_of_range"],
        default="valid"
    )
    d["prevent_cvd_10y_pct"] = (100 / (1 + np.exp(-log_odds))).where(d["prevent_status"].eq("valid"))
    high_risk = compare(d["prevent_cvd_10y_pct"], "ge", 7.5)
    prevent_scope = compare(age, "ge", 30) & compare(age, "le", 79) & ~d["clinical_cvd"]
    d["secondary_cohort_no_sbp_floor"] = d["study_population"] & d["hypertension"] & prevent_scope & high_risk
    d["secondary_cohort_draft"] = d["secondary_cohort_no_sbp_floor"] & compare(sbp, "ge", 120)


def derive_exclusion_inputs(raw, d):
    """관측 가능한 제외 기준과 설문 범위가 제한된 대리 지표를 만듭니다."""
    late = raw["survey_cycle"].eq(LATE_CYCLE)
    age = raw["RIDAGEYR"]
    dialysis = raw["KIQ_U__KIQ025"]
    kidney_diagnosis = raw["KIQ_U__KIQ022"]
    d["dialysis_past_12m_draft"] = yes_no(dialysis).mask(dialysis.isna() & kidney_diagnosis.eq(2), False)

    usual_place = raw["HUQ__HUQ030"]
    place_type = raw["HUQ__HUQ041"]
    d["no_usual_care"] = yes_no(usual_place, yes=(2,), no=(1, 3))
    # P_HUQ에는 장소 유형이 없습니다. '통상 방문 장소가 있다'만으로
    # 응급실만 이용하는 사람을 구별할 수 없습니다.
    er_only = yes_no(place_type, yes=(3,), no=(1, 2, 4, 5)).where(~late & usual_place.eq(1))
    d["no_primary_care_draft"] = (d["no_usual_care"] | er_only).mask(
        usual_place.eq(3) & ~late & place_type.isin([1, 2, 4, 5]), False
    )

    # 여성의 4잔 기준은 5잔 기준으로 치환하지 않습니다. 다만 4잔 이상
    # 빈도가 기준 이하라면 5잔 이상 빈도도 기준 이하입니다.
    binge_early = raw["ALQ__ALQ141Q"].where(raw["ALQ__ALQ141Q"].between(0, 365))
    units = raw["ALQ__ALQ141U"].map({1: 52, 2: 12, 3: 1})
    annual = (binge_early * units).mask(binge_early.eq(0), 0)
    older_heavy = compare(annual, "gt", 104)
    binge_late = raw["ALQ__ALQ142"]
    late_heavy = yes_no(binge_late, yes=(1, 2, 3), no=(0, 4, 5, 6, 7, 8, 9, 10))
    heavy = older_heavy.where(~late, late_heavy)
    no_past_year_drinking = raw["ALQ__ALQ120Q"].eq(0).where(~late, raw["ALQ__ALQ121"].eq(0))
    heavy = heavy.mask(heavy.isna() & no_past_year_drinking, False)
    d["alcohol_ge5_gt104d_proxy_draft"] = heavy.mask(heavy.fillna(False) & ~d["female"].eq(False).fillna(False))

    # MCQ240A는 첫 암이 아니라 방광암의 진단 나이입니다. 2013–16의
    # 유형별 변수에 연결하며, P 주기에서 공개되지 않은 진단 나이는 NA입니다.
    cancer_history = yes_no(raw["MCQ__MCQ220"])
    cancer_types = raw[[f"MCQ__MCQ230{x}" for x in "ABCD"]]
    known_codes = [*range(10, 32), *range(34, 40)]
    known_cancer = cancer_types.isin(known_codes)
    uncertain_type = cancer_types.notna() & ~known_cancer & ~cancer_types.eq(32)
    any_known = known_cancer.any(axis=1)
    unknown_cancer_type = uncertain_type.any(axis=1) | cancer_types.isna().all(axis=1)
    d["non_nmsc_cancer_history_draft"] = (
        any_known.astype("boolean").mask(~any_known & unknown_cancer_type) & cancer_history
    )
    suffixes = (*"ABCDEFGHIJKLMNOPQRSTUVWXYZ", "AA", "BB", "CC", "DD")
    age_by_type = dict(zip(range(10, 40), suffixes, strict=True))
    recent_cases = []
    for code in known_codes:
        reported = cancer_types.eq(code).any(axis=1)
        age_at_dx = raw[f"MCQ__MCQ240{age_by_type[code]}"]
        elapsed = (age - age_at_dx).where(age_at_dx.between(0, 79) & age.lt(80))
        # 정수 나이로 두 살 차이는 실제 2년 경계의 양쪽이 가능합니다.
        elapsed = elapsed.where(elapsed.ge(0) & ~elapsed.eq(2))
        recent_cases.append(reported & compare(elapsed, "lt", 2))
    recent = any_flags(*recent_cases)
    d["cancer_recent_draft"] = (recent.mask(~recent.fillna(False) & unknown_cancer_type)
                                & cancer_history)

    # Lee index는 확실한 항목과 가능한 항목을 별도로 합산합니다.
    # PFQ061L은 옷 입기 문항이므로 원 Lee index의 목욕 문항 대용으로 넣지 않습니다.
    def difficulty(item):
        return yes_no(raw[f"PFQ__PFQ061{item}"], yes=(2, 3, 4), no=(1,)).where(~late)

    early_lung_disease = any_flags(
        yes_no(raw["MCQ__MCQ160G"]),  # 폐기종
        yes_no(raw["MCQ__MCQ160K"]) & yes_no(raw["MCQ__MCQ170K"]),  # 현재 만성 기관지염
        yes_no(raw["MCQ__MCQ160O"]).where(~raw["survey_cycle"].eq("2013-2014"), False),
    )
    lung_disease = early_lung_disease.where(~late, yes_no(raw["MCQ__MCQ160P"]))
    missing_bathing = pd.Series(pd.NA, index=d.index, dtype="boolean")
    age_points = pd.cut(age, [50, 60, 65, 70, 75, 80, np.inf],
                        labels=[0, 1, 2, 3, 4, 5], right=False).astype("Float64")
    lee_items = [(~d["female"], 2), (d["dm_status"], 1),
                 (d["non_nmsc_cancer_history_draft"], 2), (lung_disease, 2),
                 (d["hf"], 2), (d["current_smoker"], 2), (compare(positive(raw["BMX__BMXBMI"]), "lt", 25), 1),
                 (missing_bathing, 2), (difficulty("A"), 2), (difficulty("B"), 2),
                 (difficulty("T"), 1)]
    d["lee_score_min_draft"] = age_points + sum(flag.fillna(False).astype(int)*points for flag, points in lee_items)
    d["lee_score_max_draft"] = (age_points + 2*age.ge(80)
                               + sum(flag.fillna(True).astype(int)*points for flag, points in lee_items))
    d["lee_ge14_draft"] = count_at_least(d["lee_score_min_draft"], d["lee_score_max_draft"], 14)


def build_derived(master, prescriptions, dictionary):
    """원본 행 순서와 SEQN 일치 여부를 저장 전에 검증합니다."""
    if master["SEQN"].isna().any() or master["SEQN"].duplicated().any():
        raise ValueError("master는 SEQN당 한 행이어야 합니다.")
    if not master["survey_cycle"].isin(CYCLES).all():
        raise ValueError("master의 조사 주기가 Step 2 사양과 다릅니다.")

    derived = derive_medications(master, prescriptions, dictionary)
    derive_observed(master, derived)
    derive_kidney(master, derived)
    derive_risk(master, derived)
    derive_exclusion_inputs(master, derived)

    collisions = master.columns.intersection(derived.columns)
    if len(collisions):
        raise ValueError(f"원자료 열 이름 충돌: {', '.join(collisions)}")
    output = pd.concat([master, derived], axis=1)
    if len(output) != len(master) or not output["SEQN"].equals(master["SEQN"]):
        raise ValueError("원본과 파생 파일의 행 수 또는 SEQN 순서가 다릅니다.")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--master", type=Path, default=Path("nhanes_master.csv"))
    parser.add_argument("--medications", type=Path, default=Path("nhanes_medications_raw.csv"))
    parser.add_argument("--drug-dictionary", type=Path, default=Path("nhanes_drug_dictionary.csv"))
    parser.add_argument("--output", type=Path, default=Path("nhanes_master_derived.csv"))
    args = parser.parse_args()

    inputs = (args.master, args.medications, args.drug_dictionary)
    if args.output.resolve() in {path.resolve() for path in inputs}:
        parser.error("--output에 입력 파일과 다른 경로를 지정하세요.")
    master, prescriptions, dictionary = (pd.read_csv(path, low_memory=False) for path in inputs)
    output = build_derived(master, prescriptions, dictionary)

    # 같은 디렉터리에 먼저 써 두고, 쓰기가 완료된 파일만 최종 경로에 둡니다.
    with NamedTemporaryFile(dir=args.output.parent, prefix=".step2-", delete=False) as temporary:
        temp_path = Path(temporary.name)
    try:
        output.to_csv(temp_path, index=False)
        temp_path.replace(args.output)
    finally:
        temp_path.unlink(missing_ok=True)

    for cycle, rows in output.groupby("survey_cycle", sort=False):
        print(f"{cycle}: {len(rows):,}명, study {rows['study_population'].sum():,}명, "
              f"primary {rows['primary_cohort'].sum():,}명")
    print(f"{args.output}: {len(output):,}명, 파생변수 {len(output.columns)-len(master.columns)}개")
    print("검토용 열은 Methods 문서 및 부록 A7을 확인하세요.")


if __name__ == "__main__":
    main()
