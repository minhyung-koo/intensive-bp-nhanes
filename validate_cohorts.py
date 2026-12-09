"""Validate the NHANES merged master, derived data, and cohort exports."""

import argparse
import csv
import json
import math
import re
import statistics
import subprocess
import sys
from tempfile import TemporaryDirectory
from shutil import copytree
from collections import Counter, defaultdict
from itertools import zip_longest
from pathlib import Path

def all_required(*flags):
    # A known failure resolves the result even if another criterion is missing.
    if False in flags:
        return False
    return None if None in flags else True

def any_confirmed(*flags):
    if True in flags:
        return True
    return None if None in flags else False

def score(female, age, sbp, tc, hdl, egfr, dm, smoke, rx, statin):
    # CDC KDSS 10-year PREVENT-CVD endpoint, calculated separately from Step 2.
    a = (age - 55)/10
    n, h = (tc-hdl)*.02586 - 3.5, (hdl*.02586 - 1.3)/.3
    sl, sh = (min(sbp,110)-110)/20, (max(sbp,110)-130)/20
    gl, gh = (60-min(egfr,60))/15, (90-max(egfr,60))/15
    if female:
        odds = (-3.307728 + .7939329*a + .0305239*n - .1606857*h - .2394003*sl + .360078*sh
            + .8667604*dm + .5360739*smoke + .6045917*gl + .0433769*gh + .3151672*rx
            - .1477655*statin - .0663612*rx*sh + .1197879*statin*n - .0819715*a*n
            + .0306769*a*h - .0946348*a*sh - .27057*a*dm - .078715*a*smoke - .1637806*a*gl)
    else:
        odds = (-3.031168 + .7688528*a + .0736174*n - .0954431*h - .4347345*sl + .3362658*sh
            + .7692857*dm + .4386871*smoke + .5378979*gl + .0164827*gh + .288879*rx
            - .1337349*statin - .0475924*rx*sh + .150273*statin*n - .0517874*a*n
            + .0191169*a*h - .1049477*a*sh - .2251948*a*dm - .0895067*a*smoke - .1543702*a*gl)
    e = math.exp(odds)
    return 100*e/(1+e)

# Identify statins by ingredient name, including records known only by class.
STATIN_NAME = re.compile(
    r"\b(?:ATORVASTATIN|FLUVASTATIN|LOVASTATIN|PITAVASTATIN|PRAVASTATIN|"
    r"ROSUVASTATIN|SIMVASTATIN|CERIVASTATIN|HMG-COA REDUCTASE INHIBITORS - UNSPECIFIED)\b",
    re.I,
)


def statin_participants(medications, drug_dictionary):
    with drug_dictionary.open(encoding="utf-8-sig", newline="") as dictionary_file:
        names = {row["RXDDRGID"]: row["RXDDRUG"] for row in csv.DictReader(dictionary_file)}
    with medications.open(encoding="utf-8-sig", newline="") as medications_file:
        return {
            row["SEQN"]
            for row in csv.DictReader(medications_file)
            if row["RXDUSE"] and float(row["RXDUSE"]) == 1
            and STATIN_NAME.search(names.get(row["RXDDRGID"], ""))
        }


def logical(r, key):
    return {'True': True, 'False': False, '': None}[r[key]]


def preserved_value(original, derived):
    # Pandas can round a serialized survey weight by a floating-point ulp.
    if original == derived:
        return True
    try:
        return math.isclose(float(original), float(derived), rel_tol=1e-12)
    except (TypeError, ValueError):
        return False


def validate_step1(master_path, medications_path, dictionary_path):
    """Reconcile participant and cycle keys across the three Step 1 outputs."""
    records_by_person = defaultdict(list)
    with medications_path.open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            key = (row.pop("SEQN"), row.pop("survey_cycle"))
            records_by_person[key].append(row)
    medication_rows = sum(map(len, records_by_person.values()))

    cycles = Counter()
    seen = set()
    with master_path.open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            seqn, cycle = row["SEQN"], row["survey_cycle"]
            if not seqn or seqn in seen or cycle not in ("2013-2014", "2015-2016", "2017-March2020"):
                raise ValueError(f"Invalid Step 1 participant or cycle key: {seqn!r}, {cycle!r}")
            seen.add(seqn)
            cycles[cycle] += 1
            records = records_by_person.pop((seqn, cycle), [])
            embedded = json.loads(row["rx_records_json"]) if row["rx_records_json"] else []
            for original, saved in zip_longest(records, embedded):
                if original is None or saved is None or original.keys() != saved.keys():
                    raise ValueError(f"Step 1 prescription row count or fields differ for SEQN {seqn}")
                for field, value in saved.items():
                    expected = original[field]
                    matches = (
                        preserved_value(expected, value)
                        if isinstance(value, (int, float))
                        else expected == (value if value is not None else "")
                    )
                    if not matches:
                        raise ValueError(f"Step 1 prescription field {field} differs for SEQN {seqn}")
    if not seen or not medication_rows or records_by_person:
        raise ValueError("Step 1 inputs are empty or prescriptions have unmatched participant/cycle keys.")

    with dictionary_path.open(encoding="utf-8-sig", newline="") as source:
        drug_ids = [row["RXDDRGID"] for row in csv.DictReader(source)]
    if not drug_ids or "" in drug_ids or len(set(drug_ids)) != len(drug_ids):
        raise ValueError("Step 1 drug dictionary contains missing or duplicate product IDs.")
    print(f"Step 1 cross-file audit: {len(seen):,} participants, {medication_rows:,} prescription rows, "
          f"{len(drug_ids):,} drug IDs, cycle counts {dict(cycles)}")


def validate_export(derived_path, export_path, expected_ids):
    """Compare independently verified membership, order, schema, and all values."""
    with (
        derived_path.open(encoding="utf-8-sig", newline="") as source,
        export_path.open(encoding="utf-8-sig", newline="") as output,
    ):
        master, exported = csv.DictReader(source), csv.DictReader(output)
        if master.fieldnames != exported.fieldnames:
            raise ValueError(f"{export_path.name}: exported columns differ from the derived master.")
        expected = (row for row in master if row["SEQN"] in expected_ids)
        for row_number, (original, saved) in enumerate(zip_longest(expected, exported), 2):
            if original != saved:
                raise ValueError(f"{export_path.name}: unexpected row order, membership, or values at row {row_number}.")
    print(f"{export_path.name}: {len(expected_ids):,} rows, exact schema, order and field values")


def compare_rebuild(actual, rebuilt):
    with (
        actual.open(encoding="utf-8-sig", newline="") as source,
        rebuilt.open(encoding="utf-8-sig", newline="") as output,
    ):
        for row_number, (original, saved) in enumerate(zip_longest(csv.reader(source), csv.reader(output)), 1):
            if original != saved:
                raise ValueError(f"{actual.name}: rebuild differs at CSV row {row_number}.")
    print(f"Exact rebuild match: {actual.name}")


def rebuild_steps(args):
    """Replay Steps 1 and 2 against cached XPT inputs in a temporary workspace."""
    scripts = Path(__file__).resolve().parent
    with TemporaryDirectory(prefix="nhanes-audit-") as temp:
        work = Path(temp)
        data = work / "nhanes_data"
        copytree(args.raw_xpt_dir, data / "raw_xpt")
        # A missing cached input must fail the offline check instead of downloading.
        offline_step1 = (
            "import runpy, sys; from unittest.mock import patch; "
            "p = patch('requests.sessions.Session.request', "
            "side_effect=RuntimeError('Missing cached NHANES XPT input')); "
            "p.start(); runpy.run_path(sys.argv[1], run_name='__main__')"
        )
        subprocess.run([sys.executable, "-c", offline_step1, str(scripts / "step1_build_nhanes_master.py")],
                       cwd=work, check=True, stdout=subprocess.DEVNULL)
        for actual, filename in (
            (args.master, "nhanes_master.csv"),
            (args.medications, "nhanes_medications_raw.csv"),
            (args.drug_dictionary, "nhanes_drug_dictionary.csv"),
        ):
            compare_rebuild(actual, data / filename)

        subprocess.run(
            [sys.executable, str(scripts / "step2_build_nhanes_master_derived.py"),
             "--master", str(args.master.resolve()), "--medications", str(args.medications.resolve()),
             "--drug-dictionary", str(args.drug_dictionary.resolve()),
             "--output", str(data / "nhanes_master_derived.csv")],
            cwd=work, check=True, stdout=subprocess.DEVNULL,
        )
        compare_rebuild(args.derived, data / "nhanes_master_derived.csv")


def audit(args):
    validate_step1(args.master, args.medications, args.drug_dictionary)
    stats = defaultdict(Counter)
    errors = defaultdict(list)
    ids = defaultdict(set)
    strata_cycles = defaultdict(set)
    strata_psus = defaultdict(set)
    max_error = Counter()
    statin_yes = statin_participants(args.medications, args.drug_dictionary)

    def check(key, observed, expected, sid):
        stats[key]['n'] += 1
        if isinstance(expected, float) and isinstance(observed, float):
            max_error[key] = max(max_error[key], abs(expected-observed))
            mismatch = not math.isclose(observed, expected, rel_tol=1e-12, abs_tol=1e-12)
        else:
            mismatch = observed != expected
        if mismatch:
            errors[key].append((sid, observed, expected))

    with args.master.open(encoding="utf-8-sig", newline="") as f, \
            args.derived.open(encoding="utf-8-sig", newline="") as g:
        master, derived = csv.DictReader(f), csv.DictReader(g)
        raw_columns = master.fieldnames or []
        derived_columns = derived.fieldnames or []
        if not raw_columns or derived_columns[:len(raw_columns)] != raw_columns:
            raise ValueError("Step 2 did not preserve the raw column names and order.")
        if len(set(derived_columns)) != len(derived_columns) or len(derived_columns) <= len(raw_columns):
            raise ValueError("Step 2 has duplicate columns or no derived columns.")
        for r, d in zip_longest(master, derived):
            if r is None or d is None or (r["SEQN"], r["survey_cycle"]) != (d["SEQN"], d["survey_cycle"]):
                raise ValueError("Raw and derived masters differ in participant IDs, cycles, or row order.")
            sid, cycle = r['SEQN'], r['survey_cycle']
            for column in raw_columns:
                if not preserved_value(r[column], d[column]):
                    raise ValueError(f"Step 2 changed raw field {column} for SEQN {sid}.")
            if not sid or sid in ids["master"]:
                raise ValueError(f"Missing or duplicate participant ID in raw master: {sid!r}")
            ids['master'].add(sid)
            def number(k, row=r):
                return float(row[k]) if row[k] else None
            def yn(k, nos=(2,)):
                value = number(k)
                return True if value == 1 else False if value in nos else None
            def cmp(x, cut):
                return None if x is None else x >= cut

            late = cycle == '2017-March2020'
            bp = []
            for measure, kind in [('sbp','SY'), ('dbp','DI')]:
                names = ([f'BPXO__BPXO{kind}{i}' for i in (1,2,3)] if late
                    else [f'BPX__BPX{kind}{i}' for i in (1,2,3,4)])
                readings = [number(k) for k in names if r[k]]
                valid = [0.0 if abs(v)<1e-60 else v for v in readings if math.isfinite(v)
                    and (v>0 if late else v>=1 if measure=='sbp' else v>=0)]
                if late and 0 in readings: stats['late_zero'][measure]+=1
                value = statistics.mean(valid) if valid else None
                bp.append(value)
                check(measure, number(measure+'_mean',d), value,sid)
                check('n_'+measure, number('n_'+measure,d), len(valid),sid)
            sbp, dbp = bp
            weight = number('WTMECPRP' if late else 'WTMEC2YR')
            weight = None if weight is not None and not math.isfinite(weight) else weight
            weight = 0.0 if weight is not None and abs(weight)<1e-60 else weight
            check('weight_mec_raw',number('weight_mec_raw',d),weight,sid)
            cycle_years = 3.2 if late else 2
            pooled_weight = None if weight is None else weight * cycle_years / 7.2
            check("weight_mec_7p2", number("weight_mec_7p2", d), pooled_weight, sid)
            if weight is not None and weight > 0 and number("RIDSTATR") == 2:
                stratum, psu = number("SDMVSTRA"), number("SDMVPSU")
                if stratum is None or psu is None:
                    raise ValueError(f"SEQN {sid} lacks MEC survey design identifiers.")
                strata_cycles[stratum].add(cycle)
                strata_psus[stratum].add(psu)
            age, sex, preg = number('RIDAGEYR'),number('RIAGENDR'),number('RIDEXPRG')
            study = all_required(cmp(age,18), number('RIDSTATR')==2, sbp is not None, dbp is not None,
                        None if weight is None else weight>0, preg!=1)
            primary = study
            primary_sbp_ge120 = all_required(study, cmp(sbp, 120))
            rx = yn('BPQ__BPQ050A')
            if number('BPQ__BPQ050A') is None and (number('BPQ__BPQ040A')==2 or number('BPQ__BPQ020')==2):
                rx = False
            htn = any_confirmed(cmp(sbp,130),cmp(dbp,80),rx)
            hba = number('GHB__LBXGH')
            dm = any_confirmed(yn('DIQ__DIQ010',(2,3)),cmp(hba if hba and hba>0 else None,6.5))
            smoke = all_required(yn('SMQ__SMQ020'), {1:True,2:True,3:False}.get(number('SMQ__SMQ040')))
            cvd = any_confirmed(*(yn(f'MCQ__MCQ160{x}') for x in 'ECDFB'))
            for key,expected in [('htn_treated',rx),('hypertension',htn),('dm_status',dm),
                                 ('current_smoker',smoke),('clinical_cvd',cvd)]:
                check(key,logical(d,key),expected,sid)
            statin_saved = logical(d,'statin_use')
            statin = True if sid in statin_yes else (None if d['rx_status'] in ('incomplete_or_unknown','no_rx_record') else False)
            check('statin_using_saved_completeness',statin_saved,statin,sid)
            cr = number('BIOPRO__LBXSCR')
            egfr = None
            if cr and cr>0 and age is not None and age>=18 and sex in (1,2):
                k, alpha, mult = (.7,-.241,1.012) if sex==2 else (.9,-.302,1)
                ratio = cr/k
                egfr = 142*min(ratio,1)**alpha * max(ratio,1)**-1.2 * .9938**age * mult
            check('egfr',number('egfr_2021',d),egfr,sid)
            tc,hdl = number('TCHOL__LBXTC'),number('HDL__LBDHDD')
            age_valid = None if age is None else 30<=age<=79
            status = 'valid'
            if cvd is True:
                status = 'prevalent_cvd'
            elif age_valid is False:
                status = 'age_out_of_range'
            elif sex not in (1,2) or None in (age,sbp,tc,hdl,egfr,dm,smoke,rx,statin,cvd) or tc<=0 or hdl<=0:
                status = 'missing_inputs'
            elif not (90<=sbp<=200 and 130<=tc<=320 and 20<=hdl<=100 and 15<=egfr<=140):
                status = 'out_of_range'
            p = score(sex==2, age, sbp, tc, hdl, egfr, dm, smoke, rx, statin) if status=='valid' else None
            check('prevent_status',d['prevent_status'],status,sid)
            check('prevent_score',number('prevent_cvd_10y_pct',d),p,sid)
            eligible_no_floor = all_required(study,htn,age_valid,None if cvd is None else not cvd,cmp(p,7.5))
            secondary = all_required(eligible_no_floor,cmp(sbp,120))
            for key,expected in [('study_population',study),('primary_cohort',primary),
                 ('hypertension_cohort', all_required(primary, htn)),
                 ('primary_cohort_sbp_ge120', primary_sbp_ge120),
                 ('secondary_cohort_no_sbp_floor',eligible_no_floor),('secondary_cohort_draft',secondary)]:
                observed = logical(d,key)
                check(key,observed,expected,sid)
                stats['tri_'+key][str(expected)]+=1
                if expected:
                    ids[key].add(sid)
                    stats['cycle_'+key][cycle]+=1
            if study:
                stats['study_prevent_status'][status]+=1
            if primary:
                stats['primary_prevent_status'][status]+=1
                if htn is True and age_valid is True and cvd is False:
                    stats["prescreen_secondary_prevent_status"][status] += 1
                    if primary_sbp_ge120:
                        stats["prescreen_sbp_ge120_prevent_status"][status] += 1
            if primary and sbp==120: stats['exact_120']['primary']+=1
            if secondary and sbp==120: stats['exact_120']['secondary']+=1
            if primary and htn and p is not None and 7.4<=p<=7.6:
                stats['near_7_5']['below' if p<7.5 else 'above_or_equal']+=1

    if not ids["master"]:
        raise ValueError("The raw master contains no participant rows.")
    if any(len(cycles) > 1 for cycles in strata_cycles.values()):
        raise ValueError("MEC stratum codes overlap across cycles. Verify the pooled design identifiers.")
    print(f"MEC survey design: {len(strata_cycles)} strata, "
          f"{sum(map(len, strata_psus.values()))} PSUs, no cross-cycle stratum overlap.")

    print(f"Step 2 raw field check: {len(ids['master']):,} rows and {len(raw_columns)} raw columns preserved.")
    for path, flag in ((args.primary, "primary_cohort"), (args.secondary, "secondary_cohort_no_sbp_floor")):
        validate_export(args.derived, path, ids[flag])

    outside_primary = len(ids["secondary_cohort_no_sbp_floor"] - ids["primary_cohort"])
    print(f"Secondary participants outside primary: {outside_primary}")
    for key, result in stats.items():
        counts = ", ".join(f"{label}={value:,}" for label, value in result.items())
        print(f"{key}: {counts} | mismatches={len(errors.get(key, []))} | max abs difference={max_error[key]:.3g}")
    for key, examples in errors.items():
        print(f"{key} mismatch examples (SEQN, stored, recalculated): {examples[:3]}")

    return 1 if errors or outside_primary else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option, filename in (
        ("master", "nhanes_master.csv"),
        ("derived", "nhanes_master_derived.csv"),
        ("medications", "nhanes_medications_raw.csv"),
        ("drug-dictionary", "nhanes_drug_dictionary.csv"),
        ("primary", "primary_cohort.csv"),
        ("secondary", "secondary_cohort.csv"),
    ):
        parser.add_argument(f"--{option}", type=Path, default=Path("nhanes_data") / filename)
    parser.add_argument("--rebuild", action="store_true", help="Replay Steps 1 and 2 with local XPT files.")
    parser.add_argument("--raw-xpt-dir", type=Path, default=Path("nhanes_data/raw_xpt"))
    args = parser.parse_args()
    try:
        result = audit(args)
        if result == 0 and args.rebuild:
            rebuild_steps(args)
        return result
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Validation failed: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
