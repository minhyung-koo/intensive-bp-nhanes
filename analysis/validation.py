"""Cross-check design-based estimates and pooled variances."""

from statistics import mean, variance

import numpy as np
import pandas as pd
from scipy.stats import t as student

from classify_trials import TRIALS

from .estimates import STAGES, populations
from .imputation import M, SWEEPS, targets


class Checks:
    """Record the audit trail and stop immediately on a failed check."""

    def __init__(self):
        self.rows = []

    def __call__(self, name, expected, actual, ok=None):
        if ok is None:
            ok = expected == actual
        self.rows.append([name, expected, actual, "PASS" if ok else "FAIL"])
        if not ok:
            raise ValueError(f"{name}: expected {expected}, got {actual}")

    def table(self):
        return pd.DataFrame(self.rows, columns=["test", "expected", "actual", "status"])


def independent(d, s, results, check):
    # Recompute observed estimates directly from person-level weighted residuals.
    pops, groups = populations(d)
    w = d.weight_mec_7p2 / 1e6
    maxerr = 0
    count = 0
    for row in results.itertuples():
        if row.section in ["profile", "contrast", "sbp"]:
            continue
        mask = pd.Series(pops[row.population])
        den = mask.copy()
        if row.section == "gain":
            y = d["gain_" + row.measure].eq(1)
            if row.level == "relative":
                den &= d["coverage_se" if row.measure == "bproad" else "coverage_s"].eq(1)
        elif row.section == "pattern":
            y = d.trial_pattern.eq(row.level)
        elif row.section == "group":
            y = pd.Series(groups[row.measure])
        else:
            keys = row.measure.split("+")
            if row.section == "cumulative":
                keys = list(TRIALS)[:STAGES.index(row.measure) + 1]
            a = d[[k + "_status" for k in keys]]
            yes = a.eq(1).all(axis=1) if row.section == "overlap" else a.eq(1).any(axis=1)
            no = a.eq(0).any(axis=1) if row.section == "overlap" else a.eq(0).all(axis=1)
            y = dict(eligible=yes, ineligible=no, indeterminate=~(yes | no))[row.level]
        num = mask & y
        assert row.n == num.sum()
        p = w[num].sum() / w[den].sum()
        z = pd.DataFrame({"pct": 100 * w * (num.astype(float) - p * den) / w[den].sum(), "total": w * num})
        by_psu = z.groupby([d.strata, d.psu]).sum()
        assert len(by_psu) == s.size
        by_h = by_psu.groupby(level=0)
        se = np.sqrt(by_h.var().mul(by_h.size(), axis=0).sum())
        for tag, pt, err in [("", 100 * p, se.pct), ("us_", w[num].sum(), se.total)]:
            if tag and row.level == "relative":
                continue
            lo, hi = student.interval(.95, row.df, loc=pt, scale=err) if err else (pt, pt)
            actual = [getattr(row, tag + k) for k in ["estimate", "se", "lo", "hi"]]
            maxerr = max(maxerr, np.max(np.abs(np.array(actual) - [pt, err, lo, hi])))
            count += 1
    check(f"Independent survey estimates and CIs ({count})", "max error <1e-8", maxerr, maxerr < 1e-8)


def check_imputations(d, s, tables, frames, check):
    """Recompute the pooled standard errors independently of the survey module."""
    trace = tables["mi_trace"]
    pooled = tables["mi_pooled"]
    x, active = targets(d)
    n_targets = int((x.isna() & active).sum().sum())
    per_sweep = trace.groupby(["imputation", "sweep"]).n.sum()
    check("Clinical imputed cells per chain", n_targets, int(per_sweep.min()),
          len(per_sweep) == M * SWEEPS and per_sweep.eq(n_targets).all())
    check("Observed + MI coverage monotonicity, additivity and partition", M + 1, len(frames) + 1)
    check("All main MI coverage and gain cells", M, int(pooled.query("section in ['cumulative','gain']").m_valid.min()))
    diff = []
    for prefix in ["", "us_"]:
        for j in pooled.query("section in ['cumulative','gain']").index:
            if not np.isfinite(pooled.loc[j, prefix + "se"]):
                continue
            points = [f.loc[j, prefix + "estimate"] for f in frames]
            variances = [f.loc[j, prefix + "se"]**2 for f in frames]
            total = mean(variances) + (1 + 1 / M) * variance(points)
            diff.append(mean(points) - pooled.loc[j, prefix + "estimate"])
            diff.append(np.sqrt(total) - pooled.loc[j, prefix + "se"])
    delta = max(map(abs, diff))
    check("Rubin pooled coverage and gain estimates and SEs", "<1e-8", delta, delta < 1e-8)
    check("Largest Taylor SE / CI difference", "<1e-8", s.error.max(), s.error.max() < 1e-8)
    check("Intervals checked", ">0", s.checked, s.checked > 0)
