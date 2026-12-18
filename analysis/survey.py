"""Domain estimation with nested PSU totals and a pairwise variance check."""

import numpy as np
import pandas as pd
from scipy.stats import t
from scipy.special import stdtrit

CRIT = t.ppf(.975, np.arange(1, 201))
CHECK = -stdtrit(np.arange(1, 201, dtype=float), .025)


class Design:
    """Use the full MEC design and retain zero contributions outside each domain."""

    def __init__(self, full, d):
        cols = ["strata", "psu"]
        ids = pd.MultiIndex.from_frame(full.loc[full.mec.eq(1), cols]).unique().sort_values()
        self.idx = ids.get_indexer(pd.MultiIndex.from_frame(d[cols]))
        self.w = d.weight_mec_7p2.to_numpy() / 1e6
        self.h = ids.get_level_values(0).to_numpy()
        self.size = len(ids)
        assert self.idx.min() >= 0 and (self.w > 0).all()
        # Zero contributions are retained for every sampled PSU outside a domain.
        self.center = np.zeros((self.size, self.size))
        pairs = []
        for h in np.unique(self.h):
            k = np.flatnonzero(self.h == h)
            m = len(k)
            self.center[np.ix_(k, k)] = np.sqrt(m / (m - 1)) * (np.eye(m) - 1 / m)
            for j in range(m):
                for i in range(j):
                    v = np.zeros(self.size)
                    v[k[i]], v[k[j]] = 1, -1
                    pairs.append(v / np.sqrt(m - 1))
        self.pairs = np.array(pairs)
        self.error = np.zeros(3)
        self.checked = 0

    def totals(self, y):
        return np.bincount(self.idx, self.w * y, minlength=self.size)

    def df(self, den):
        active = den > 0
        return int(active.sum() - len(np.unique(self.h[active])))

    def interval(self, q, u, alt, df):
        if df <= 0:
            return dict(estimate=q, se=np.nan, lo=np.nan, hi=np.nan, df=df)
        se = np.linalg.norm(self.center @ u)
        half = CRIT[df - 1] * se
        # Compare against pairwise contrasts of raw PSU totals, scaled separately.
        second = np.sqrt(alt @ alt)
        delta = CHECK[df - 1] * second
        self.error = np.maximum(self.error, np.abs([se - second, (q - half) - (q - delta), (q + half) - (q + delta)]))
        self.checked += 1
        return dict(estimate=q, se=se, lo=q - half, hi=q + half, df=df)

    def ratio(self, num, den, scale):
        base = den.sum()
        if not base:
            return np.nan, np.full(self.size, np.nan), np.full(len(self.pairs), np.nan)
        q = num.sum() / base
        return q * scale, (num - q * den) * scale / base, ((self.pairs @ num) - q * (self.pairs @ den)) * scale / base

    def estimate(self, y, mask, unit="%", quantiles=False):
        valid = mask & np.isfinite(y)
        den = self.totals(valid)
        num = self.totals(np.where(valid, y, 0.))
        df = self.df(den)
        parts = self.ratio(num, den, 100 if unit in ["%", "pp"] else 1)
        info = dict(unit=unit, n_domain=mask.sum(), n_valid=valid.sum(), den_m=den.sum())
        info.update(self.interval(*parts, df))
        if unit in ["%", "pp"]:
            info["n"] = int(np.sum(y[valid]))
            total = self.interval(num.sum(), num, self.pairs @ num, df) if valid.any() else {}
            info.update({"us_" + k: v for k, v in total.items() if k != "df"})
        if quantiles and valid.any():
            order = np.argsort(y[valid])
            cw = np.cumsum(self.w[valid][order])
            qs = y[valid][order][np.searchsorted(cw, cw[-1] * np.array([.25, .5, .75]))]
            info.update(zip(["q25", "median", "q75"], qs))
        return info, parts, den


def pool(frames):
    """Combine survey estimates using Rubin's rules and Barnard–Rubin degrees of freedom."""
    M = len(frames)
    keys = ["section", "population", "measure", "level"]
    out = frames[0][keys + ["unit"]].copy()
    for frame in frames:
        assert frame[keys].equals(out[keys])

    def stack(k):
        return np.stack([frame[k].to_numpy(float) for frame in frames])

    for k in ["n_domain", "n_valid", "n", "den_m"]:
        z = stack(k)
        out[k + "_mean"], out[k + "_min"], out[k + "_max"] = z.mean(0), z.min(0), z.max(0)
    nu = stack("df").min(0)
    for prefix in ["", "us_"]:
        q, u = stack(prefix + "estimate"), stack(prefix + "se")**2
        n = np.isfinite(q + u).sum(0)
        mean, within, between = q.mean(0), u.mean(0), q.var(0, ddof=1)
        between[~(np.ptp(q, axis=0) > 1e-12) & (n == M)] = 0
        var = within + (1 + 1 / M) * between
        # Barnard-Rubin small-sample degrees of freedom, using minimum domain df.
        with np.errstate(divide="ignore", invalid="ignore"):
            lam = (1 + 1 / M) * between / var
            obs = nu * (nu + 1) / (nu + 3) * (1 - lam)
            df = np.where(between == 0, nu, 1 / (lam**2 / (M - 1) + 1 / obs))
            good = (n == M) & (df > 0)
            half = t.ppf(.975, np.where(good, df, np.nan)) * np.sqrt(var)
        for key, val in dict(estimate=mean, se=np.sqrt(var), lo=mean - half, hi=mean + half, df=df,
                            within=within, between=between).items():
            out[prefix + key] = np.where(good, val, np.nan)
        # A nonempty sparse cell can support a point even with zero domain df.
        out[prefix + "estimate"] = mean
        out[prefix + "m_valid"] = n
    return out
