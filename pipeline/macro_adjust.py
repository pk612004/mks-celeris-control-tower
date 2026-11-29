"""Family-level macro growth model (linear, extrapolates) used to reconcile SKU forecasts.

For each family: log YoY growth of monthly demand (3-month smoothed) ~ YoY change of the
family's leading indicators at their lags (from the lead/lag analysis, chosen on the training window only).
"""
import numpy as np
import pandas as pd

LAGS = range(1, 7)


def _fam_series(panel, cutoff):
    p = panel[(panel["Date"] <= cutoff) & (panel["Region"] != "Middle East & Africa")]
    f = p.groupby(["Product_Family", "Date"])["Units_Model"].sum().unstack(0).sort_index()
    return f


RECENT = None  # tested 24 and 36 recent months: worse family-month WAPE (19.4% vs 9.5% on fold 2025-03); full period kept


def fit_predict(panel, macro, cutoff, target_months, top_k=2, ridge=1.0, recent=None):
    """Return DataFrame family x target month of predicted YoY log-growth, plus anchor totals."""
    f = _fam_series(panel, cutoff)
    f3 = f.rolling(3, min_periods=3).mean()
    g = np.log(f3).diff(12)
    m = macro.set_index("Date")
    cols = [c for c in m.columns if c not in ("Year", "Month")]
    yoy = m[cols] - m[cols].shift(12)
    out = {}
    for fam in f.columns:
        y = g[fam].dropna()
        y = y[y.index >= "2021-01"]
        best = []
        win = y.index[-recent:] if recent else y.index
        for c in cols:
            for L in LAGS:
                x = yoy[c].shift(L).reindex(win)
                ok = x.notna()
                if ok.sum() < 12:
                    continue
                r = np.corrcoef(x[ok], y.reindex(win)[ok])[0, 1]
                best.append((abs(r), c, L))
        best.sort(reverse=True)
        chosen, seen = [], set()
        for _, c, L in best:
            if c not in seen:
                chosen.append((c, L)); seen.add(c)
            if len(chosen) == top_k:
                break
        X = np.column_stack([yoy[c].shift(L).reindex(y.index).values for c, L in chosen])
        mu, sd = X.mean(0), X.std(0) + 1e-9
        Xs = np.column_stack([np.ones(len(y)), (X - mu) / sd])
        A = Xs.T @ Xs + ridge * np.diag([0] + [1] * len(chosen))
        beta = np.linalg.solve(A, Xs.T @ y.values)
        Xt = np.column_stack([yoy[c].shift(L).reindex(target_months).values for c, L in chosen])
        Xt = np.column_stack([np.ones(len(target_months)), (Xt - mu) / sd])
        out[fam] = {"growth": pd.Series(Xt @ beta, index=target_months), "drivers": chosen,
                    "beta": beta[1:].tolist(), "sd": sd.tolist(),
                    "r2": 1 - ((y.values - Xs @ beta) ** 2).sum() / ((y.values - y.mean()) ** 2).sum()}
    return out, f


def family_targets(panel, macro, cutoff, target_months, recent=RECENT):
    """Predicted family monthly totals: same month last year (actual or predicted) x exp(growth)."""
    res, f = fit_predict(panel, macro, cutoff, target_months, recent=recent)
    tot = {}
    for fam, r in res.items():
        hist = f[fam].copy()
        # de-seasonalised anchor: 12-month window around t-12
        pred = {}
        for t in target_months:
            ly = str(pd.Period(t, "M") - 12)
            base = hist.get(ly, np.nan) if ly <= cutoff else pred.get(ly, np.nan)
            pred[t] = base * np.exp(r["growth"][t])
        tot[fam] = pd.Series(pred)
    return pd.DataFrame(tot), res
