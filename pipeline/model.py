"""Step 3 - Baselines, global quantile model, 19-month rolling-origin backtest, final forecast.

Outputs (in --out):
  backtest_predictions.csv  every (series, origin, horizon) in the backtest with all models
  backtest_metrics.csv      WAPE and bias by model x (overall | family | region | horizon)
  feature_importance.csv    permutation importance of the P50 model (last fold)
  forecast_raw.csv          P10/P50/P90 for every series alive at 2026-10, Nov 2026 - May 2028
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from features import CAT_COLS, Panel, feature_cols, month_label, tidx
from macro_adjust import family_targets

HORIZON = 19
LAST_OBS = "2026-10"
FOLDS = ["2023-10", "2025-03"]          # each gives a full 19-month window of actuals
TRAIN_FROM = "2021-01"                   # earliest origin used for training
ORIGIN_STEP = 3
QUANTILES = {"p10": 0.1, "p50": 0.5, "p90": 0.9}
SEED = 7
W_CYCLE = 0.2       # ensemble weight of the cycle baseline
W_MACRO = 0.5       # weight of the macro family-growth model in the top-down reconciliation (0.3 -> 0.5 halves the worst fold bias, -4.9% -> -2.4%, for +0.2 WAPE)


def fit_quantile(X, y, w, alpha, cats):
    m = HistGradientBoostingRegressor(
        loss="quantile", quantile=alpha, learning_rate=0.06, max_iter=400, max_leaf_nodes=63,
        min_samples_leaf=80, l2_regularization=1.0, categorical_features=cats,
        early_stopping=False, random_state=SEED)
    m.fit(np.asarray(X, dtype=np.float64), y, sample_weight=w)    # plain array: no second DataFrame copy
    return m


def train_frame(P, cutoff_t):
    origins = list(range(tidx(TRAIN_FROM), cutoff_t - 0, ORIGIN_STEP))
    # rows are filtered chunk by chunk inside build() so the unfiltered frame is never held in memory
    return P.build(origins, range(1, HORIZON + 1),
                   keep=lambda d: (d["t"] <= cutoff_t) & np.isfinite(d["y"]) & ~d["excl"])


def baselines(P, df):
    """Seasonal naive and cycle-mask x typical order (Phase 1 method)."""
    Y = P.Y
    out_sn, out_cm = np.zeros(len(df)), np.zeros(len(df))
    s, T, t, h = df["series"].values, df["origin"].values, df["t"].values, df["h"].values
    k = np.ceil(h / 12.0).astype(int)
    j = t - 12 * k
    sn = Y[s, np.clip(j, 0, None)]
    sn2 = Y[s, np.clip(j - 12, 0, None)]
    out_sn = np.where(np.isfinite(sn), sn, np.where(np.isfinite(sn2), sn2, 0))
    # cycle mask: majority over same calendar month in the last 3 years; size = median non-zero of last 12
    for T0 in np.unique(T):
        m = T == T0
        H = Y[:, max(0, T0 - 35):T0 + 1]
        months = (np.arange(max(0, T0 - 35), T0 + 1)) % 12
        last12 = Y[:, max(0, T0 - 11):T0 + 1]
        with np.errstate(all="ignore"):
            size = np.nanmedian(np.where(last12 > 0, last12, np.nan), 1)
        size = np.nan_to_num(size)
        for i in np.where(m)[0]:
            ss, tt = s[i], t[i]
            v = H[ss, months == tt % 12]
            v = v[np.isfinite(v)]
            on = (v > 0).mean() >= 0.5 if len(v) else True
            out_cm[i] = size[ss] if on else 0.0
    return out_sn, out_cm


def tsb(P, df, alpha=0.1, beta=0.1):
    """Teunter-Syntetos-Babai: smoothed order probability x smoothed order size, flat over the horizon."""
    out = np.zeros(len(df))
    s, T = df["series"].values, df["origin"].values
    for T0 in np.unique(T):
        Y = P.Y[:, :T0 + 1]
        n = Y.shape[0]
        p = np.full(n, np.nan)
        z = np.full(n, np.nan)
        for t in range(Y.shape[1]):
            y = Y[:, t]
            ok = np.isfinite(y)
            occ = (y > 0).astype(float)
            init = ok & np.isnan(p)
            p[init] = occ[init]
            upd = ok & ~init
            p[upd] = p[upd] + beta * (occ[upd] - p[upd])
            pos = ok & (y > 0)
            zi = pos & np.isnan(z)
            z[zi] = y[zi]
            zu = pos & ~zi
            z[zu] = z[zu] + alpha * (y[zu] - z[zu])
        f = np.nan_to_num(p) * np.nan_to_num(z)
        m = T == T0
        out[m] = f[s[m]]
    return out


def lost_series(P, cutoff_t):
    """Series that ordered before but not in the last 6 months, with no EOL before the cutoff."""
    Y = P.Y[:, :cutoff_t + 1]
    nzpos = np.where(np.nan_to_num(Y) > 0, np.arange(Y.shape[1]), -1).max(1)
    nnz = (np.nan_to_num(Y) > 0).sum(1)
    eol = P.attr["EOL_t"].values
    eol_done = np.isfinite(eol) & (eol <= cutoff_t)
    return (nzpos >= 0) & (nzpos <= cutoff_t - 6) & (nnz >= 6) & ~eol_done


def predict(models, Xdf, scale, cols):
    out = {}
    for q, m in models.items():
        out[q] = np.clip(m.predict(Xdf[cols].to_numpy(dtype=np.float64)), 0, None) * scale
    # enforce monotone quantiles
    if {"p10", "p50", "p90"} <= set(out):
        out["p10"] = np.minimum(out["p10"], out["p50"])
        out["p90"] = np.maximum(out["p90"], out["p50"])
    return out


def combine(df, panel, macro, cutoff, lost=None):
    """Ensemble (GBM + cycle baseline) then reconcile family-month totals toward the macro model.
    df needs: Date, Product_Family, Region, gbm_p50, cycle_baseline (+ optional gbm_p10/gbm_p90)."""
    ens = (1 - W_CYCLE) * df["gbm_p50"].values + W_CYCLE * df["cycle_baseline"].values
    months = sorted(df["Date"].unique())
    T, res = family_targets(panel, macro, cutoff, months)
    tmp = df.assign(ens=ens)
    g = tmp[tmp["Region"] != "Middle East & Africa"].groupby(["Date", "Product_Family"])["ens"].sum()
    Ts = T.stack()
    Ts.index.names = ["Date", "Product_Family"]
    fac = (((1 - W_MACRO) * g + W_MACRO * Ts.reindex(g.index)) / g).clip(0.7, 1.4).fillna(1.0)
    f = pd.Series(list(zip(df["Date"], df["Product_Family"]))).map(fac).fillna(1.0).values
    final = ens * f
    if lost is not None:                       # lost-account rule: no orders for 6+ months, not EOL
        final = np.where(lost, 0.0, final)
    out = {"final_p50": final}
    drivers = pd.DataFrame([{"Product_Family": k, "driver_1": "%s (lag %d)" % v["drivers"][0],
                             "driver_2": "%s (lag %d)" % v["drivers"][1], "R2": round(v["r2"], 2)}
                            for k, v in res.items()])
    return out, fac, drivers


def _bucket(h, nzr):
    hb = np.where(h <= 6, "h1-6", np.where(h <= 12, "h7-12", "h13-19"))
    cls = np.where(nzr >= 0.95, "regular", "intermittent")
    return pd.Series(hb).str.cat(pd.Series(cls), sep="|").values


def interval_table(bt):
    """Empirical 10th/90th percentiles of actual / P50 by horizon bucket x series class (conformal-style)."""
    b = bt[bt["final_p50"] > 0.5]
    key = _bucket(b["h"].values, b["nzr12"].values)
    r = pd.Series(b["actual"].values / b["final_p50"].values)
    q = r.groupby(key).quantile([0.1, 0.9]).unstack()
    q.columns = ["q10", "q90"]
    q.index.name = "bucket"
    return q


def apply_intervals(df, tab):
    key = _bucket(df["h"].values, df["nzr12"].values)
    q10 = pd.Series(key).map(tab["q10"]).fillna(0.5).values
    q90 = pd.Series(key).map(tab["q90"]).fillna(1.6).values
    p50 = df["final_p50"].values
    lo = np.minimum(p50 * q10, p50)
    lo = np.where(lo < 0.5, 0.0, lo)          # forecasts are whole units: a P10 below half a unit is 0
    return lo, np.maximum(p50 * q90, p50)


def agg_band(g, rho):
    """P10/P90 of a SUM of series: var = (1-rho)*sum(sigma^2) + rho*(sum sigma)^2 (same formula as the dashboard)."""
    sl = (g["final_p50"] - g["final_p10"]) / 1.2816
    sh = (g["final_p90"] - g["final_p50"]) / 1.2816
    p50 = g["final_p50"].sum()
    lo = max(0.0, p50 - 1.2816 * np.sqrt((1 - rho) * (sl ** 2).sum() + rho * sl.sum() ** 2))
    hi = p50 + 1.2816 * np.sqrt((1 - rho) * (sh ** 2).sum() + rho * sh.sum() ** 2)
    return lo, hi


def agg_coverage(bt, keys, rho):
    inside = []
    for _, g in bt.groupby(keys):
        lo, hi = agg_band(g, rho)
        a = g["actual"].sum()
        inside.append(lo <= a <= hi)
    return float(np.mean(inside))


RHO_GRID = np.round(np.arange(0, 0.61, 0.01), 2)


def estimate_rho(bt):
    """Error correlation between series, chosen so family x month totals in the backtest are inside P10-P90 80% of the time.
    Checked out of sample (choose on one fold, test on the other) and at other aggregation levels."""
    keys = ["fold", "Date", "Product_Family"]
    cov = {r: agg_coverage(bt, keys, r) for r in RHO_GRID}
    rho = float(min(RHO_GRID, key=lambda r: abs(cov[r] - 0.8)))
    res = {"rho": rho, "target": 0.8, "family_month": round(cov[rho], 3),
           "total_month": round(agg_coverage(bt, ["fold", "Date"], rho), 3),
           "region_month": round(agg_coverage(bt, ["fold", "Date", "Region"], rho), 3),
           "family_region_month": round(agg_coverage(bt, ["fold", "Date", "Product_Family", "Region"], rho), 3),
           "series_month": round(float(((bt.actual >= bt.final_p10) & (bt.actual <= bt.final_p90)).mean()), 3)}
    folds = sorted(bt["fold"].unique())
    if len(folds) == 2:
        oos = {}
        for f_in, f_out in [(folds[0], folds[1]), (folds[1], folds[0])]:
            a_, b_ = bt[bt.fold == f_in], bt[bt.fold == f_out]
            c_ = {r: agg_coverage(a_, keys, r) for r in RHO_GRID}
            r_ = float(min(RHO_GRID, key=lambda r: abs(c_[r] - 0.8)))
            oos[f_out] = {"rho_from_other_fold": r_, "family_month_coverage": round(agg_coverage(b_, keys, r_), 3)}
        res["out_of_sample"] = oos
    return res


def wape(a, f):
    return 100 * np.abs(a - f).sum() / max(a.sum(), 1e-9)


def bias(a, f):
    return 100 * (f.sum() - a.sum()) / max(a.sum(), 1e-9)


def metrics(bt, attr):
    bt = bt.merge(attr[["Product_Family", "Region", "Intermittency_Class"]], left_on="series", right_index=True)
    rows = []
    for mdl in ["seasonal_naive", "cycle_baseline", "tsb", "gbm_p50", "final_p50"]:
        for dim in [None, "Product_Family", "Region", "h", "fold", "Intermittency_Class"]:
            groups = [("All", bt)] if dim is None else bt.groupby(dim)
            for key, g in groups:
                rows.append({"model": mdl, "dimension": dim or "overall", "value": str(key),
                             "WAPE": round(wape(g["actual"].values, g[mdl].values), 2),
                             "Bias_pct": round(bias(g["actual"].values, g[mdl].values), 2),
                             "actual_units": float(g["actual"].sum())})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--skip-backtest", action="store_true")
    a = ap.parse_args()
    out = a.out
    t0 = time.time()
    panel = pd.read_csv(os.path.join(out, "model_panel.csv"))
    macro = pd.read_csv(os.path.join(out, "clean_macro.csv"))
    P = Panel(panel, pd.read_csv(os.path.join(out, "clean_sku_master.csv")),
              pd.read_csv(os.path.join(out, "clean_macro.csv")),
              pd.read_csv(os.path.join(out, "clean_events.csv"), keep_default_na=False), "2028-05")
    print("panel ready: %d series, %.0fs" % (len(P.keys), time.time() - t0))

    if not a.skip_backtest:
        allbt = []
        imp = None
        for fi, cut in enumerate(FOLDS):
            ct = tidx(cut)
            tr = train_frame(P, ct)
            cols = feature_cols(tr)
            cats = [c in CAT_COLS for c in cols]
            ytr = (tr["y"] / tr["scale"]).clip(upper=20).values
            qs = {"p50": 0.5}
            models = {q: fit_quantile(tr[cols], ytr, tr["scale"].values, al, cats) for q, al in qs.items()}
            te = P.build([ct], range(1, HORIZON + 1))
            te = te[np.isfinite(te["y_eval"]) & ~te["excl"]]
            pr = predict(models, te, te["scale"].values, cols)
            sn, cm = baselines(P, te)
            bt = pd.DataFrame({"fold": cut, "series": te["series"].values, "origin": cut,
                               "Date": [month_label(x) for x in te["t"].values], "h": te["h"].values,
                               "actual": te["y_eval"].values, "seasonal_naive": sn, "cycle_baseline": cm,
                               "gbm_p50": pr["p50"], "nzr12": te["nzr12"].values, "tsb": tsb(P, te)})
            bt["Product_Family"] = P.attr["Product_Family"].values[bt["series"].values]
            bt["Region"] = P.attr["Region"].values[bt["series"].values]
            lost = lost_series(P, ct)[bt["series"].values]
            comb, _, _ = combine(bt, panel, macro, cut, lost)
            for k, v in comb.items():
                bt[k] = v
            allbt.append(bt)
            print("fold %s: train %d rows, test %d | WAPE naive %.1f cycle %.1f tsb %.1f gbm %.1f final %.1f (bias %.1f) | lost series %d | %.0fs" % (
                cut, len(tr), len(te), wape(bt.actual, bt.seasonal_naive), wape(bt.actual, bt.cycle_baseline), wape(bt.actual, bt.tsb),
                wape(bt.actual, bt.gbm_p50), wape(bt.actual, bt.final_p50), bias(bt.actual, bt.final_p50),
                int(lost_series(P, ct).sum()), time.time() - t0))
            if fi == len(FOLDS) - 1:
                # out-of-sample check of the intervals: calibrate on earlier folds, test on this one
                tab = interval_table(pd.concat(allbt[:-1]))
                lo, hi = apply_intervals(bt, tab)
                print("   intervals calibrated on earlier fold: actual < P10 %.3f, actual > P90 %.3f" % (
                    (bt.actual < lo).mean(), (bt.actual > hi).mean()))
                # cheap permutation importance on a sample
                rng = np.random.default_rng(SEED)
                smp = te.sample(min(20000, len(te)), random_state=SEED)
                base = wape(smp["y_eval"].values, predict({"p50": models["p50"]}, smp, smp["scale"].values, cols)["p50"])
                rows = []
                for c in cols:
                    x = smp.copy()
                    x[c] = rng.permutation(x[c].values)
                    w = wape(smp["y_eval"].values, predict({"p50": models["p50"]}, x, x["scale"].values, cols)["p50"])
                    rows.append({"feature": c, "wape_increase": round(w - base, 3)})
                imp = pd.DataFrame(rows).sort_values("wape_increase", ascending=False)
        bt = pd.concat(allbt, ignore_index=True)
        attr = P.attr
        bt2 = bt.drop(columns=["Region", "Product_Family"]).merge(
            attr[["SKU_ID", "Region", "Product_Family", "Intermittency_Class"]], left_on="series", right_index=True)
        bt2.drop(columns=["series"]).to_csv(os.path.join(out, "backtest_predictions.csv"), index=False)
        metrics(bt.drop(columns=["Region", "Product_Family"]), attr).to_csv(os.path.join(out, "backtest_metrics.csv"), index=False)
        imp.to_csv(os.path.join(out, "feature_importance.csv"), index=False)
        interval_table(bt).to_csv(os.path.join(out, "interval_table.csv"))
        lo, hi = apply_intervals(bt, interval_table(bt))
        bt2["final_p10"], bt2["final_p90"] = lo, hi
        bt["final_p10"], bt["final_p90"] = lo, hi
        rho = estimate_rho(bt)
        with open(os.path.join(out, "interval_calibration.json"), "w") as fh:
            json.dump(rho, fh, indent=1)
        print("interval calibration:", rho)
        bt2.drop(columns=["series"]).to_csv(os.path.join(out, "backtest_predictions.csv"), index=False)

    # ---------------- final fit on everything up to 2026-10 ----------------
    ct = tidx(LAST_OBS)
    tr = train_frame(P, ct)
    cols = feature_cols(tr)
    cats = [c in CAT_COLS for c in cols]
    ytr = (tr["y"] / tr["scale"]).clip(upper=20).values
    wtr, n_train = tr["scale"].values, len(tr)
    X = tr[cols].to_numpy(dtype=np.float64)
    del tr                                          # keep only the feature matrix while the model trains
    models = {"p50": fit_quantile(X, ytr, wtr, 0.5, cats)}
    del X, ytr
    fc = P.build([ct], range(1, HORIZON + 1), with_target=False)
    pr = predict(models, fc, fc["scale"].values, cols)
    sn, cm = baselines(P, fc)
    res = pd.DataFrame({"SKU_ID": P.attr["SKU_ID"].values[fc["series"].values],
                        "Region": P.attr["Region"].values[fc["series"].values],
                        "Product_Family": P.attr["Product_Family"].values[fc["series"].values],
                        "Date": [month_label(x) for x in fc["t"].values], "h": fc["h"].values,
                        "gbm_p50": pr["p50"], "nzr12": fc["nzr12"].values,
                        "cycle_baseline": cm, "seasonal_naive": sn})
    lost = lost_series(P, ct)[fc["series"].values]
    res["lost_account"] = lost
    comb, fac, drivers = combine(res, panel, macro, LAST_OBS, lost)
    res["final_p50"] = comb["final_p50"]
    tab = pd.read_csv(os.path.join(out, "interval_table.csv"), index_col=0)
    res["p10"], res["p90"] = apply_intervals(res, tab)
    res["p50"] = res["final_p50"]
    drivers.to_csv(os.path.join(out, "macro_drivers.csv"), index=False)
    fac.rename("macro_factor").reset_index().to_csv(os.path.join(out, "macro_factors.csv"), index=False)
    res.to_csv(os.path.join(out, "forecast_raw.csv"), index=False)
    print("final forecast: %d rows, train %d rows, %.0fs" % (len(res), n_train, time.time() - t0))


if __name__ == "__main__":
    main()
