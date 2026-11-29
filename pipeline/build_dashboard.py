"""Step 5 - Build the Planning Control Tower dashboard from pipeline outputs.

Reads only files written by the pipeline (no hand-typed numbers) and writes one self-contained
HTML file (no internet needed): open dashboard/control_tower.html in any browser.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

from macro_adjust import fit_predict

HERE = os.path.dirname(os.path.abspath(__file__))
MONTHS = [str(p) for p in pd.period_range("2019-01", "2028-05", freq="M")]
HIST_N = MONTHS.index("2026-10") + 1


def r(x, nd=0):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return None
    return int(round(x)) if nd == 0 else round(float(x), nd)


def build(raw, out, dest):
    rd = lambda f, **k: pd.read_csv(os.path.join(out, f), **k)
    clean = rd("clean_train.csv")
    panel = rd("model_panel.csv")
    fc = rd("forecast_final.csv")
    sm = rd("clean_sku_master.csv")
    macro = rd("clean_macro.csv")
    anom = rd("anomaly_register.csv")
    dq = rd("data_quality_report.csv")
    btm = rd("backtest_metrics.csv")
    btp = rd("backtest_predictions.csv")
    calib = json.load(open(os.path.join(out, "interval_calibration.json")))
    lpr = rd("launch_price_ratio.csv")
    src = rd("stockout_rule_check.csv")
    pp = rd("procurement_plan.csv")
    ramp = rd("launch_ramp.csv")
    imp = rd("feature_importance.csv")
    stock = rd("clean_stockouts.csv")
    rawtrain = pd.read_csv(os.path.join(raw, "train.csv"), dtype=str, keep_default_na=False)
    prof = rd("series_profile.csv")
    leadlag = rd("leadlag.csv")
    lagstab = rd("lag_stability.csv")
    evshift = rd("ev_shift.csv")
    evsens = rd("ev_sensitivity.csv")

    # ---------------- series dictionary ----------------
    keys = pd.concat([panel[["SKU_ID", "Region"]], fc[["SKU_ID", "Region"]]]).drop_duplicates()
    keys = keys.sort_values(["SKU_ID", "Region"]).reset_index(drop=True)
    kpos = {k: i for i, k in enumerate(zip(keys.SKU_ID, keys.Region))}
    smi = sm.set_index("SKU_ID")
    lastattr = panel.sort_values("Date").groupby(["SKU_ID", "Region"])[["Customer_Name", "Sales_Channel"]].last()
    fcattr = fc.groupby(["SKU_ID", "Region"])[["Customer_Name", "Sales_Channel"]].first()
    attr = fcattr.combine_first(lastattr).reindex(list(zip(keys.SKU_ID, keys.Region)))
    dicts = {}

    def enc(name, values):
        cats = sorted(set(values))
        dicts[name] = cats
        idx = {c: i for i, c in enumerate(cats)}
        return [idx[v] for v in values]

    ser = {
        "sku": enc("sku", keys.SKU_ID.tolist()),
        "region": enc("region", keys.Region.tolist()),
        "family": enc("family", [smi.at[s, "Product_Family"] for s in keys.SKU_ID]),
        "channel": enc("channel", attr["Sales_Channel"].fillna("Unknown").tolist()),
        "customer": enc("customer", attr["Customer_Name"].fillna("Unknown").tolist()),
        "powertrain": enc("powertrain", [smi.at[s, "Powertrain_Application"] for s in keys.SKU_ID]),
    }
    pi = prof.set_index(["SKU_ID", "Region"])
    ser["iclass"] = enc("iclass", [pi["Intermittency_Class"].get(k, "too sparse / new") if k in pi.index else "too sparse / new"
                                   for k in zip(keys.SKU_ID, keys.Region)])
    lost_set = set(map(tuple, prof[prof["Lost_Account"]][["SKU_ID", "Region"]].values))
    n = len(keys)
    mpos = {m: i for i, m in enumerate(MONTHS)}

    dem = [[None] * HIST_N for _ in range(n)]
    ship_sparse = []
    si = [kpos[k] for k in zip(panel.SKU_ID, panel.Region)]
    for s, d, u, dm in zip(si, panel.Date, panel.Units_Sold, panel.Units_Demand):
        t = mpos[d]
        dem[s][t] = r(dm)
        if pd.notna(u) and pd.notna(dm) and round(u) != round(dm):
            ship_sparse.append([s, t, r(u)])
    fcs = {q: [[None] * (len(MONTHS) - HIST_N) for _ in range(n)] for q in ("p10", "p50", "p90")}
    for s, d, a, b, c in zip([kpos[k] for k in zip(fc.SKU_ID, fc.Region)], fc.Date, fc.p10, fc.p50, fc.p90):
        t = mpos[d] - HIST_N
        fcs["p10"][s][t], fcs["p50"][s][t], fcs["p90"][s][t] = int(a), int(b), int(c)

    # prices by SKU x year (history modal price, forecast price from forecast_final)
    years = list(range(2019, 2029))
    pr = clean[clean.Units_Sold > 0].groupby(["SKU_ID", "Year"])["Unit_Price_USD"].median().unstack()
    pf = fc.groupby(["SKU_ID", fc.Date.str[:4].astype(int)])["Unit_Price_USD"].first().unstack()
    price = pr.combine_first(pf).reindex(index=dicts["sku"], columns=years)
    price = price.T.ffill().bfill().T
    price_list = [[r(v, 2) for v in row] for row in price.values]

    # ---------------- data health ----------------
    def labels(col):
        return int(rawtrain[col].nunique())
    before_after = [
        {"item": "Train rows", "before": len(rawtrain), "after": len(clean)},
        {"item": "Region labels", "before": labels("Region"), "after": clean.Region.nunique()},
        {"item": "Sales channel labels", "before": labels("Sales_Channel"), "after": clean.Sales_Channel.nunique()},
        {"item": "SKU_ID spellings", "before": labels("SKU_ID"), "after": clean.SKU_ID.nunique()},
        {"item": "Customer name spellings", "before": labels("Customer_Name"), "after": clean.Customer_Name.nunique()},
        {"item": "Date formats/values", "before": labels("Date"), "after": clean.Date.nunique()},
        {"item": "Duplicate Record_IDs", "before": int(rawtrain.Record_ID.duplicated().sum()), "after": 0},
        {"item": "Rows with blank Units_Sold", "before": int((rawtrain.Units_Sold.str.strip().isin(["", "-"])).sum()),
         "after": int(clean.Units_Sold.isna().sum())},
    ]

    # ---------------- anomalies ----------------
    an = anom.copy()
    an["s"] = [kpos.get(k, -1) for k in zip(an.SKU_ID, an.Region)]
    an["m"] = an.Date.map(mpos)
    glob = an[an.SKU_ID == "ALL"]
    an = an[(an.s >= 0) & an.m.notna()]
    an_rows = []
    for c in ("Category", "Anomaly_Type", "Action", "Reason"):
        an[c] = an[c].fillna("")
    cat_i = enc("an_cat", an.Category.tolist())
    typ_i = enc("an_type", an.Anomaly_Type.tolist())
    act_i = enc("an_action", an.Action.tolist())
    rea_i = enc("an_reason", an.Reason.tolist())
    for row, a1, a2, a3, a4 in zip(an.itertuples(), cat_i, typ_i, act_i, rea_i):
        an_rows.append([int(row.s), int(row.m), a1, a2, a3, a4, r(row.Units_Sold), r(row.Expected_Units)])
    glob_rows = [{"m": int(mpos[g.Date]), "type": g.Anomaly_Type, "reason": g.Reason, "action": g.Action}
                 for g in glob.itertuples()]

    # ---------------- stockouts ----------------
    so = stock.copy()
    so["Year"] = so.Date.str[:4]
    so_reason = so.groupby(["Reason", "Year"]).agg(lost=("Lost_Units", "sum"), months=("Lost_Units", "size")).reset_index()

    # ---------------- backtest ----------------
    bt_month = btp.groupby(["fold", "Date"])[["actual", "seasonal_naive", "cycle_baseline", "gbm_p50", "final_p50"]] \
        .sum().reset_index()
    if "final_p10" in btp:
        # range of a monthly TOTAL: series errors correlated with rho estimated in model.py (same RHO as the dashboard)
        RHO = calib["rho"]
        b = btp.assign(sl=(btp.final_p50 - btp.final_p10) / 1.2816, sh=(btp.final_p90 - btp.final_p50) / 1.2816)
        g = b.groupby(["fold", "Date"]).agg(p50=("final_p50", "sum"), vl=("sl", lambda x: (x ** 2).sum()),
                                            sl=("sl", "sum"), vh=("sh", lambda x: (x ** 2).sum()), sh=("sh", "sum"))
        g["final_p10"] = (g.p50 - 1.2816 * np.sqrt((1 - RHO) * g.vl + RHO * g.sl ** 2)).clip(lower=0)
        g["final_p90"] = g.p50 + 1.2816 * np.sqrt((1 - RHO) * g.vh + RHO * g.sh ** 2)
        bt_month = bt_month.merge(g[["final_p10", "final_p90"]].reset_index(), on=["fold", "Date"])
        cov = ((bt_month.actual >= bt_month.final_p10) & (bt_month.actual <= bt_month.final_p90)).mean()
        print("monthly-total backtest: share of months inside P10-P90 = %.2f" % cov)
    bt_month = bt_month.round(0)

    # ---------------- macro lead/lag (from drivers.py) + what-if elasticities ----------------
    mm = macro.set_index("Date")
    icols = [c for c in mm.columns if c not in ("Year", "Month")]
    heat = [{"family": r.Product_Family, "indicator": r.Indicator, "period": r.Period, "corr": r.Corr, "lag": int(r.Lag)}
            for r in leadlag.itertuples()]
    res, _ = fit_predict(panel, macro, "2026-10", MONTHS[HIST_N:])
    whatif = {f_: [{"indicator": c, "lag": L, "beta": round(b, 5), "sd": round(sd_, 4)}
                   for (c, L), b, sd_ in zip(v["drivers"], v["beta"], v["sd"])] for f_, v in res.items()}
    macro_series = {c: [r(v, 2) for v in mm[c].reindex(MONTHS).values] for c in icols}

    # ---------------- lifecycle ----------------
    life = []
    for s_, row in sm[sm.Replaces_SKU.notna() | sm.EOL_Date.notna()].iterrows():
        life.append({"sku": row.SKU_ID, "powertrain": row.Powertrain_Application, "launch": row.Launch_Date,
                     "eol": row.EOL_Date if isinstance(row.EOL_Date, str) else "", "replaces": row.Replaces_SKU
                     if isinstance(row.Replaces_SKU, str) else "", "status": row.Lifecycle_Status})

    # ---------------- exceptions ----------------
    ex = []
    for s_ in range(n):
        h = [v for v in dem[s_][HIST_N - 12:HIST_N] if v is not None]
        f12 = fcs["p50"][s_][:12]
        if any(v is None for v in f12):
            continue
        last12, next12 = (sum(h) if h else 0), sum(f12)
        p90, p50 = sum(fcs["p90"][s_][:12]), max(next12, 1)
        sku, reg = keys.SKU_ID[s_], keys.Region[s_]
        reasons = []
        if last12 == 0 and next12 > 0:
            reasons.append("New launch, no history")
        elif last12 > 0 and abs(next12 / last12 - 1) > 0.4:
            la = smi.at[sku, "Launch_Date"]
            if isinstance(la, str) and la >= "2025-11":
                reasons.append("Launched %s, still ramping up (only %d months of history)" % (la, len(h)))
            else:
                reasons.append("Next 12m %+.0f%% vs last 12m" % (100 * (next12 / last12 - 1)))
        if p90 / p50 > 2.0 and next12 > 50:
            reasons.append("Wide range: P90 = %.1fx P50" % (p90 / p50))
        if (sku, reg) in lost_set:
            reasons.append("Lost account: no order for 6+ months, forecast set to 0")
        e = smi.at[sku, "EOL_Date"]
        if isinstance(e, str) and e <= "2028-05":
            reasons.append("EOL %s" % e)
        if reasons:
            ex.append({"s": s_, "sku": sku, "region": reg, "last12": last12, "next12": next12,
                       "p90_12": p90, "reason": "; ".join(reasons)})
    ex = sorted(ex, key=lambda d: -abs(d["next12"] - d["last12"]))

    # ---------------- per-series rule flags for the control tower ----------------
    fr = fc.assign(s=[kpos[k] for k in zip(fc.SKU_ID, fc.Region)], rule=fc["rule"].fillna(""))
    flags = {"lost": sorted(set(fr.loc[fr.rule.str.contains("lost_account"), "s"].tolist())),
             "launch": sorted(set(fr.loc[fr.rule.str.contains("launch_ramp"), "s"].tolist())),
             "eol": sorted(set(fr.loc[fr.rule.str.contains("after_EOL"), "s"].tolist()))}
    orion = fr[fr.rule.str.contains("orion")]
    orion_cut = {"units": int(round((orion.p50 / 0.2 - orion.p50).sum())),
                 "value": round(float(((orion.p50 / 0.2 - orion.p50) * orion.Unit_Price_USD).sum()), 0),
                 "series": int(orion.s.nunique()), "months": sorted(orion.Date.unique().tolist())}
    replaced_by = {l["replaces"]: l["sku"] for l in life if l["replaces"]}
    fam_conf = {r["value"]: r["WAPE"] for r in btm[(btm.model == "final_p50") & (btm.dimension == "Product_Family")].to_dict("records")}
    top_driver = {}
    if len(leadlag):
        full = leadlag[leadlag.Period.str.startswith("2021-01 to 2026")]
        for fam_, g_ in full.groupby("Product_Family"):
            t_ = g_.loc[g_.Corr.abs().idxmax()]
            st_ = lagstab[lagstab.Product_Family == fam_].sort_values("Window_End")
            top_driver[fam_] = {"indicator": t_.Indicator, "lag": int(t_.Lag), "corr": round(float(t_.Corr), 2),
                                "lag_then": int(st_.Lag.iloc[0]) if len(st_) else None,
                                "lag_now": int(st_.Lag.iloc[-1]) if len(st_) else None}

    # facts quoted in dashboard text, computed here so nothing is typed by hand
    ev_ = pd.read_csv(os.path.join(out, "clean_events.csv"), keep_default_na=False)
    rises = []
    for e_ in ev_[(ev_.Event_Type == "Price Change") & ev_.Description.str.contains("Annual")].itertuples():
        if e_.Start_Date[:7] >= MONTHS[HIST_N]:
            rises.append({"month": e_.Start_Date[:7], "pct": float(e_.Description.split("about ")[1].split("%")[0])})
    rk = ramp.sort_values("k")
    facts = {
        "price_rises": rises,
        "zero_acc": round(100 * float(((btp.actual == 0) & (btp.final_p50 < 0.5)).sum() / max(1, (btp.actual == 0).sum())), 1),
        "ramp_m1": round(100 * float(rk.ratio.iloc[0])), "ramp_full_k": int(rk[rk.ratio >= 0.99].k.min()) if (rk.ratio >= 0.99).any() else None,
        "n_past_repl": int(sum(1 for l in life if l["replaces"] and l["launch"] <= MONTHS[HIST_N - 1])),
        "n_eol_window": int(sum(1 for l in life if l["eol"] and MONTHS[HIST_N] <= l["eol"] <= MONTHS[-1])),
    }

    payload = {
        "facts": facts, "calib": calib, "launch_price": lpr.to_dict("records"), "stockout_rule": src.to_dict("records"),
        "flags": flags, "orion": orion_cut, "replaced_by": replaced_by, "fam_conf": fam_conf, "top_driver": top_driver,
        "months": MONTHS, "hist_n": HIST_N, "dicts": dicts, "series": ser,
        "dem": dem, "ship": ship_sparse, "fc": fcs, "years": years, "price": price_list,
        "dq": dq.to_dict("records"), "before_after": before_after,
        "anom": an_rows, "anom_global": glob_rows,
        "so_reason": so_reason.to_dict("records"),
        "bt_metrics": btm.to_dict("records"), "bt_month": bt_month.to_dict("records"),
        "heat": heat, "whatif": whatif, "macro": macro_series,
        "lagstab": lagstab.to_dict("records"), "evshift": evshift.to_dict("records"), "evsens": evsens.to_dict("records"),
        "class_def": "Syntetos-Boylan on the last 36 months: ADI = months per non-zero order (cut 1.32), CV2 = squared coefficient of variation of non-zero orders (cut 0.49)",
        "procurement": pp.round(0).to_dict("records"),
        "life": life, "ramp": ramp.round(3).to_dict("records"),
        "exceptions": ex[:400], "importance": imp.head(15).to_dict("records"),
        "sku_desc": {s: smi.at[s, "SKU_Description"] for s in dicts["sku"]},
        "sku_launch": {s: smi.at[s, "Launch_Date"] for s in dicts["sku"]},
        "sku_eol": {s: (smi.at[s, "EOL_Date"] if isinstance(smi.at[s, "EOL_Date"], str) else "") for s in dicts["sku"]},
        "generated_from": "pipeline outputs in %s" % os.path.basename(os.path.abspath(out)),
    }
    js = json.dumps(payload, separators=(",", ":"), default=lambda o: None if (isinstance(o, float) and np.isnan(o)) else o)
    js = js.replace("NaN", "null")
    tpl = open(os.path.join(HERE, "dashboard_template.html"), encoding="utf-8").read()
    # the Lab fonts (Archivo Black, DM Sans) are embedded so the dashboard stays one offline file
    import base64
    ff = ""
    for fam, fn, wt in [("Archivo Black", "ArchivoBlack-Regular.ttf", "400"), ("DM Sans", "DMSans.ttf", "100 1000")]:
        with open(os.path.join(HERE, "fonts", fn), "rb") as fh:
            ff += "@font-face { font-family:'%s'; src:url(data:font/ttf;base64,%s) format('truetype'); font-weight:%s; font-display:swap; }\n" % (
                fam, base64.b64encode(fh.read()).decode(), wt)
    html = tpl.replace("/*__FONTS__*/", ff).replace("/*__DATA__*/null", js)
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    with open(dest, "w", encoding="utf-8") as f:
        f.write(html)
    print("dashboard written: %s (%.1f MB)" % (dest, len(html) / 1e6))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dest", required=True)
    a = ap.parse_args()
    build(a.raw, a.out, a.dest)
