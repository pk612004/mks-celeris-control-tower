"""Step 4 - Business-rules layer on top of the model, revenue, submission file.

Rules (problem statement section 3 + events calendar):
  R1 no demand after EOL_Date, none before Launch_Date
  R2 planned launches (no history): predecessor's would-be forecast x launch ramp curve learnt from
     the 6 past replacements (Replaces_SKU)
  R3 Orion Driveline North America retooling shutdown Jul-Aug 2027 (EV-062): x0.2
     (same depth as the measured Nexon strike, x0.21)
  R0 lost accounts (no order for 6+ months, no EOL) are zero - applied in model.py, labelled here
  R4 non-negative integers, one row per test row
Outputs: forecast_final.csv, submission.csv, launch_ramp.csv, procurement_plan.csv
"""
import argparse
import os

import numpy as np
import pandas as pd

PRICE_RISE = {"2027": 0.045, "2028": 0.040}   # EV-059, EV-065
ORION = ("Orion Driveline", "North America", "2027-07", "2027-08", 0.2)


def ramp_curve(clean, sm):
    """Average ratio (new SKU month k after launch) / (old SKU avg of 12 months before launch), per region."""
    rows = []
    for _, r in sm[sm["Replaces_SKU"].notna()].iterrows():
        new, old, lau = r["SKU_ID"], r["Replaces_SKU"], r["Launch_Date"]
        if lau > "2026-10":
            continue
        for reg in clean[clean["SKU_ID"] == new]["Region"].unique():
            o = clean[(clean["SKU_ID"] == old) & (clean["Region"] == reg) & (clean["Date"] < lau)]
            base = o.sort_values("Date")["Units_Demand"].tail(12).mean()
            if not base or np.isnan(base):
                continue
            n = clean[(clean["SKU_ID"] == new) & (clean["Region"] == reg)].set_index("Date")["Units_Demand"]
            for k in range(12):
                m = str(pd.Period(lau, "M") + k)
                if m in n.index:
                    rows.append({"new": new, "region": reg, "k": k + 1, "ratio": n[m] / base})
    df = pd.DataFrame(rows)
    curve = df.groupby("k")["ratio"].median().reindex(range(1, 13)).ffill()
    # use a monotone, capped curve: planners will not buy above the predecessor's level in year 1
    curve = curve.cummax().clip(upper=1.0)
    return curve, df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = a.out
    test = pd.read_csv(os.path.join(a.raw, "test.csv"))
    raw = pd.read_csv(os.path.join(out, "forecast_raw.csv"))
    sm = pd.read_csv(os.path.join(out, "clean_sku_master.csv"))
    clean = pd.read_csv(os.path.join(out, "clean_train.csv"))
    smi = sm.set_index("SKU_ID")

    f = test.merge(raw[["SKU_ID", "Region", "Date", "h", "p10", "p50", "p90", "gbm_p50", "cycle_baseline", "lost_account"]],
                   on=["SKU_ID", "Region", "Date"], how="left")
    f["lost_account"] = f["lost_account"].astype("boolean").fillna(False).astype(bool)
    f["rule"] = np.where(f["lost_account"], "lost_account_zero;", "")
    print("test rows without a model forecast:", f["p50"].isna().sum())

    # R2 planned launches
    curve, ramp_obs = ramp_curve(clean, sm)
    curve.rename("ratio").reset_index().to_csv(os.path.join(out, "launch_ramp.csv"), index=False)
    for sku in f.loc[f["p50"].isna(), "SKU_ID"].unique():
        pred = smi.at[sku, "Replaces_SKU"] if sku in smi.index else None
        lau = smi.at[sku, "Launch_Date"] if sku in smi.index else None
        for reg in f.loc[(f["SKU_ID"] == sku) & f["p50"].isna(), "Region"].unique():
            m = (f["SKU_ID"] == sku) & (f["Region"] == reg)
            base = raw[(raw["SKU_ID"] == pred) & (raw["Region"] == reg)].set_index("Date")
            if len(base) == 0:   # predecessor not sold in this region: average across its regions
                base = raw[raw["SKU_ID"] == pred].groupby("Date")[["p10", "p50", "p90"]].mean()
            for i in f.index[m]:
                d = f.at[i, "Date"]
                k = (pd.Period(d, "M") - pd.Period(lau, "M")).n + 1
                r = curve.get(min(k, 12), 1.0) if k >= 1 else 0.0
                for q in ("p10", "p50", "p90"):
                    f.at[i, q] = base[q].get(d, np.nan) * r
                f.at[i, "rule"] += "launch_ramp(pred=%s,k=%d);" % (pred, k)
    # anything still missing: series with no recent history -> 0
    miss = f["p50"].isna()
    f.loc[miss, ["p10", "p50", "p90"]] = 0
    f.loc[miss, "rule"] += "no_history_zero;"

    # R1 lifecycle
    eol = f["SKU_ID"].map(smi["EOL_Date"])
    lau = f["SKU_ID"].map(smi["Launch_Date"])
    after = eol.notna() & (f["Date"] > eol)
    before = lau.notna() & (f["Date"] < lau)
    f.loc[after | before, ["p10", "p50", "p90"]] = 0
    f.loc[after, "rule"] += "after_EOL_zero;"
    f.loc[before, "rule"] += "before_launch_zero;"

    # R3 Orion retooling
    cust, reg, d0, d1, k = ORION
    m = (f["Customer_Name"] == cust) & (f["Region"] == reg) & (f["Date"] >= d0) & (f["Date"] <= d1)
    f.loc[m, ["p10", "p50", "p90"]] = f.loc[m, ["p10", "p50", "p90"]] * k
    f.loc[m, "rule"] += "orion_retooling_x0.2;"

    # R4 integers
    for q in ("p10", "p50", "p90"):
        f[q] = f[q].fillna(0).clip(lower=0).round().astype(int)
    f["p10"] = np.minimum(f["p10"], f["p50"])
    f["p90"] = np.maximum(f["p90"], f["p50"])

    # prices: 2026 list price, +4.5% Jan 2027, +4.0% Jan 2028; new SKUs: predecessor's price x learnt launch premium
    last_price = clean[clean["Year"] == 2026].groupby("SKU_ID")["Unit_Price_USD"].agg(lambda s: s.round(2).mode().iloc[0])
    # successor / predecessor price in the successor's first sales year, learnt from past replacements
    sold = clean[clean["Units_Sold"] > 0]
    ratios = []
    for sku, row in smi[smi["Replaces_SKU"].notna()].iterrows():
        a_ = sold[sold["SKU_ID"] == sku]
        if not len(a_):
            continue
        y0 = a_["Year"].min()
        pre = sold[(sold["SKU_ID"] == row["Replaces_SKU"]) & (sold["Year"] == y0)]["Unit_Price_USD"].median()
        if pre > 0:
            ratios.append({"SKU_ID": sku, "Replaces_SKU": row["Replaces_SKU"], "Year": int(y0),
                           "Successor_price": round(a_[a_["Year"] == y0]["Unit_Price_USD"].median(), 2), "Predecessor_price": round(pre, 2)})
    ratios = pd.DataFrame(ratios)
    ratios["Ratio"] = (ratios["Successor_price"] / ratios["Predecessor_price"]).round(3)
    ratios.to_csv(os.path.join(out, "launch_price_ratio.csv"), index=False)
    LAUNCH_RATIO = float(ratios["Ratio"].median())
    print("launch price = predecessor price x %.3f (median of %d past replacements)" % (LAUNCH_RATIO, len(ratios)))
    for sku in f["SKU_ID"].unique():
        if sku not in last_price.index and sku in smi.index and isinstance(smi.at[sku, "Replaces_SKU"], str):
            last_price[sku] = round(last_price.get(smi.at[sku, "Replaces_SKU"], np.nan) * LAUNCH_RATIO, 2)
    yr = f["Date"].str[:4]
    mult = np.where(yr == "2026", 1.0, np.where(yr == "2027", 1 + PRICE_RISE["2027"],
                                                  (1 + PRICE_RISE["2027"]) * (1 + PRICE_RISE["2028"])))
    f["Unit_Price_USD"] = (f["SKU_ID"].map(last_price) * mult).round(2)
    for q in ("p10", "p50", "p90"):
        f["Revenue_%s" % q.upper()] = (f[q] * f["Unit_Price_USD"]).round(2)
    f["Powertrain"] = f["SKU_ID"].map(smi["Powertrain_Application"])
    f.to_csv(os.path.join(out, "forecast_final.csv"), index=False)

    sub = f[["Date", "SKU_ID", "Region"]].copy()
    sub["Units_Sold_Forecast"] = f["p50"].astype(int)
    assert len(sub) == len(test) and sub["Units_Sold_Forecast"].notna().all() and (sub["Units_Sold_Forecast"] >= 0).all()
    assert not sub.duplicated(["Date", "SKU_ID", "Region"]).any()
    sub.to_csv(os.path.join(out, "submission.csv"), index=False)

    # procurement plan: P90 units and value by family x quarter
    f["Quarter"] = pd.PeriodIndex(f["Date"], freq="M").asfreq("Q").astype(str)
    pp = f.groupby(["Product_Family", "Quarter"]).agg(P50_units=("p50", "sum"), P90_units=("p90", "sum"),
                                                       P90_value_USD=("Revenue_P90", "sum")).reset_index()
    pp["Safety_units"] = pp["P90_units"] - pp["P50_units"]
    pp.to_csv(os.path.join(out, "procurement_plan.csv"), index=False)
    print(f["rule"].str.split(";").explode().str.replace(r"\(.*", "", regex=True).value_counts().to_string())
    print("submission rows %d, total P50 units %d" % (len(sub), sub["Units_Sold_Forecast"].sum()))


if __name__ == "__main__":
    main()
