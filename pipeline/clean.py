"""Step 1 - Cleaning. Produces one clean row per Date-SKU-Region plus a data-quality log.

Usage:  python pipeline/clean.py --raw <student_data dir> --out <outputs dir>
"""
import argparse
import difflib
import json
import os
import re

import numpy as np
import pandas as pd

from normalize import (norm_channel, norm_customer, norm_date, norm_region,
                       norm_sku, norm_text)

ISSUES = []  # (file, issue_type, rows_affected, action)


def log(file, issue, n, action):
    n = int(n)
    if n:
        ISSUES.append({"file": file, "issue_type": issue, "rows_affected": n, "action": action})


def read(raw, name):
    return pd.read_csv(os.path.join(raw, name + ".csv"), dtype=str, keep_default_na=False)


# ---------------------------------------------------------------- reference files
def clean_sku_master(raw):
    sm = read(raw, "sku_master")
    for c in sm.columns:
        sm[c] = sm[c].map(norm_text)
    sm["SKU_ID"] = sm["SKU_ID"].map(norm_sku)
    for c in ("Launch_Date", "EOL_Date"):
        sm[c] = sm[c].map(lambda v: norm_date(v) if v else None)
    sm["Replaces_SKU"] = sm["Replaces_SKU"].map(lambda v: norm_sku(v) if v else None)
    return sm


def clean_macro(raw):
    m = read(raw, "macro_indicators")
    n0 = len(m)
    m["Date"] = m["Date"].map(norm_date)
    cols = [c for c in m.columns if c not in ("Date", "Year", "Month")]
    for c in cols:
        m[c] = pd.to_numeric(m[c].str.strip().replace("", np.nan), errors="coerce")
    # duplicate months -> average
    dup = m["Date"].duplicated(keep=False).sum()
    m = m.groupby("Date", as_index=False)[cols].mean()
    log("macro_indicators", "Duplicate month", dup, "Averaged the duplicate rows into one")
    # unit error: Auto production stored as fraction instead of percent
    ap = "Auto_Production_YoY_Pct"
    frac = (m[ap].abs() < 0.1) & (m[ap] != 0)
    m.loc[frac, ap] = m.loc[frac, ap] * 100
    log("macro_indicators", "Unit error (fraction instead of percent)", frac.sum(), "Multiplied by 100")
    # decimal shift: value ~10x off from neighbours (e.g. PMI 4.79 -> 47.9)
    for c in cols:
        med = m[c].rolling(5, center=True, min_periods=3).median()
        r = m[c] / med
        bad = (r < 0.2) | (r > 5)
        m.loc[bad & (r < 0.2), c] = m.loc[bad & (r < 0.2), c] * 10
        m.loc[bad & (r > 5), c] = m.loc[bad & (r > 5), c] / 10
        log("macro_indicators", "Decimal shift in %s" % c, bad.sum(), "Rescaled by 10x to match neighbours")
    miss = int(m[cols].isna().sum().sum())
    m[cols] = m[cols].interpolate(limit_direction="both")
    log("macro_indicators", "Missing value", miss, "Linear interpolation between neighbouring months")
    m["Year"] = m["Date"].str[:4].astype(int)
    m["Month"] = m["Date"].str[5:7].astype(int)
    assert len(m) == 113 or n0 >= 113
    return m[["Date", "Year", "Month"] + cols]


def clean_stockouts(raw):
    s = read(raw, "inventory_stockouts")
    s["Date"] = s["Date"].map(norm_date)
    s["SKU_ID"] = s["SKU_ID"].map(norm_sku)
    s["Region"] = s["Region"].map(norm_region)
    num = ["Requested_Units", "Carried_In_Units", "Shipped_Units", "Backordered_Units",
           "Lost_Units", "Fill_Rate_Pct", "Stockout_Days"]
    for c in num:
        s[c] = pd.to_numeric(s[c], errors="coerce")
    fr = (100 * s.Shipped_Units / (s.Requested_Units + s.Carried_In_Units)).round(1)
    bad = (fr - s.Fill_Rate_Pct).abs() > 0.15
    log("inventory_stockouts", "Fill_Rate_Pct does not reconcile with units", bad.sum(),
        "Recomputed Fill_Rate_Pct from units; units are trusted")
    s["Fill_Rate_Pct"] = fr
    return s


def clean_events(raw):
    e = read(raw, "events_calendar")
    e["Start_Month"] = e["Start_Date"].map(norm_date)
    e["End_Month"] = e["End_Date"].map(lambda v: norm_date(v) if v.strip() else None)
    return e


# ---------------------------------------------------------------- train
def build_customer_map(raw_names):
    norm = raw_names.map(norm_customer)
    counts = norm.value_counts()
    canon = list(counts[counts > 1000].index)
    squash = {c.replace(" ", "").lower(): c for c in canon}
    out = {}
    for v in counts.index:
        k = v.replace(" ", "").lower()
        if k in squash:
            out[v] = squash[k]
        else:
            hit = difflib.get_close_matches(k, list(squash), n=1, cutoff=0.8)
            out[v] = squash[hit[0]] if hit else v
    return norm.map(out), canon


def clean_train(raw, sm, stock):
    d = read(raw, "train")
    n_raw = len(d)

    # labels -------------------------------------------------------------
    for col, fn, issue in [("Region", norm_region, "Inconsistent region labels"),
                           ("Sales_Channel", norm_channel, "Inconsistent channel labels")]:
        new = d[col].map(fn)
        log("train", issue, ((new != d[col]) & new.notna()).sum(), "Mapped to canonical label")
        d[col] = new
    sku = d["SKU_ID"].map(norm_sku)
    log("train", "Malformed SKU_ID (case, spaces, separators, missing zero-padding)",
        (sku != d["SKU_ID"]).sum(), "Rebuilt as FAM-NNN")
    d["SKU_ID"] = sku
    cust, canon = build_customer_map(d["Customer_Name"])
    log("train", "Customer name variants (typos, case, spacing, 'Inc.')",
        (cust != d["Customer_Name"]).sum(), "Fuzzy-matched to %d canonical customers" % len(canon))
    d["Customer_Name"] = cust

    # dates --------------------------------------------------------------
    date = d["Date"].map(norm_date)
    log("train", "Non-standard date format", (date != d["Date"]).sum(), "Parsed to YYYY-MM")
    future = date > "2026-10"
    fixed = d["Year"].str.strip() + "-" + date.str[5:7]
    log("train", "Impossible year in Date (e.g. 2062 for 2026)", future.sum(),
        "Replaced year with the Year column (Load_Timestamp agrees)")
    date = date.where(~future, fixed)
    ym = d["Year"].str.strip() + "-" + d["Month"].str.strip().str.zfill(2)
    log("train", "Year/Month columns disagree with Date", (ym != date).sum(),
        "Date is authoritative; Year/Month rebuilt from Date")
    d["Date"] = date
    d["Year"] = date.str[:4].astype(int)
    d["Month"] = date.str[5:7].astype(int)

    # duplicates -----------------------------------------------------------
    d = d.sort_values("Load_Timestamp")
    dup = d["Record_ID"].duplicated(keep="last")
    log("train", "Record loaded twice (duplicate Record_ID)", dup.sum(),
        "Kept the row with the latest Load_Timestamp")
    d = d[~dup].copy()

    # master data fill -------------------------------------------------------
    msm = sm.set_index("SKU_ID")
    for col in ("Product_Family", "SKU_Description", "Business_Unit"):
        blank = d[col].str.strip() == ""
        mism = (~blank) & (d[col].map(norm_text) != d["SKU_ID"].map(msm[col]))
        log("train", "Blank %s" % col, blank.sum(), "Filled from sku_master")
        log("train", "%s contradicts sku_master" % col, mism.sum(), "sku_master is trusted")
        d[col] = d["SKU_ID"].map(msm[col])

    # numbers ---------------------------------------------------------------
    u_raw = d["Units_Sold"].str.strip()
    comma = u_raw.str.contains(",")
    d["u"] = pd.to_numeric(u_raw.str.replace(",", ""), errors="coerce")
    d["p"] = pd.to_numeric(d["Unit_Price_USD"], errors="coerce")
    d["r"] = pd.to_numeric(d["Revenue_USD"].str.strip().replace("", np.nan), errors="coerce")
    d["dq_flags"] = ""

    def flag(mask, name):
        d.loc[mask, "dq_flags"] = d.loc[mask, "dq_flags"] + name + ";"

    neg = d["u"] < 0
    log("train", "Negative units and revenue (sign error)", neg.sum(), "Took absolute value")
    flag(neg, "sign_error")
    d.loc[neg, "u"] = -d.loc[neg, "u"]
    d.loc[d["r"] < 0, "r"] = -d.loc[d["r"] < 0, "r"]

    # expected price: modal price per SKU-year, x1.06 during the 2022-H2 surcharge
    sur = (d["Date"] >= "2022-07") & (d["Date"] <= "2022-12")   # EV-027: 6% surcharge
    pos = d[(d["p"] > 0) & ~sur]
    base = pos.groupby(["SKU_ID", "Year"])["p"].agg(lambda s: s.round(2).mode().iloc[0])
    d["p_exp"] = pd.Series(list(zip(d["SKU_ID"], d["Year"])), index=d.index).map(base)
    d.loc[sur, "p_exp"] = (d.loc[sur, "p_exp"] * 1.06).round(2)
    # fallback for SKU-years with no clean non-surcharge price: median positive price, then SKU median
    fb1 = d[d["p"] > 0].groupby(["SKU_ID", "Year"])["p"].median()
    fb2 = d[d["p"] > 0].groupby("SKU_ID")["p"].median()
    miss = d["p_exp"].isna()
    d.loc[miss, "p_exp"] = pd.Series(list(zip(d.loc[miss, "SKU_ID"], d.loc[miss, "Year"])), index=d.index[miss]).map(fb1)
    miss = d["p_exp"].isna()
    d.loc[miss, "p_exp"] = d.loc[miss, "SKU_ID"].map(fb2)
    ratio = d["p"] / d["p_exp"]

    p100 = (ratio - 100).abs() < 8
    p10 = (ratio - 10).abs() < 0.8
    eur = (d["Region"] == "Europe") & (ratio > 0.8) & (ratio < 0.92) & (d["Year"] == 2022)
    p0 = (d["p"] == 0) & (d["u"] > 0)
    other = ~(p100 | p10 | eur | p0) & (d["p"] > 0) & ((ratio - 1).abs() > 0.02)
    log("train", "Price x100 (cents recorded as dollars)", p100.sum(), "Replaced with list price")
    log("train", "Price x10 (decimal shift)", p10.sum(), "Replaced with list price")
    log("train", "Europe price recorded in EUR not USD (2022-Q1)", eur.sum(), "Replaced with USD list price")
    log("train", "Zero price on a row with units", p0.sum(), "Replaced with list price")
    log("train", "Other price deviation >2%", other.sum(), "Replaced with list price")
    for m_, n_ in [(p100, "price_x100"), (p10, "price_x10"), (eur, "price_eur"), (p0, "price_zero"), (other, "price_other")]:
        flag(m_, n_)
    fix = p100 | p10 | eur | p0 | other
    d.loc[fix, "p"] = d.loc[fix, "p_exp"]
    d.loc[d["u"] == 0, "p"] = d.loc[d["u"] == 0, "p_exp"]  # list price for no-order months

    # units vs revenue -----------------------------------------------------
    implied = d["r"] / d["p"]
    k = d["u"] / implied
    u100 = ((k - 100).abs() < 3) | comma & ((k - 100).abs() < 3)
    u10 = (k - 10).abs() < 0.5
    rev10 = (k - 0.1).abs() < 0.005
    log("train", "Units x100 (e.g. '9,600' for 96)", u100.sum(), "Recovered units from revenue / price")
    log("train", "Units x10", u10.sum(), "Recovered units from revenue / price")
    log("train", "Revenue x10 (units and price agree)", rev10.sum(), "Recomputed revenue = units x price")
    flag(u100, "units_x100"); flag(u10, "units_x10"); flag(rev10, "revenue_x10")
    d.loc[u100 | u10, "u"] = implied[u100 | u10].round()
    miss_u = d["u"].isna()
    rec = miss_u & implied.notna()
    log("train", "Missing units recoverable from revenue", rec.sum(), "Units = revenue / price")
    d.loc[rec, "u"] = implied[rec].round()
    flag(rec, "units_from_revenue")
    still = d["u"].isna()
    log("train", "Missing units, no revenue", still.sum(), "Left missing (treated like a missing month, not zero)")
    flag(still, "units_missing")
    rev_bad = (d["r"] - d["u"] * d["p"]).abs() > 1
    log("train", "Revenue does not reconcile with units x price", rev_bad.sum(), "Recomputed revenue")
    d["r"] = (d["u"] * d["p"]).round(2)

    # region blanks ---------------------------------------------------------
    blank = d["Region"].isna()
    one = d[~blank].groupby(["SKU_ID", "Customer_Name"])["Region"].agg(lambda s: s.unique())
    filled = 0
    have = set(zip(d.loc[~blank, "Date"], d.loc[~blank, "SKU_ID"], d.loc[~blank, "Region"]))
    regs_of = d[~blank].groupby("SKU_ID")["Region"].agg(lambda s: set(s))
    for i in d.index[blank]:
        cands = one.get((d.at[i, "SKU_ID"], d.at[i, "Customer_Name"]), [])
        cands = [r for r in cands if (d.at[i, "Date"], d.at[i, "SKU_ID"], r) not in have]
        if len(cands) != 1:
            cands = [r for r in regs_of.get(d.at[i, "SKU_ID"], []) if (d.at[i, "Date"], d.at[i, "SKU_ID"], r) not in have]
        if len(cands) == 1:
            d.at[i, "Region"] = cands[0]
            have.add((d.at[i, "Date"], d.at[i, "SKU_ID"], cands[0]))
            filled += 1
    log("train", "Blank region", blank.sum(),
        "Inferred %d from SKU+customer and the region missing that month; rest dropped" % filled)
    d = d[d["Region"].notna()].copy()

    # one row per key -------------------------------------------------------
    kd = d.duplicated(["Date", "SKU_ID", "Region"], keep="last")
    log("train", "Same Date-SKU-Region after cleaning", kd.sum(), "Kept latest load")
    d = d[~kd]

    # lifecycle violations -------------------------------------------------
    eol = d["SKU_ID"].map(msm["EOL_Date"])
    launch = d["SKU_ID"].map(msm["Launch_Date"])
    after = eol.notna() & (d["Date"] > eol) & (d["u"] > 0)
    before = launch.notna() & (d["Date"] < launch) & (d["u"] > 0)
    log("train", "Sales after EOL_Date", after.sum(), "Flagged; master data vs transactions conflict")
    log("train", "Sales before Launch_Date", before.sum(), "Flagged; master data vs transactions conflict")
    flag(after, "after_eol"); flag(before, "before_launch")

    # stockouts -> unconstrained demand -------------------------------------
    st = stock.set_index(["Date", "SKU_ID", "Region"])
    key = list(zip(d["Date"], d["SKU_ID"], d["Region"]))
    d["stockout_listed"] = [k_ in st.index for k_ in key]
    d["requested"] = [st.at[k_, "Requested_Units"] if k_ in st.index else np.nan for k_ in key]
    d["lost"] = [st.at[k_, "Lost_Units"] if k_ in st.index else 0 for k_ in key]
    ship_mis = d["stockout_listed"] & (d["u"] != [st.at[k_, "Shipped_Units"] if k_ in st.index else -1 for k_ in key])
    log("inventory_stockouts", "Shipped_Units differs from train Units_Sold", ship_mis.sum(),
        "Train value kept for history; Requested_Units used as demand")
    # carried-in units shipped this month belong to last month's demand
    d["carried_in"] = [st.at[k_, "Carried_In_Units"] if k_ in st.index else 0 for k_ in key]
    bo = stock.assign(Next=pd.PeriodIndex(stock.Date, freq="M").__add__(1).astype(str))
    bo = bo.set_index(["Next", "SKU_ID", "Region"])["Backordered_Units"]
    prev_bo = pd.Series([bo.get(k_, 0) for k_ in key], index=d.index)
    d["demand"] = np.where(d["stockout_listed"], d["requested"],
                           np.clip(d["u"] - np.where(d["stockout_listed"], 0, prev_bo), 0, None))
    log("train", "Stockout months (listed) - shipments below demand", d["stockout_listed"].sum(),
        "Demand = Requested_Units")
    log("train", "Month after a stockout includes back-orders", ((prev_bo > 0) & ~d["stockout_listed"]).sum(),
        "Demand = shipped - back-ordered units from previous month")
    d.loc[d["u"].isna(), "demand"] = np.nan

    d = d.drop(columns=["Units_Sold", "Unit_Price_USD", "Revenue_USD"])
    d = d.rename(columns={"u": "Units_Sold", "p": "Unit_Price_USD", "r": "Revenue_USD",
                          "demand": "Units_Demand"})
    keep = ["Date", "Year", "Month", "Product_Family", "Business_Unit", "SKU_ID", "SKU_Description",
            "Customer_Name", "Sales_Channel", "Region", "Units_Sold", "Units_Demand", "Unit_Price_USD",
            "Revenue_USD", "stockout_listed", "lost", "dq_flags", "Record_ID"]
    out = d[keep].sort_values(["SKU_ID", "Region", "Date"]).reset_index(drop=True)
    return out, n_raw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    sm = clean_sku_master(a.raw)
    macro = clean_macro(a.raw)
    stock = clean_stockouts(a.raw)
    events = clean_events(a.raw)
    train, n_raw = clean_train(a.raw, sm, stock)
    train.to_csv(os.path.join(a.out, "clean_train.csv"), index=False)
    macro.to_csv(os.path.join(a.out, "clean_macro.csv"), index=False)
    stock.to_csv(os.path.join(a.out, "clean_stockouts.csv"), index=False)
    sm.to_csv(os.path.join(a.out, "clean_sku_master.csv"), index=False)
    events.to_csv(os.path.join(a.out, "clean_events.csv"), index=False)
    rep = pd.DataFrame(ISSUES)
    rep.to_csv(os.path.join(a.out, "data_quality_report.csv"), index=False)
    summary = {"train_rows_raw": n_raw, "train_rows_clean": len(train), "issues": ISSUES}
    with open(os.path.join(a.out, "data_quality_report.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(rep.to_string())
    print("train rows: raw %d -> clean %d" % (n_raw, len(train)))


if __name__ == "__main__":
    main()
