"""Step 2 - Anomaly register + modelling target.

Separates data errors (already fixed in clean.py, logged here row by row) from real events
(kept in history, but excluded or corrected for model training).

Outputs:
  anomaly_register.csv   one row per flagged point or series-level change
  model_panel.csv        full monthly panel (every series x month, missing kept as NaN) with
                         Units_Model = demand used to train the model
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

ERP_GAP = ("2023-03", "2023-05")          # EV-033 LatAm ERP migration
COVID = ("2020-02", "2020-06")             # EV-009..013
SHORTAGE = ("2021-03", "2022-09")          # EV-019 Electrical Assemblies
NEXON = ("2023-10", "2023-11")             # EV-038 Nexon Motor Group | Europe
REDSEA = ("2024-01", "2024-03")            # EV-039 Export channel
PREBUY = ("2022-12", "2023-01")            # EV-030 announcement of 9% increase

ERROR_FLAGS = {
    "sign_error": ("Data error", "Negative units/revenue", "Absolute value"),
    "price_x100": ("Data error", "Price x100", "Replaced with list price"),
    "price_x10": ("Data error", "Price x10", "Replaced with list price"),
    "price_eur": ("Data error", "Price in EUR, not USD", "Replaced with USD list price"),
    "price_zero": ("Data error", "Zero price on a row with units", "Replaced with list price"),
    "units_x100": ("Data error", "Units x100", "Units = revenue / price"),
    "units_x10": ("Data error", "Units x10", "Units = revenue / price"),
    "revenue_x10": ("Data error", "Revenue x10", "Revenue = units x price"),
    "units_from_revenue": ("Data error", "Units missing", "Units = revenue / price"),
    "units_missing": ("Data error", "Units missing, no revenue", "Left missing, not zero"),
    "before_launch": ("Master data conflict", "Sale before Launch_Date", "Kept, flagged"),
    "after_eol": ("Master data conflict", "Sale after EOL_Date", "Kept, flagged"),
}


def between(s, a, b):
    return (s >= a) & (s <= b)


def build(out):
    c = pd.read_csv(os.path.join(out, "clean_train.csv"))
    reg = []

    def add(df, kind, typ, reason, action, expected=None):
        if len(df) == 0:
            return
        r = pd.DataFrame({
            "Date": df["Date"].values, "SKU_ID": df["SKU_ID"].values, "Region": df["Region"].values,
            "Customer_Name": df["Customer_Name"].values, "Product_Family": df["Product_Family"].values,
            "Units_Sold": df["Units_Sold"].values,
            "Expected_Units": np.round(expected, 1) if expected is not None else np.nan,
            "Category": kind, "Anomaly_Type": typ, "Reason": reason, "Action": action})
        reg.append(r)

    # --- row-level data errors (fixed in clean.py) ----------------------------
    flags = c["dq_flags"].fillna("")
    for f, (kind, typ, action) in ERROR_FLAGS.items():
        m = flags.str.contains(f + ";", regex=False)
        add(c[m], kind, typ, "Raw ERP value did not reconcile", action)

    # --- full panel: every series x month between first sale and 2026-10 -----------
    months = pd.period_range("2019-01", "2026-10", freq="M").astype(str)
    first = c.groupby(["SKU_ID", "Region"])["Date"].min()
    last = c.groupby(["SKU_ID", "Region"])["Date"].max()
    idx = []
    for (s, r), f0 in first.items():
        l0 = last[(s, r)]
        for m in months[(months >= f0) & (months <= l0)]:
            idx.append((s, r, m))
    panel = pd.DataFrame(idx, columns=["SKU_ID", "Region", "Date"])
    panel = panel.merge(c, on=["SKU_ID", "Region", "Date"], how="left")
    gap = panel["Record_ID"].isna()
    add(panel[gap].assign(Customer_Name="", Product_Family=""), "Data error", "Missing row",
        "No ERP row for the month inside the series' life", "Left missing, not zero (rule 3)")
    # attributes for missing rows
    for col in ("Customer_Name", "Product_Family", "Business_Unit", "Sales_Channel", "SKU_Description"):
        panel[col] = panel.groupby(["SKU_ID", "Region"])[col].transform(lambda s: s.ffill().bfill())
    panel["Year"] = panel["Date"].str[:4].astype(int)
    panel["Month"] = panel["Date"].str[5:7].astype(int)
    panel["stockout_listed"] = panel["stockout_listed"].fillna(False).astype(bool)
    panel = panel.sort_values(["SKU_ID", "Region", "Date"]).reset_index(drop=True)
    panel["Units_Model"] = panel["Units_Demand"]
    panel["model_note"] = ""

    g = panel.groupby(["SKU_ID", "Region"])["Units_Demand"]
    nz = panel["Units_Demand"].where(panel["Units_Demand"] > 0)
    panel["_nzmed"] = nz.groupby([panel["SKU_ID"], panel["Region"]]).transform(
        lambda s: s.rolling(13, center=True, min_periods=4).median())
    panel["_nzmed"] = panel.groupby(["SKU_ID", "Region"])["_nzmed"].transform(lambda s: s.ffill().bfill())

    # --- ERP migration gap (system event, not demand) ------------------------------
    erp = (panel["Region"] == "Latin America") & between(panel["Date"], *ERP_GAP) & panel["Units_Demand"].isna()
    add(panel[erp], "System event", "ERP migration gap (EV-033)",
        "Transactions not migrated; units blank", "Excluded from training; shown as gap", panel.loc[erp, "_nzmed"])
    panel.loc[erp, "model_note"] += "erp_gap;"

    # --- stockouts ----------------------------------------------------------------
    so = panel["stockout_listed"]
    add(panel[so], "Real event", "Stockout (listed)",
        "Shipments below requested units", "Demand = Requested_Units", panel.loc[so, "Units_Demand"])
    elec = (panel["Product_Family"] == "Electrical Assemblies") & between(panel["Date"], *SHORTAGE)
    dip = elec & ~so & (panel["Units_Demand"] > 0) & (panel["Units_Demand"] < 0.6 * panel["_nzmed"])
    add(panel[dip], "Real event", "Stockout (estimated, not in file)",
        "Inside chip-shortage window (EV-019), shipment < 60% of normal order size",
        "Demand estimated as normal order size", panel.loc[dip, "_nzmed"])
    panel.loc[dip, "Units_Model"] = panel.loc[dip, "_nzmed"]
    panel.loc[dip, "model_note"] += "stockout_est;"
    # check of the estimate rule against the stockouts that ARE listed: where would the same rule be right?
    sold = panel["Units_Sold"].where(panel["Units_Sold"] > 0)
    nzs = sold.groupby([panel["SKU_ID"], panel["Region"]]).transform(lambda s: s.rolling(13, center=True, min_periods=4).median())
    nzs = nzs.groupby([panel["SKU_ID"], panel["Region"]]).transform(lambda s: s.ffill().bfill())
    fire = (panel["Units_Sold"] > 0) & (panel["Units_Sold"] < 0.6 * nzs)
    chk = []
    for name, m in [("Electrical Assemblies, chip-shortage window", elec), ("Other families, chip-shortage window", ~elec & between(panel["Date"], *SHORTAGE)),
                    ("All families, outside the window", ~between(panel["Date"], *SHORTAGE))]:
        f_, s_ = fire & m, so & m
        chk.append({"Segment": name, "Rule_fires": int(f_.sum()), "Listed_stockouts": int(s_.sum()),
                    "Precision": round((f_ & s_).sum() / max(f_.sum(), 1), 3), "Recall": round((f_ & s_).sum() / max(s_.sum(), 1), 3),
                    "Stockout_base_rate": round(s_.sum() / max(m.sum(), 1), 3)})
    pd.DataFrame(chk).to_csv(os.path.join(out, "stockout_rule_check.csv"), index=False)
    print(pd.DataFrame(chk).to_string(index=False))

    # --- event windows ---------------------------------------------------------------
    nex = (panel["Customer_Name"] == "Nexon Motor Group") & (panel["Region"] == "Europe") & between(panel["Date"], *NEXON)
    add(panel[nex], "Real event", "Customer strike (EV-038)", "Labour strike at Nexon EU plants",
        "Excluded from training (one-off)", panel.loc[nex, "_nzmed"])
    panel.loc[nex, "Units_Model"] = np.nan
    panel.loc[nex, "model_note"] += "nexon_strike;"
    cov = between(panel["Date"], *COVID)
    panel.loc[cov, "model_note"] += "covid;"
    rs = (panel["Sales_Channel"] == "Export") & between(panel["Date"], *REDSEA)
    panel.loc[rs, "model_note"] += "red_sea;"
    pb = between(panel["Date"], *PREBUY)
    panel.loc[pb, "model_note"] += "prebuy;"
    tot = panel.groupby("Date")["Units_Demand"].sum()
    for d, typ, reason, act in [
            ("2022-12", "Pre-buy before price rise (EV-030)", "9% increase announced 15 Nov 2022", "Event feature; not repeated in forecast"),
            ("2023-01", "Post pre-buy dip", "Orders pulled into Dec 2022", "Event feature"),
            ("2020-04", "COVID-19 trough", "Lockdowns (EV-009..013)", "COVID feature; excluded as target"),
            ("2024-03", "Red Sea catch-up (EV-039)", "Export deliveries pushed from Jan-Feb", "Event feature")]:
        reg.append(pd.DataFrame([{"Date": d, "SKU_ID": "ALL", "Region": "ALL", "Customer_Name": "", "Product_Family": "ALL",
                                  "Units_Sold": tot.get(d, np.nan), "Expected_Units": np.nan, "Category": "Real event",
                                  "Anomaly_Type": typ, "Reason": reason, "Action": act}]))

    # --- one-off spikes (cycle-aware: compare with typical non-zero order) ---------------
    spike = (panel["Units_Demand"] > 3 * panel["_nzmed"]) & (panel["Units_Demand"] > 30) & ~so
    add(panel[spike], "Real event", "One-off order spike", "Order > 3x the series' typical non-zero order",
        "Capped at 3x typical order for training", panel.loc[spike, "_nzmed"])
    panel.loc[spike, "Units_Model"] = 3 * panel.loc[spike, "_nzmed"]
    panel.loc[spike, "model_note"] += "spike_capped;"

    # --- series-level: customer switches, level shifts --------------------------------------
    for (s, r), gg in c.sort_values("Date").groupby(["SKU_ID", "Region"]):
        sw = gg[gg["Customer_Name"].ne(gg["Customer_Name"].shift())].iloc[1:]
        for _, row in sw.iterrows():
            prev = gg[gg["Date"] < row["Date"]]["Customer_Name"].iloc[-1]
            before = gg[gg["Date"] < row["Date"]]["Units_Demand"].tail(12).mean()
            after = gg[gg["Date"] >= row["Date"]]["Units_Demand"].head(12).mean()
            reg.append(pd.DataFrame([{"Date": row["Date"], "SKU_ID": s, "Region": r, "Customer_Name": row["Customer_Name"],
                                      "Product_Family": row["Product_Family"], "Units_Sold": round(after, 1),
                                      "Expected_Units": round(before, 1), "Category": "Real event",
                                      "Anomaly_Type": "Customer switch",
                                      "Reason": "%s -> %s (avg/month %.0f -> %.0f)" % (prev, row["Customer_Name"], before, after),
                                      "Action": "Model uses level after the switch"}]))
    hel = (panel["Customer_Name"] == "Helios Auto Parts") & (panel["Region"] == "India") & (panel["Date"] == "2025-09")
    add(panel[hel], "Real event", "Structural break: capacity up (EV-052)", "Second Indian assembly line, permanent",
        "Level shift kept; recent level drives forecast", panel.loc[hel, "_nzmed"])

    # --- order-cycle changes ---------------------------------------------------------------
    def cyc(s):
        s = s.dropna()
        if len(s) < 12:
            return "short"
        v = (s > 0).astype(int).values
        if v.mean() > 0.95:
            return "monthly"
        for p, name in [(2, "every 2nd month"), (3, "quarterly / 2-of-3"), (12, "yearly gap")]:
            ph = [v[i::p].mean() for i in range(p)]
            if all(x < 0.15 or x > 0.85 for x in ph):
                return name
        return "irregular"
    early = panel[between(panel["Date"], "2022-11", "2024-10")].groupby(["SKU_ID", "Region"])["Units_Demand"].apply(cyc)
    late = panel[between(panel["Date"], "2024-11", "2026-10")].groupby(["SKU_ID", "Region"])["Units_Demand"].apply(cyc)
    both = pd.concat([early, late], axis=1, keys=["a", "b"]).dropna()
    ch = both[(both.a != both.b) & ~both.a.isin(["short", "irregular"]) & ~both.b.isin(["short", "irregular"])]
    for (s, r), row in ch.iterrows():
        reg.append(pd.DataFrame([{"Date": "2024-11", "SKU_ID": s, "Region": r, "Customer_Name": "", "Product_Family": "",
                                  "Units_Sold": np.nan, "Expected_Units": np.nan, "Category": "Real event",
                                  "Anomaly_Type": "Order-cycle change", "Reason": "%s -> %s" % (row.a, row.b),
                                  "Action": "Cycle features use the last 24 months"}]))
    panel = panel.merge(late.rename("Order_Cycle"), left_on=["SKU_ID", "Region"], right_index=True, how="left")

    # --- intermittency class (Syntetos-Boylan: ADI 1.32, CV^2 0.49), last 36 months --------------
    recent = panel[panel["Date"] >= "2023-11"]

    def sb_class(s):
        s = s.dropna()
        nz = s[s > 0]
        if len(nz) < 2:
            return pd.Series({"ADI": np.nan, "CV2": np.nan, "Intermittency_Class": "too sparse / new"})
        adi = len(s) / len(nz)
        cv2 = (nz.std() / nz.mean()) ** 2
        cls = ("smooth" if cv2 < 0.49 else "erratic") if adi < 1.32 else ("intermittent" if cv2 < 0.49 else "lumpy")
        return pd.Series({"ADI": round(adi, 3), "CV2": round(cv2, 3), "Intermittency_Class": cls})
    prof = recent.groupby(["SKU_ID", "Region"])["Units_Demand"].apply(sb_class).unstack()
    vol = recent.groupby(["SKU_ID", "Region"])["Units_Demand"].sum().rename("Units_last36m")
    prof = prof.join(vol).join(late.rename("Order_Cycle"))
    panel = panel.merge(prof[["Intermittency_Class"]], left_on=["SKU_ID", "Region"], right_index=True, how="left")
    panel["Intermittency_Class"] = panel["Intermittency_Class"].fillna("too sparse / new")

    # --- lost accounts: series / customers that stopped ordering without an EOL reason ----------------
    eol = pd.read_csv(os.path.join(out, "clean_sku_master.csv")).set_index("SKU_ID")["EOL_Date"]
    lastnz = panel[panel["Units_Demand"] > 0].groupby(["SKU_ID", "Region"])["Date"].max()
    lost_rows = []
    for (s, r), d in lastnz.items():
        e = eol.get(s)
        if d <= "2026-04" and not (isinstance(e, str) and e <= "2026-10"):
            cust = panel[(panel["SKU_ID"] == s) & (panel["Region"] == r)]["Customer_Name"].iloc[-1]
            lost_rows.append({"SKU_ID": s, "Region": r, "Customer_Name": cust, "Last_Order": d})
    cust_l12 = panel[panel["Date"] >= "2025-11"].groupby("Customer_Name")["Units_Demand"].sum()
    lost_cust = [k for k, v in cust_l12.items() if v == 0]
    prof["Lost_Account"] = [any(x["SKU_ID"] == s and x["Region"] == r for x in lost_rows) for s, r in prof.index]
    for x in lost_rows:
        reg.append(pd.DataFrame([{"Date": x["Last_Order"], "SKU_ID": x["SKU_ID"], "Region": x["Region"],
                                  "Customer_Name": x["Customer_Name"], "Product_Family": "", "Units_Sold": 0,
                                  "Expected_Units": np.nan, "Category": "Real event", "Anomaly_Type": "Lost account",
                                  "Reason": "No order for 6+ months and SKU not at EOL", "Action": "Forecast decays to zero"}]))
    eol_ended = sum(1 for (s, r), d in lastnz.items() if d <= "2026-04")
    reg.append(pd.DataFrame([{"Date": "2026-10", "SKU_ID": "ALL", "Region": "ALL", "Customer_Name": "", "Product_Family": "ALL",
                              "Units_Sold": len(lost_rows), "Expected_Units": np.nan, "Category": "Real event",
                              "Anomaly_Type": "Lost-account check",
                              "Reason": "%d series stopped ordering before May 2026: %d explained by EOL, %d unexplained; "
                                        "%d of %d customers with zero demand in the last 12 months"
                                        % (eol_ended, eol_ended - len(lost_rows), len(lost_rows), len(lost_cust), len(cust_l12)),
                              "Action": "EOL series forecast as zero (rule 5); no customer churn adjustment needed"}]))
    with open(os.path.join(out, "lost_accounts.json"), "w") as f:
        json.dump({"series_stopped_before_2026_05": eol_ended, "unexplained_lost_series": lost_rows,
                   "customers_zero_last_12m": lost_cust}, f, indent=1)

    # --- new region: Middle East & Africa ----------------------------------------------------------
    mea = c[c["Region"] == "Middle East & Africa"]
    if len(mea):
        first = mea["Date"].min()
        reg.append(pd.DataFrame([{"Date": first, "SKU_ID": "ALL", "Region": "Middle East & Africa", "Customer_Name": "",
                                  "Product_Family": "ALL", "Units_Sold": mea[mea["Date"] == first]["Units_Demand"].sum(),
                                  "Expected_Units": np.nan, "Category": "Real event",
                                  "Anomaly_Type": "Structural break: new region opened",
                                  "Reason": "Middle East & Africa has no sales before %s; %d series start then" % (
                                      first, mea.groupby(["SKU_ID"]).ngroups),
                                  "Action": "No pre-launch history (not zeros); MEA excluded from family growth fits"}]))
    # --- holidays: measured dip of each regional holiday in the events calendar -----------------------
    ev = pd.read_csv(os.path.join(out, "clean_events.csv"), keep_default_na=False)
    rt = c.groupby(["Region", "Date"])["Units_Demand"].sum()
    for e in ev[(ev["Event_Type"] == "Holiday") & (ev["Scope_Type"] == "Region")].itertuples():
        m0 = e.Start_Month
        if not isinstance(m0, str) or m0 > "2026-10" or e.Scope_Value not in rt.index.get_level_values(0):
            continue
        yr = rt[e.Scope_Value]
        yr = yr[yr.index.str[:4] == m0[:4]]
        if m0 not in yr.index or len(yr) < 6:
            continue
        idx_ = yr[m0] / yr.mean()
        reg.append(pd.DataFrame([{"Date": m0, "SKU_ID": "ALL", "Region": e.Scope_Value, "Customer_Name": "",
                                  "Product_Family": "ALL", "Units_Sold": round(yr[m0]), "Expected_Units": round(yr.mean()),
                                  "Category": "Real event", "Anomaly_Type": "Holiday dip (%s)" % e.Event_ID,
                                  "Reason": "%s: month at %.2fx the region's yearly average" % (e.Description[:60], idx_),
                                  "Action": "Holiday-days feature by region and month (moving holidays included)"}]))
    prof.reset_index().to_csv(os.path.join(out, "series_profile.csv"), index=False)

    reg = pd.concat(reg, ignore_index=True)
    fam = c.drop_duplicates("SKU_ID").set_index("SKU_ID")["Product_Family"]
    reg.loc[reg["Product_Family"].fillna("") == "", "Product_Family"] = reg["SKU_ID"].map(fam)
    reg.to_csv(os.path.join(out, "anomaly_register.csv"), index=False)
    panel.drop(columns=["_nzmed"]).to_csv(os.path.join(out, "model_panel.csv"), index=False)
    print(reg.groupby(["Category", "Anomaly_Type"]).size().to_string())
    print("panel rows", len(panel))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    build(ap.parse_args().out)
