"""Step 3a - Demand drivers: which indicator leads which family (and is the lag stable?), EV shift.

Outputs:
  leadlag.csv          family x indicator x period: best correlation and lag (0-6 months)
  lag_stability.csv    rolling 36-month windows: best lag of each family's top driver over time
  ev_shift.csv         yearly demand by powertrain (ICE / EV / Universal) and EV share
  ev_sensitivity.csv   correlation of each powertrain's YoY growth with the EV adoption index
"""
import argparse
import os

import numpy as np
import pandas as pd

PERIODS = {"2021-01 to 2023-12": ("2021-01", "2023-12"), "2024-01 to 2026-10": ("2024-01", "2026-10"),
           "2021-01 to 2026-10": ("2021-01", "2026-10")}


def family_growth(panel):
    p = panel[panel["Region"] != "Middle East & Africa"]          # MEA opened 2022 -> would fake growth
    f = p.groupby(["Product_Family", "Date"])["Units_Model"].sum().unstack(0).sort_index()
    return np.log(f.rolling(3, min_periods=3).mean()).diff(12)


def best_lag(y, x, a, b):
    best = (0.0, 0)
    for L in range(0, 7):
        d = pd.concat([y, x.shift(L)], axis=1).dropna()
        d = d[(d.index >= a) & (d.index <= b)]
        if len(d) < 12:
            continue
        r = d.corr().iloc[0, 1]
        if abs(r) > abs(best[0]):
            best = (r, L)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    out = ap.parse_args().out
    panel = pd.read_csv(os.path.join(out, "model_panel.csv"))
    macro = pd.read_csv(os.path.join(out, "clean_macro.csv")).set_index("Date")
    sm = pd.read_csv(os.path.join(out, "clean_sku_master.csv")).set_index("SKU_ID")
    g = family_growth(panel)
    ind = [c for c in macro.columns if c not in ("Year", "Month")]
    yoy = macro[ind] - macro[ind].shift(12)

    rows = []
    for fam in g.columns:
        for c in ind:
            for name, (a, b) in PERIODS.items():
                r, L = best_lag(g[fam], yoy[c], a, b)
                rows.append({"Product_Family": fam, "Indicator": c, "Period": name, "Corr": round(r, 3), "Lag": L})
    ll = pd.DataFrame(rows)
    ll.to_csv(os.path.join(out, "leadlag.csv"), index=False)

    # rolling stability of each family's top driver (chosen on the full period)
    full = ll[ll["Period"] == "2021-01 to 2026-10"]
    top = full.loc[full.groupby("Product_Family")["Corr"].apply(lambda s: s.abs().idxmax())]
    ends = [str(p) for p in pd.period_range("2023-12", "2026-10", freq="3M")] + ["2026-10"]
    st = []
    for _, t in top.iterrows():
        for e in sorted(set(ends)):
            a = str(pd.Period(e, "M") - 35)
            r, L = best_lag(g[t.Product_Family], yoy[t.Indicator], a, e)
            st.append({"Product_Family": t.Product_Family, "Indicator": t.Indicator, "Window_End": e,
                       "Window_Start": a, "Corr": round(r, 3), "Lag": L})
    st = pd.DataFrame(st)
    st.to_csv(os.path.join(out, "lag_stability.csv"), index=False)

    # EV shift
    panel["Powertrain"] = panel["SKU_ID"].map(sm["Powertrain_Application"])
    ev = panel.groupby([panel["Date"].str[:4], "Powertrain"])["Units_Demand"].sum().unstack().fillna(0)
    ev["EV_share_pct"] = (100 * ev.get("EV", 0) / ev.sum(1)).round(2)
    ev.index.name = "Year"
    ev.round(0).to_csv(os.path.join(out, "ev_shift.csv"))
    pt = panel.groupby(["Date", "Powertrain"])["Units_Model"].sum().unstack().sort_index()
    pg = np.log(pt.rolling(3, min_periods=3).mean().replace(0, np.nan)).diff(12)
    sens = []
    for col in pg.columns:
        r, L = best_lag(pg[col], yoy["EV_Adoption_Index"], "2021-01", "2026-10")
        sens.append({"Powertrain": col, "Corr_with_EV_index_YoY": round(r, 3), "Lag": L})
    pd.DataFrame(sens).to_csv(os.path.join(out, "ev_sensitivity.csv"), index=False)

    p1 = ll[ll.Period == "2021-01 to 2023-12"].set_index(["Product_Family", "Indicator"])
    p2 = ll[ll.Period == "2024-01 to 2026-10"].set_index(["Product_Family", "Indicator"])
    print("Top driver per family, lag early -> late period:")
    for _, t in top.iterrows():
        k = (t.Product_Family, t.Indicator)
        print("  %-26s %-26s lag %d -> %d (corr %.2f -> %.2f)" % (k[0], k[1], p1.loc[k, "Lag"], p2.loc[k, "Lag"],
                                                                  p1.loc[k, "Corr"], p2.loc[k, "Corr"]))
    print(ev.to_string())
    print(pd.DataFrame(sens).to_string())


if __name__ == "__main__":
    main()
