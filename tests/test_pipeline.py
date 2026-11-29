"""Tests: label normalisers (unit) + business rules on the pipeline outputs (integration).

    python -m pytest tests -q
Integration tests run after `python run_all.py` has written ./outputs.
"""
import os
import sys

import numpy as np
import pandas as pd
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "pipeline"))
from normalize import norm_channel, norm_customer, norm_date, norm_region, norm_sku  # noqa: E402

OUT = os.path.join(ROOT, "outputs")
RAW = os.path.join(ROOT, "student_data")


@pytest.mark.parametrize("raw,exp", [("2023-01", "2023-01"), ("2023/01", "2023-01"), ("2022-03-01", "2022-03"),
                                     ("09/2026", "2026-09"), ("09-2020", "2020-09"), ("Mar-2023", "2023-03"),
                                     ("May 2025", "2025-05"), ("garbage", None)])
def test_dates(raw, exp):
    assert norm_date(raw) == exp


@pytest.mark.parametrize("raw,exp", [("HYD041", "HYD-041"), ("THM_042", "THM-042"), (" HYD-051", "HYD-051"),
                                     ("css-007", "CSS-007"), ("PMP-81", "PMP-081")])
def test_sku(raw, exp):
    assert norm_sku(raw) == exp


def test_labels():
    assert norm_region("APAC") == "Asia Pacific" and norm_region(" india ") == "India"
    assert norm_region("ME&A") == "Middle East & Africa" and norm_region("NA") == "North America"
    assert norm_channel("T1 Distributor") == "Tier-1 Distributor" and norm_channel("After-market") == "Aftermarket"
    assert norm_customer("Vantara  Auto Inc.") == "Vantara Auto"


needs_outputs = pytest.mark.skipif(not os.path.exists(os.path.join(OUT, "submission.csv")), reason="run run_all.py first")


@needs_outputs
def test_clean_one_row_per_key():
    path = os.path.join(OUT, "clean_train.csv")
    if not os.path.exists(path):
        pytest.skip("clean_train.csv is rebuilt by run_all.py (not shipped: 45 MB)")
    c = pd.read_csv(path)
    assert not c.duplicated(["Date", "SKU_ID", "Region"]).any()
    assert c["Region"].nunique() == 6 and c["Sales_Channel"].nunique() == 4
    assert c["Date"].max() <= "2026-10" and c["Date"].min() >= "2019-01"
    ok = c["Units_Sold"].notna()
    assert (c.loc[ok, "Units_Sold"] >= 0).all()
    assert np.allclose(c.loc[ok, "Revenue_USD"], (c.loc[ok, "Units_Sold"] * c.loc[ok, "Unit_Price_USD"]).round(2), atol=0.02)


@needs_outputs
def test_submission_format():
    s = pd.read_csv(os.path.join(OUT, "submission.csv"))
    assert list(s.columns) == ["Date", "SKU_ID", "Region", "Units_Sold_Forecast"]
    assert not s.duplicated(["Date", "SKU_ID", "Region"]).any()
    if os.path.exists(os.path.join(RAW, "test.csv")):      # the hackathon data is not shipped in the repo
        t = pd.read_csv(os.path.join(RAW, "test.csv"))
        assert len(s) == len(t)
        assert s.merge(t, on=["Date", "SKU_ID", "Region"]).shape[0] == len(t)
    assert s["Units_Sold_Forecast"].notna().all() and (s["Units_Sold_Forecast"] >= 0).all()
    assert pd.api.types.is_integer_dtype(s["Units_Sold_Forecast"])


@needs_outputs
def test_lifecycle_rules():
    f = pd.read_csv(os.path.join(OUT, "forecast_final.csv"))
    sm = pd.read_csv(os.path.join(OUT, "clean_sku_master.csv")).set_index("SKU_ID")
    eol = f["SKU_ID"].map(sm["EOL_Date"])
    lau = f["SKU_ID"].map(sm["Launch_Date"])
    assert (f.loc[eol.notna() & (f["Date"] > eol), "p90"] == 0).all()
    assert (f.loc[lau.notna() & (f["Date"] < lau), "p90"] == 0).all()
    assert ((f["p10"] <= f["p50"]) & (f["p50"] <= f["p90"])).all()


@needs_outputs
def test_hierarchy_adds_up():
    f = pd.read_csv(os.path.join(OUT, "forecast_final.csv"))
    fam = f.groupby("Product_Family")["p50"].sum().sum()
    reg = f.groupby("Region")["p50"].sum().sum()
    assert fam == reg == f["p50"].sum()


@needs_outputs
def test_intermittency_class_and_register():
    p = pd.read_csv(os.path.join(OUT, "series_profile.csv"))
    assert set(p["Intermittency_Class"]) <= {"smooth", "intermittent", "erratic", "lumpy", "too sparse / new"}
    ok = p["ADI"].notna()
    smooth = p[ok & (p["Intermittency_Class"] == "smooth")]
    assert ((smooth["ADI"] < 1.32) & (smooth["CV2"] < 0.49)).all()
    r = pd.read_csv(os.path.join(OUT, "anomaly_register.csv"))
    for t in ["Structural break: new region opened", "Lost-account check", "Customer switch", "Order-cycle change",
              "Stockout (listed)", "ERP migration gap (EV-033)", "Pre-buy before price rise (EV-030)"]:
        assert (r["Anomaly_Type"] == t).any(), t


@needs_outputs
def test_lost_accounts_forecast_zero():
    p = pd.read_csv(os.path.join(OUT, "series_profile.csv"))
    f = pd.read_csv(os.path.join(OUT, "forecast_final.csv"))
    lost = set(map(tuple, p[p["Lost_Account"]][["SKU_ID", "Region"]].values))
    m = [k in lost for k in zip(f["SKU_ID"], f["Region"])]
    assert sum(m) > 0 and (f.loc[m, "p90"] == 0).all()


@needs_outputs
def test_drivers_and_backtest_outputs():
    ll = pd.read_csv(os.path.join(OUT, "leadlag.csv"))
    assert ll["Lag"].between(0, 6).all() and ll["Period"].nunique() == 3
    st = pd.read_csv(os.path.join(OUT, "lag_stability.csv"))
    assert st["Product_Family"].nunique() == 7
    m = pd.read_csv(os.path.join(OUT, "backtest_metrics.csv"))
    assert {"seasonal_naive", "cycle_baseline", "tsb", "gbm_p50", "final_p50"} <= set(m["model"])
    assert {"Product_Family", "Region", "h", "Intermittency_Class"} <= set(m["dimension"])
    h = m[(m["dimension"] == "h") & (m["model"] == "final_p50")]
    assert sorted(h["value"].astype(int)) == list(range(1, 20))     # full 19-month horizon


def test_interval_calibration():
    """Backtest ranges are honest: series-level and family-month totals near 80% inside P10-P90."""
    import json
    c = json.load(open(os.path.join(OUT, "interval_calibration.json")))
    assert 0 <= c["rho"] <= 0.6
    assert 0.72 <= c["series_month"] <= 0.88 and 0.72 <= c["family_month"] <= 0.88
    for o in c["out_of_sample"].values():
        assert 0.65 <= o["family_month_coverage"] <= 0.95
    bt = pd.read_csv(os.path.join(OUT, "backtest_predictions.csv"))
    assert (bt.final_p10 <= bt.final_p50 + 1e-9).all() and (bt.final_p90 >= bt.final_p50 - 1e-9).all()
    assert not ((bt.final_p10 > 0) & (bt.final_p10 < 0.5)).any()      # whole units


def test_launch_price_and_stockout_rule_checks():
    lp = pd.read_csv(os.path.join(OUT, "launch_price_ratio.csv"))
    assert len(lp) >= 3 and (lp.Ratio > 0).all()
    f = pd.read_csv(os.path.join(OUT, "forecast_final.csv"))
    sm = pd.read_csv(os.path.join(OUT, "clean_sku_master.csv")).set_index("SKU_ID")
    new = [s for s in f.SKU_ID.unique() if s in sm.index and isinstance(sm.at[s, "Replaces_SKU"], str)
           and str(sm.at[s, "Launch_Date"]) > "2026-10"]
    ratio = lp.Ratio.median()
    for s in new:
        pred = sm.at[s, "Replaces_SKU"]
        a = f[(f.SKU_ID == s) & (f.Date.str[:4] == "2027")].Unit_Price_USD.iloc[0]
        b = f[(f.SKU_ID == pred) & (f.Date.str[:4] == "2027")].Unit_Price_USD
        if len(b):
            assert abs(a / b.iloc[0] - ratio) < 0.01
    sr = pd.read_csv(os.path.join(OUT, "stockout_rule_check.csv"))
    inside, outside = sr.iloc[0], sr.iloc[2]
    assert inside.Precision > outside.Precision          # the reason the rule is limited to the shortage window
