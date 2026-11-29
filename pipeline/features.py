"""Feature builder for a direct multi-horizon global model.

A training example = (series, origin month T, horizon h): features use only data up to T
(plus macro / calendar / events / lifecycle for the target month, which are known in advance),
target = demand in month T + h.
"""
import numpy as np
import pandas as pd

START = pd.Period("2019-01", "M")
MACRO_LAGS = (1, 2, 3, 4, 6)


def tidx(date_str):
    return (pd.PeriodIndex(date_str, freq="M") - START).map(lambda x: x.n).values \
        if not isinstance(date_str, str) else (pd.Period(date_str, "M") - START).n


def month_label(i):
    return str(START + int(i))


class Panel:
    """Wide matrices (series x month) built once from model_panel.csv."""

    def __init__(self, panel, sku_master, macro, events, horizon_end):
        self.T_all = tidx(horizon_end) + 1
        p = panel.copy()
        p["t"] = tidx(p["Date"])
        keys = p[["SKU_ID", "Region"]].drop_duplicates().sort_values(["SKU_ID", "Region"])
        self.keys = list(map(tuple, keys.values))
        self.kpos = {k: i for i, k in enumerate(self.keys)}
        n = len(self.keys)
        si = np.array([self.kpos[k] for k in zip(p["SKU_ID"], p["Region"])])
        self.Y = np.full((n, self.T_all), np.nan)          # target (model demand)
        self.Yd = np.full((n, self.T_all), np.nan)         # raw unconstrained demand (evaluation)
        self.Y[si, p["t"].values] = p["Units_Model"].values
        self.Yd[si, p["t"].values] = p["Units_Demand"].values
        self.excl = np.zeros((n, self.T_all), dtype=bool)  # not usable as targets
        note = p["model_note"].fillna("")
        self.excl[si, p["t"].values] = note.str.contains("covid|nexon|erp_gap").values
        last = p.sort_values("t").groupby(["SKU_ID", "Region"]).last()
        attrs = last.reindex(pd.MultiIndex.from_tuples(self.keys))
        sm = sku_master.set_index("SKU_ID")
        self.attr = pd.DataFrame({
            "SKU_ID": [k[0] for k in self.keys], "Region": [k[1] for k in self.keys],
            "Product_Family": attrs["Product_Family"].values, "Sales_Channel": attrs["Sales_Channel"].values,
            "Customer_Name": attrs["Customer_Name"].values,
        })
        self.attr["Powertrain"] = self.attr["SKU_ID"].map(sm["Powertrain_Application"])
        self.attr["EOL_t"] = self.attr["SKU_ID"].map(sm["EOL_Date"]).map(
            lambda d: tidx(d) if isinstance(d, str) else np.nan)
        self.attr["Launch_t"] = self.attr["SKU_ID"].map(sm["Launch_Date"]).map(
            lambda d: tidx(d) if isinstance(d, str) else np.nan)
        first_t = p.groupby(["SKU_ID", "Region"])["t"].min().reindex(pd.MultiIndex.from_tuples(self.keys))
        self.attr["First_t"] = first_t.values
        cls = p.groupby(["SKU_ID", "Region"])["Intermittency_Class"].first() if "Intermittency_Class" in p else None
        self.attr["Intermittency_Class"] = cls.reindex(pd.MultiIndex.from_tuples(self.keys)).values if cls is not None else "n/a"
        for col in ("Product_Family", "Region", "Sales_Channel", "Powertrain", "Customer_Name"):
            self.attr[col + "_code"] = self.attr[col].astype("category").cat.codes
        # macro matrix (T_all x k), standardised
        m = macro.copy()
        m["t"] = tidx(m["Date"])
        cols = [c for c in m.columns if c not in ("Date", "Year", "Month", "t")]
        self.macro_cols = cols
        M = m.set_index("t").reindex(range(self.T_all))[cols].ffill().bfill().values
        self.M = (M - M.mean(0)) / (M.std(0) + 1e-9)
        self.ev_raw = m.set_index("t").reindex(range(self.T_all))["EV_Adoption_Index"].ffill().values
        self._events(events)

    def _events(self, ev):
        """Region x month holiday intensity, plus global flags."""
        regions = sorted(set(k[1] for k in self.keys))
        self.reg_list = regions
        H = np.zeros((len(regions), self.T_all))
        price = np.zeros(self.T_all)
        announce = np.zeros(self.T_all)
        for _, e in ev.iterrows():
            s, en = e["Start_Date"], e["End_Date"] if isinstance(e["End_Date"], str) and e["End_Date"].strip() else e["Start_Date"]
            if e["Event_Type"] == "Holiday" and e["Scope_Type"] == "Region":
                d0, d1 = pd.Timestamp(s), pd.Timestamp(en) + (pd.offsets.MonthEnd(0) if len(en) == 7 else pd.Timedelta(0))
                for day in pd.date_range(d0, d1):
                    t = (day.year - 2019) * 12 + day.month - 1
                    if 0 <= t < self.T_all and e["Scope_Value"] in regions:
                        H[regions.index(e["Scope_Value"]), t] += 1.0
            if e["Event_Type"] == "Price Change" and "Annual" in str(e["Description"]):
                t = tidx(s[:7])
                if t < self.T_all:
                    pct = float(str(e["Description"]).split("about ")[1].split("%")[0])
                    price[t] = pct
            if e["Event_Type"] == "Announcement":
                t = tidx(s[:7])
                announce[t] = 1
        self.H = H
        self.price = price
        self.announce = announce

    # ------------------------------------------------------------------
    def build(self, origins, horizons, series=None, with_target=True, keep=None):
        """Return feature DataFrame for all (series alive at origin) x origin x horizon.
        keep: optional function(chunk) -> boolean mask, applied per chunk to keep memory low."""
        rows = []
        n = len(self.keys)
        sel = np.arange(n) if series is None else np.asarray(series)
        reg_idx = np.array([self.reg_list.index(r) for r in self.attr["Region"]])
        for T in origins:
            hist = self.Y[:, :T + 1]
            alive = np.isfinite(hist[:, max(0, T - 2):T + 1]).any(1)
            s = sel[alive[sel]]
            if len(s) == 0:
                continue
            H = hist[s]
            last12 = H[:, max(0, T - 11):T + 1]
            prev12 = H[:, max(0, T - 23):max(0, T - 11)]
            with np.errstate(all="ignore"):
                lvl3 = np.nanmean(H[:, max(0, T - 2):T + 1], 1)
                lvl6 = np.nanmean(H[:, max(0, T - 5):T + 1], 1)
                lvl12 = np.nanmean(last12, 1)
                lvlp = np.nanmean(prev12, 1) if prev12.shape[1] else np.full(len(s), np.nan)
                nzr12 = np.nanmean(last12 > 0, 1)
                nzm12 = np.nanmedian(np.where(last12 > 0, last12, np.nan), 1)
                cv12 = np.nanstd(last12, 1) / (lvl12 + 1e-9)
            nzpos = np.where(np.nan_to_num(H) > 0, np.arange(H.shape[1]), -1).max(1)
            since_nz = np.where(nzpos >= 0, T - nzpos, 99)
            age = T - self.attr["First_t"].values[s]
            scale = np.where(np.isfinite(lvl12) & (lvl12 > 0), lvl12, np.where(np.isfinite(nzm12), nzm12 / 4, 1.0))
            for h in horizons:
                t = T + h
                if t >= self.T_all:
                    continue
                f = {}
                f["series"] = s
                f["origin"] = np.full(len(s), T)
                f["h"] = np.full(len(s), h)
                f["t"] = np.full(len(s), t)
                f["month"] = np.full(len(s), t % 12 + 1)
                f["scale"] = scale
                f["lvl3_r"] = lvl3 / scale
                f["lvl6_r"] = lvl6 / scale
                f["lvlp_r"] = lvlp / scale
                f["nzr12"] = nzr12
                f["nzm12_r"] = nzm12 / scale
                f["cv12"] = cv12
                f["since_nz"] = since_nz
                f["age"] = age
                # same calendar month, last available years
                k1 = int(np.ceil(h / 12.0))
                same = []
                for k in range(k1, k1 + 3):
                    j = t - 12 * k
                    same.append(H[:, j] if j >= 0 else np.full(len(s), np.nan))
                same = np.vstack(same)
                f["same1_r"] = same[0] / scale
                f["same2_r"] = same[1] / scale
                with np.errstate(all="ignore"):
                    f["same_mean_r"] = np.nanmean(same, 0) / scale
                    f["same_nzrate"] = np.nanmean(np.where(np.isfinite(same), same > 0, np.nan), 0)
                # same phase for 2- and 3-month cycles
                for p in (2, 3):
                    j = t - p * int(np.ceil(h / p))
                    f["phase%d_nz" % p] = (np.nan_to_num(H[:, j]) > 0).astype(float) if j >= 0 else np.nan
                    j2 = j - p
                    f["phase%d_nz2" % p] = (np.nan_to_num(H[:, j2]) > 0).astype(float) if j2 >= 0 else np.nan
                # categoricals
                for col in ("Product_Family", "Region", "Sales_Channel", "Powertrain", "Customer_Name"):
                    f[col + "_code"] = self.attr[col + "_code"].values[s]
                # macro at target month (lagged), relative to origin
                for ci, c in enumerate(self.macro_cols):
                    for L in MACRO_LAGS:
                        f["%s_L%d" % (c[:12], L)] = self.M[t - L, ci] - self.M[T, ci]
                    # YoY change at the target month: the signal found in the lead/lag analysis
                    for L in (1, 2, 3, 4, 6):
                        f["%s_yoyL%d" % (c[:12], L)] = np.full(len(s), self.M[t - L, ci] - self.M[t - L - 12, ci]
                                                               if t - L - 12 >= 0 else np.nan)
                f["ev_level_t"] = np.full(len(s), self.ev_raw[t])
                # events
                f["holiday_days"] = self.H[reg_idx[s], t]
                f["holiday_days_origin_m"] = self.H[reg_idx[s], t - 12] if t >= 12 else 0
                f["price_rise_t"] = np.full(len(s), self.price[t])
                f["price_rise_next"] = np.full(len(s), self.price[t + 1] if t + 1 < self.T_all else 0)
                f["announce_t"] = np.full(len(s), self.announce[t] + (self.announce[t - 1] if t else 0))
                # lifecycle
                eol = self.attr["EOL_t"].values[s]
                f["m_to_eol"] = np.where(np.isfinite(eol), eol - t, 99)
                lau = self.attr["Launch_t"].values[s]
                f["m_since_launch"] = np.where(np.isfinite(lau), t - lau, 999)
                if with_target:
                    f["y"] = self.Y[s, t]
                    f["y_eval"] = self.Yd[s, t]
                    f["excl"] = self.excl[s, t]
                chunk = pd.DataFrame(f)
                if keep is not None:
                    chunk = chunk[keep(chunk)]
                rows.append(chunk)
        return pd.concat(rows, ignore_index=True)


CAT_COLS = ["Product_Family_code", "Region_code", "Sales_Channel_code", "Powertrain_code", "Customer_Name_code"]
NON_FEATURES = {"series", "origin", "t", "y", "y_eval", "excl", "scale"}


def feature_cols(df):
    return [c for c in df.columns if c not in NON_FEATURES]
