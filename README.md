# Celeris Automobili — Demand Forecasting & Planning Control Tower

MKS AI/ML Hackathon, Phase 2 · individual submission · Prakash Kumar (`pk612004`)

> **Live demo (nothing to install):** https://mks-celeris-control-tower.vercel.app
> **Repository:** https://github.com/pk612004/mks-celeris-control-tower
>
> **Judges: 30-second start.** Open the live demo, or unzip and double-click `index.html` / `dashboard/control_tower.html`
> (or run `python open_dashboard.py`). It is one offline file built from the outputs already in `outputs/`; nothing needs to be installed or run first.
> Start with the **Take the 8-step tour** button. **⎙ Save as PDF** prints any page as an A4 sheet. `outputs/submission.csv` is the forecast file.

## Live demo and deployment

The dashboard is a single static HTML file (no server, no build), deployed on Vercel:
**https://mks-celeris-control-tower.vercel.app**

`index.html` in the repository root is the same file as `dashboard/control_tower.html`, so any static host serves it as is.
Vercel settings used: Application Preset **Other**, Build Command empty, Output Directory `.` (root), Install Command `echo skip`
(the Python pipeline is not run on the host; its outputs are already in the repository).
GitHub Pages (Settings → Pages → `main` / root) or Netlify work the same way.

To update the live demo after a new run: `python run_all.py`, copy `dashboard/control_tower.html` to `index.html`, commit and push.

One command turns the raw ERP extract into a cleaned history, an anomaly register, a 19-month
forecast with P10/P50/P90 ranges, `submission.csv`, and an offline dashboard.

## Problem understanding

Celeris plans procurement, production and inventory from a monthly forecast for every SKU in every region.
The planners' real question is therefore not "what is the error" but "how much should we buy, when, and what is at risk".
Three things make this hard, and the solution is built around them:

1. **The history lies in two ways.** It holds data errors (duplicates, unit and currency mistakes, broken labels) that
   must be fixed, and real events (COVID, the chip shortage, strikes, pre-buying, holidays, customer switches) that
   must be kept but explained. Mixing them up teaches the model the wrong thing.
2. **Shipments are not demand.** In stockout months customers asked for more than they got. The forecast window has no
   supply limits, so the model is trained on unconstrained demand.
3. **The future is known in part.** Macro indicators, price rises, events and SKU launches/EOLs are given for the
   forecast window; a good forecast uses them (leading indicators, lifecycle rules) instead of extrapolating history.

Success = low WAPE on unseen months (the challenge metric, weighted by volume, zeros included), low bias (so
procurement does not over- or under-buy), honest P10/P90 ranges for safety stock, and a dashboard that turns all of
it into decisions with money attached.

## Quick start

```bash
pip install -r requirements.txt          # pandas, numpy, scikit-learn, pytest
# put the 7 challenge CSVs in ./student_data (the hackathon data is not redistributed in this repository)
python run_all.py                        # full run incl. 19-month backtest (~9 min on 2 cores)
python run_all.py --fast                 # reuse the last backtest, refit and rebuild (~4 min)
python -m pytest tests -q                # 23 unit + business-rule tests (22 pass + 1 skipped before a full run)
open dashboard/control_tower.html        # any browser, works offline
```

Outputs land in `./outputs` (every file is written by the pipeline; nothing is typed by hand):

| File | What it is |
| --- | --- |
| `submission.csv` | Date, SKU_ID, Region, Units_Sold_Forecast — one row per test row |
| `forecast_final.csv` | P10/P50/P90 units, price, revenue and the business rule applied, per test row |
| `clean_train.csv` | One row per Date-SKU-Region, shipped units **and** unconstrained demand (rebuilt by `run_all.py`; not shipped, 45 MB) |
| `data_quality_report.csv/.json` | Every issue found, rows affected, action taken (machine-readable) |
| `anomaly_register.csv` | Every flagged point or series change: category (data error / real event / system event / master-data conflict), reason, action |
| `backtest_metrics.csv`, `backtest_predictions.csv` | 19-month rolling-origin backtest, WAPE and bias by model, family, region, horizon |
| `procurement_plan.csv` | P50 vs P90 units and value by family and quarter |
| `series_profile.csv`, `lost_accounts.json` | Demand-pattern class (ADI/CV²), order cycle, lost-account flag per series |
| `leadlag.csv`, `lag_stability.csv`, `ev_shift.csv`, `ev_sensitivity.csv` | Lead/lag by period, rolling lag stability, EV shift |
| `macro_drivers.csv`, `launch_ramp.csv`, `interval_table.csv`, `feature_importance.csv` | Model components, for transparency |
| `interval_calibration.json` | Coverage of the P10–P90 ranges in the backtest at 5 levels + the estimated error correlation |
| `launch_price_ratio.csv`, `stockout_rule_check.csv` | Evidence for two assumptions (launch price premium, where stockouts are estimated) |

## Pipeline

| Step | Script | What it does |
| --- | --- | --- |
| 1 Clean | `pipeline/clean.py` | Standardise dates (9 formats, a 2062 typo), regions (31→6), channels (17→4), SKU IDs, customer typos (184→12); de-duplicate re-loaded Record_IDs (latest Load_Timestamp wins); fill master data; fix sign errors, price ×100/×10, EUR prices, units ×100/×10, revenue ×10 by reconciling units × price = revenue; recover blank units from revenue; infer blank regions; clean macro (duplicate month, fraction-vs-percent, decimal shift, gaps). Stockouts → unconstrained demand (Requested_Units; back-orders removed from the next month). |
| 2 Anomalies | `pipeline/anomalies.py` | Builds the full monthly panel (missing rows stay missing, not zero) and the anomaly register. Separates **errors** (fixed) from **real events**: COVID, chip shortage (incl. stockouts missing from the file), Dec-2022 pre-buy, Nexon strike, Red Sea, Helios capacity step-up, the Middle East & Africa region opening (Jan 2022), customer switches, order-cycle changes, lost accounts, one-off spikes, and the LatAm ERP-migration gap (a system event, excluded from training). Classifies every series by demand pattern (Syntetos-Boylan ADI/CV²: smooth, intermittent, erratic, lumpy) → `series_profile.csv`. |
| 3a Drivers | `pipeline/drivers.py` | Which indicator leads which family and at what lag, per period (2021–23 vs 2024–26) and in rolling 36-month windows (lag stability); demand by powertrain and EV share; EV-index sensitivity. |
| 3b Model | `pipeline/model.py`, `features.py`, `macro_adjust.py` | Seasonal naive, cycle baseline and TSB (intermittent demand) + a global gradient-boosting model, 19-month rolling-origin backtest, final fit. |
| 4 Rules | `pipeline/forecast.py` | Zero after EOL / before launch, launch ramp for new SKUs via `Replaces_SKU`, Orion NA retooling (Jul–Aug 2027), integers, prices (+4.5% 2027, +4.0% 2028), revenue, procurement plan, submission. |
| 5 Dashboard | `pipeline/build_dashboard.py` | Writes `dashboard/control_tower.html` from the outputs. |

## Forecasting approach

* **Target:** unconstrained demand (rule 7), not shipments.
* **Baselines:** seasonal naive (same month last year); cycle baseline (order / no-order by majority of the same calendar month over 3 years × typical order size); **TSB** (Teunter-Syntetos-Babai, the standard intermittent-demand method: smoothed order probability × smoothed order size, α = β = 0.1).
* **Global model:** one `HistGradientBoostingRegressor` (median loss) for all ~3,000 SKU-region series, trained *directly* for horizons 1–19 from many forecast origins. Target = demand ÷ series scale, weighted by scale, so the loss equals the WAPE objective. Features: recent level, same-month history, order-cycle phase (2- and 3-month cycles), intermittency, family/region/channel/customer/powertrain, macro indicators at lags 1–6 (level change and YoY change), holiday days per region and month (Lunar New Year and Ramadan move), price-rise and announcement months, months to EOL, EV adoption.
* **Final P50** = 0.8 × GBM + 0.2 × cycle baseline, then family-month totals reconciled 50% towards a linear **macro growth model** (each family's YoY growth on its two leading indicators). Trees cannot extrapolate a macro upswing; the linear model can.
* **Lost accounts:** a series that ordered regularly (6+ orders) but not in the last 6 months, with no EOL, is forecast at zero: 16 series (304 test rows) at Oct 2026, listed in `lost_accounts.json`.
* **P10/P90:** conformal-style — empirical 10th/90th percentiles of actual ÷ P50 from the backtest, by horizon bucket and series class; a P10 below half a unit is 0 (forecasts are whole units).
* **Ranges of totals** (family, region, portfolio): series errors are slightly correlated. The correlation (ρ = 0.06) is estimated from the backtest so that family-month totals land inside P10–P90 80% of the time; the dashboard uses the same ρ for every filter.
* **Hierarchy:** family, region and total forecasts are sums of SKU-region forecasts, so they always add up.

## Backtest (rolling origin, 19-month horizon, every SKU-region-month incl. zeros)

| Model | WAPE origin 2023-10 | WAPE origin 2025-03 | WAPE overall | Bias overall |
| --- | --- | --- | --- | --- |
| Seasonal naive (baseline 1) | 37.8% | 36.8% | 37.3% | -2.7% |
| Cycle baseline (baseline 2) | 31.7% | 30.1% | 30.9% | -5.0% |
| TSB (intermittent-demand method) | 50.1% | 49.5% | 49.8% | -5.9% |
| Global GBM | 28.1% (bias −8.0%) | 28.6% (+2.8%) | 28.4% | -2.6% |
| **Final (GBM + cycle + macro reconciliation + rules)** | **28.5% (bias −2.4%)** | **28.4% (+2.1%)** | **28.5%** | **-0.1%** |

The final model is 24% more accurate than seasonal naive and its bias stays within ±2.5% in both folds.
By demand pattern (overall WAPE): smooth 27.4%, intermittent 30.3%, erratic 36.8%, lumpy 43.2%. TSB does badly
(102% on intermittent series) because it forecasts a flat average every month, while most gaps here follow a fixed
ordering cycle that the GBM's cycle features capture.

WAPE = Σ|actual − forecast| ÷ Σ actual (the challenge's metric). The final model predicts 93.3% of no-order months as zero (P50 < 0.5).

**Are the ranges honest?** (`interval_calibration.json`; target 80% inside P10–P90)

| Level | Inside P10–P90 |
| --- | --- |
| One SKU-region, one month | 82.7% |
| Family × region, one month | 75.6% |
| Family, one month | 79.3% |
| Region, one month | 90.8% |
| Whole portfolio, one month | 97.4% |

Out of sample: ranges calibrated on the 2023-10 fold and tested on 2025-03 had 10.9% of actuals below P10 and
6.0% above P90 (target 10% / 10%). ρ chosen on one fold and tested on the other gives 78–81% for family-month totals.
Portfolio totals are on the safe (wide) side; no single ρ fits every level exactly.

**What was tried to lower WAPE** (same two folds; average WAPE of the GBM alone, current = 28.35%):

| Variant | Avg WAPE | Kept? |
| --- | --- | --- |
| Learning rate 0.03, 800 trees | 28.28% | No — within noise, 2× slower |
| 127 leaves, min leaf 40 | 28.35% | No |
| Stronger regularisation (min leaf 200, L2 3) | 28.38% | No |
| Poisson loss (mean instead of median) | 28.75% | No — better on one fold, worse on the other |
| 3-model bag, 60% features each | worse on the first fold (28.23% vs 28.11%) | No |
| Blends with TSB / seasonal naive | +0.1 to +2 points | No |
| Macro reconciliation weight 0.3 → 0.5 | +0.2 points WAPE, worst-fold bias −4.9% → −2.4% | **Yes** — a planner buys on totals, so halving the bias is worth 0.2 points |

The variants land within ±0.1 point of each other, which suggests the remaining error is order-to-order noise
(lumpy and erratic series) rather than a missing model setting. Without network access LightGBM/XGBoost could not be tried.
No series was a lost account at either backtest origin (all 16 stopped after Mar 2025), so the lost-account rule
is not scored by the backtest; its evidence is 6–19 consecutive zero months after regular ordering. Breakdowns by family, region and horizon are in
`backtest_metrics.csv` and the dashboard.

## Key findings

* Errors vs events: 30+ error types fixed (see data health); real events modelled or excluded (anomaly register).
* Demand is 72% smooth series by volume, 25% intermittent; most gaps follow a fixed ordering cycle (every 2nd month, quarterly, yearly shutdown).
* Leading indicators: Hydraulic Systems follows ISM PMI by 3 months (corr 0.95), stable over time. Electrical, Powertrain and Precision parts follow New Vehicle Orders; their lag lengthened from 2 to 4–6 months between 2021–23 and 2024–26 (customers book earlier). Chassis' link to auto production broke down in 2026.
* EV shift: EV parts grew from 0% (2019) to 9.9% (2025) of units; ICE parts fell by a third; three ICE SKUs are replaced by EV/Universal SKUs in the forecast window.

## Dashboard (13 pages, one filter bar for product group, product, region, sales channel, customer + product search)

**The big picture (control tower, home):** turns the forecast into decisions, recomputed for every filter:
* an auto-written summary of the selection (growth, price vs volume, biggest mover, leading indicator and its lag drift, lost accounts, backtest error);
* money tiles: sales next 12 months ($1.54B), spare stock to fund (P90 − P50), sales lost to stockouts 2019–2026 ($93.2M), customers who stopped ordering ($9.4M a year), price-rise effect ($55.3M);
* a revenue bridge (last 12 → next 12 months: price, volume, new launches, EOL run-off, lost accounts);
* a "what to do next" list ranked by money at stake (e.g. hold each SKU's buffer once in a central hub instead of per region, which frees $76.5M for the same 90% cover; watch the leading indicator, win back lost accounts, run down EOL SKUs, cut the Orion retooling months), each linking to its evidence;
* a family health matrix (sparkline history → forecast, growth, EV share, leading indicator with lag then → now, confidence from backtest WAPE).

**Guided tour:** "Take the 8-step tour" walks through the key insights (button in the sidebar).

**Save as PDF:** the ⎙ button prints the current view (with its filters) as a clean A4 landscape page for people who will not open the HTML.

**Evidence cards:** "Can you trust the shaded range?" (forecast & how accurate), "Why we only guess missing stock-outs during the chip shortage" (out-of-stock losses), "Price of a new product" (new & retiring products).

**Plain language:** every title, note, label, table header and tour step is written for a non-specialist (e.g. "most likely amount" for P50, "likely range (8 in 10)" for P10–P90, "average error" for WAPE, "product" for SKU). Technical names stay in brackets where a specialist would look for them, and the anomaly register's codes are shown in everyday words.

**Look and motion:** the visual style of The Reimagination Lab: cream paper, Archivo Black headings with DM Sans text (both embedded, so it still works offline), ink outlines with hard offset shadows, dome-shaped cards and pastel tiles, with a dark navy theme on the toggle (remembered per browser). Charts animate in (lines draw, bars grow, heatmap cells pop), money tiles count up, the backtest-accuracy ring (100 − WAPE) fills, and an insight ticker scrolls pipeline facts. Hover stays at 60 fps. All animation is off when the OS asks for reduced motion. Every number is still computed from the pipeline outputs.

Pages (required view in brackets): Start here: The big picture (control tower), Sales at a glance (executive overview).
Past sales: Data cleaning (data health), Explore past sales (demand explorer: family → SKU → region → customer, seasonality, zero months, order pattern, lifecycle), Unusual months (anomaly monitor), Out-of-stock losses (stockouts & lost sales), Economy early signals (macro lead/lag by period, lag stability, EV shift).
Future sales: Forecast & how accurate (history + P10/P50/P90 on one timeline, backtest WAPE/bias by family, region, horizon), What if the economy changes? (indicator shocks), How much to buy (procurement plan from P90), New & retiring products (EOL and launches), Items needing attention (exception list), Download data.

## Assumptions and limits

* Stockouts missing from `inventory_stockouts.csv` are estimated only inside the chip-shortage window for Electrical Assemblies (shipment < 60% of normal order size). Checked against the stockouts that are listed (`stockout_rule_check.csv`): inside that window 67% of the months the rule flags are real stockouts; elsewhere only 4.6% are, so applying it more widely would turn ordinary small orders into fake stockouts.
* New-SKU prices = predecessor's price × 1.208, the median launch premium of the 6 past replacements in the data (`launch_price_ratio.csv`; range 0.99–1.84).
* Choosing the macro model's drivers on only the most recent 24 or 36 months (to follow the lag drift) was tested and raised its family-month error from 9.5% to 19–23% on the 2025-03 fold, so drivers are chosen on 2021–2026.
* The Orion retooling depth (×0.2) is taken from the measured Nexon strike (×0.21).
* Macro correlations include the 2020–21 COVID swing; they are leading signals, not causal effects.
* The live demo is a static page: the filters, what-if sliders and downloads all run in the browser on data embedded in the page.

## Repository layout

```
index.html                  dashboard (same as dashboard/control_tower.html), served by the live demo
run_all.py                  runs the whole pipeline
open_dashboard.py           opens the dashboard in the default browser
pipeline/                   clean, anomalies, drivers, features, model, macro_adjust, forecast, build_dashboard
pipeline/dashboard_template.html, pipeline/fonts/   dashboard template and embedded fonts (Archivo Black, DM Sans)
outputs/                    every result file, incl. submission.csv
tests/test_pipeline.py      unit and business-rule tests
requirements.txt
```

## Use of AI tools (transparency)

This submission was built with substantial help from an AI assistant (Claude by Anthropic): drafting and debugging
the Python pipeline, tests and dashboard code, and checking results. The data, every cleaning rule, modelling choice,
backtest result and assumption are documented in this README, the code comments and the output files, so each step can
be inspected and reproduced with `python run_all.py`. No external data was used.

## Environment

Tested with Python 3.13, pandas 3.0, scikit-learn 1.9, numpy 2.5 (code also parses as Python 3.8 syntax).
Full run with backtest ~9 min on 2 CPU cores; the model step peaks at about 4 GB of RAM (use a machine with 8 GB).
On a smaller machine nothing needs to be run: every output and the dashboard are already in the zip.
