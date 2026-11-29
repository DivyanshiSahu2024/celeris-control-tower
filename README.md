# Celeris Automobili Industrial – Demand Forecasting & Planning Control Tower

Solo project. Raw ERP extract -> cleaned data -> anomaly register + unconstrained demand -> global forecast with
P10/P50/P90 -> Streamlit dashboard. Everything the dashboard shows is read from pipeline outputs.

## Setup
    python -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt        # (dashboard only: app/requirements.txt)
    # unzip the provided student_data.zip so the CSVs are in data/raw/ (train.csv, test.csv, macro_indicators.csv, ...)

## Run
    python run_pipeline.py         # full pipeline, one command (~7 min, ~2 GB RAM; each stage runs in its own process)
    pytest -q                      # 50 tests: cleaning rules, anomaly logic, no-leakage, submission format, coherence, dashboard smoke test
    streamlit run app/app.py       # dashboard at http://localhost:8501

## Outputs
| File | Content |
|---|---|
| `outputs/submission.csv` | **Final submission** (Date, SKU_ID, Region, Units_Sold_Forecast) – 58,219 rows |
| `outputs/forecast_final.csv/.parquet` | Forecast with P10/P50/P90, revenue, notes (launch/overlap/shutdown) |
| `outputs/forecast_hierarchy.csv` | Total / family / region / channel / BU / family-region levels – add up exactly |
| `outputs/dq_report.csv/.json` | Machine-readable data-quality report (file, issue, rows, class, action, before/after) |
| `outputs/anomaly_register.csv` | Point- and event-level register: type, reason, action, error vs real event |
| `outputs/backtest_metrics.csv` | Rolling-origin backtest (WAPE/bias by model, origin, horizon, family, region, demand class) |
| `data/clean/` | Clean sales grid, unconstrained demand (`demand_adjusted.parquet`), macro, master, stockouts |

## Pipeline stages (src/)
1. `cleaning.py` – dates (7 formats, impossible years repaired via Load_Timestamp), labels, duplicates (latest load wins), unit/currency errors
   (cents, EUR, 10-packs, x10/x100 units), revenue reconciliation, missing vs zero, lifecycle, macro fixes. Logs every fix.
2. `anomalies.py` – stockout correction (listed rows + unlisted semiconductor-window rows), ordering-cycle detection, outliers, event attribution,
   error-vs-event decisions, model target + fit weights.
3. `baselines.py`, `features.py` – baselines (seasonal naive, level x SI, cycle-aware), leakage-free direct multi-horizon features.
4. `macro_analysis.py`, `model.py` – lead/lag and stability analysis; global LightGBM + blend; rolling-origin backtest (19-month horizon).
5. `uncertainty.py`, `final.py` – backtest-calibrated P10/P50/P90, launches via Replaces_SKU, EOL, Orion shutdown, hierarchy.

## Key methodological decisions
* **Errors are fixed, real events are modelled or excluded.** E.g. EUR-priced rows, 10-pack units, negative units, LatAm ERP blanks = errors;
  COVID, Nexon strike, Red Sea timing shift, 2022 early buying, MEA ramp = real events (neutralised in the fit target, kept in history).
* The Latin-America ERP migration (Mar-May 2023) shows as ~27% *blank units*, not a volume dip (checked against same months in adjacent years).
* Forecast target is **unconstrained demand**; stockouts file is incomplete, so unlisted Electrical Assemblies rows in the shortage window are estimated.
* Ordering cycles (monthly / every 2nd month / quarterly / 2-of-3) are the dominant structure: the cycle-aware baseline beats seasonal naive
  by 4.5 WAPE points; TSB (cycle-blind) fails on intermittent series.
* Backtest (origins 2023-03, 2024-03, 2025-03; 19 months): seasonal naive 36.3% WAPE, cycle-aware 31.8%, LightGBM 28.7%, **blend 28.5% (bias +0.5%)**.
* Intervals: out-of-sample P10-P90 coverage 81-82% (target 80%). Aggregates use empirical aggregate errors, not summed SKU quantiles.
* No price pull-forward assumed for the Jan-2027/Jan-2028 increases (history shows none without an announcement).
* Assumption: Orion Driveline NA retooling shutdown (Jul-Aug 2027) behaves like the Nexon strike (-78% orders).

## Dashboard
Shared filters (family, SKU, region, channel, customer). Required views: Executive overview, Data health, Demand explorer, Anomaly monitor,
Forecast & accuracy. Optional: Macro drivers heatmap, Stockouts & lost sales, Procurement plan from P90, Data download.
History and forecast share one continuous timeline with the forecast shaded and P10-P90 bands. Screenshots in `outputs/screenshots/`.

Live Dashboard : https://celeris-control-tower-by-missengineer.streamlit.app/
