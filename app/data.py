"""Data access + helpers for the dashboard. Everything is read from the pipeline outputs (data/clean, outputs)."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
OUT, CLEAN = ROOT / "outputs", ROOT / "data" / "clean"
FILTER_COLS = {"Product family": "Product_Family", "SKU": "SKU_ID", "Region": "Region", "Channel": "Sales_Channel", "Customer": "Customer_Name"}


def _month(s):
    return pd.to_datetime(s + "-01")


@st.cache_data(show_spinner=False)
def history():
    cols = ["SKU_ID", "Region", "Period", "Units_Sold_Clean", "Revenue_USD_Clean", "Customer_Name", "Sales_Channel", "is_missing_row",
            "is_missing_units", "Product_Family", "Business_Unit", "Size_Class", "Powertrain_Application", "Lifecycle_Status",
            "Requested_Units", "Backordered_Units", "Lost_Units", "Reason", "in_stockout_file", "units_unconstrained", "units_model",
            "train_weight", "event_id", "unc_method", "Revenue_unconstrained_USD"]
    d = pd.read_parquet(CLEAN / "demand_adjusted.parquet", columns=cols)
    d["month"] = _month(d.Period)
    return d


@st.cache_data(show_spinner=False)
def forecast():
    f = pd.read_parquet(OUT / "forecast_final.parquet")
    f["month"] = _month(f.Date)
    return f


@st.cache_data(show_spinner=False)
def register():
    r = pd.read_parquet(OUT / "anomaly_register.parquet")
    pts = r[r.level == "point"].copy()
    pts["month"] = _month(pts.Period)
    return pts, r[r.level == "event"].copy()


@st.cache_data(show_spinner=False)
def dq():
    with open(OUT / "dq_report.json") as fh:
        j = json.load(fh)
    return pd.DataFrame(j["issues"]), j["summary"]


@st.cache_data(show_spinner=False)
def backtest():
    return pd.read_csv(OUT / "backtest_metrics.csv")


@st.cache_data(show_spinner=False)
def aux():
    return dict(
        agg_q=pd.read_csv(OUT / "aggregate_error_quantiles.csv").set_index("level"),
        cycles=pd.read_csv(OUT / "ordering_cycles.csv"),
        inter=pd.read_csv(CLEAN / "series_intermittency.csv"),
        macro_full=pd.read_csv(OUT / "macro_leadlag_full.csv"),
        macro_best=pd.read_csv(OUT / "macro_leadlag_best.csv"),
        master=pd.read_parquet(CLEAN / "clean_master.parquet"),
        events=pd.read_csv(OUT / "event_impacts.csv"),
        loo=pd.read_csv(OUT / "interval_calibration_loo.csv"))


def apply_filters(df, sel):
    for col, vals in sel.items():
        if vals and col in df.columns:
            df = df[df[col].isin(vals)]
    return df


def monthly(h, col):
    return h.groupby("month")[col].sum(min_count=1)


def fc_monthly(f, agg_q, kind="units"):
    """Monthly forecast with P10/P90 for an arbitrary selection.
    Independent SKU-level errors add in quadrature; a common (market-wide) component, calibrated on the backtest's
    total-level error, does not diversify away."""
    pt, lo, hi = ("Units_Sold_Forecast", "units_p10", "units_p90") if kind == "units" else ("revenue_point", "revenue_p10", "revenue_p90")
    g = f.groupby("month")
    point = g[pt].sum()
    up_i = np.sqrt(((f[hi] - f[pt]) ** 2).groupby(f.month).sum())
    lo_i = np.sqrt(((f[pt] - f[lo]) ** 2).groupby(f.month).sum())
    cu, cl = agg_q.q90["total"] - 1, 1 - agg_q.q10["total"]
    up = np.sqrt(up_i ** 2 + (cu * point) ** 2)
    dn = np.sqrt(lo_i ** 2 + (cl * point) ** 2)
    return pd.DataFrame({"point": point, "p10": np.maximum(point - dn, 0), "p90": point + up})


def fmt(x, unit=""):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "-"
    for lim, s in ((1e9, "B"), (1e6, "M"), (1e3, "K")):
        if abs(x) >= lim:
            return f"{x / lim:.2f}{s}{unit}"
    return f"{x:,.0f}{unit}"
