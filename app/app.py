"""Celeris Planning Control Tower - run with:  streamlit run app/app.py
Reads only pipeline outputs (data/clean, outputs). Training-data part = cleaned history 2019-01..2026-10;
Prediction part = forecast 2026-11..2028-05 with P10/P50/P90. Filters in the sidebar are shared by every view."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import (FILTER_COLS, apply_filters, aux, backtest, dq, fc_monthly, fmt, forecast, history, monthly, register)  # noqa: E402

st.set_page_config(page_title="Celeris Planning Control Tower", page_icon="📈", layout="wide")
HIST_C, FC_C, OBS_C = "#2a6f97", "#e07a1f", "#8d99ae"

H, F, A = history(), forecast(), aux()
PTS, EVT = register()
DQ, DQS = dq()
BT = backtest()
LAST_HIST, FC_START = H.month.max(), F.month.min()

VIEWS = ["1 · Executive overview  [both]", "2 · Data health  [training data]", "3 · Demand explorer  [training data]",
         "4 · Anomaly monitor  [training data]", "5 · Forecast & accuracy  [prediction]", "6 · Macro drivers  (optional)",
         "7 · Stockouts & lost sales  (optional)", "8 · Procurement plan from P90  (optional)", "9 · Data download  (optional)"]

# ------------------------------------------------------------------ sidebar (shared filters)
st.sidebar.title("Celeris Control Tower")
view = st.sidebar.radio("View", VIEWS, key="view")
st.sidebar.markdown("### Filters (shared by all views)")
sel, base = {}, H[list(FILTER_COLS.values())].drop_duplicates()
for label, col in FILTER_COLS.items():
    sel[col] = st.sidebar.multiselect(label, sorted(base[col].dropna().unique()), key=f"f_{col}")
    if sel[col]:
        base = base[base[col].isin(sel[col])]
h, f, pts = apply_filters(H, sel), apply_filters(F, sel), apply_filters(PTS, sel)
n_series = h[["SKU_ID", "Region"]].drop_duplicates().shape[0]
st.sidebar.caption(f"{n_series:,} SKU-region series selected · history {H.month.min():%b %Y} – {LAST_HIST:%b %Y} · "
                   f"forecast {FC_START:%b %Y} – {F.month.max():%b %Y}")


def chart(fig, height=None):
    if height:
        fig.update_layout(height=height)
    fig.update_layout(margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation="h", y=-0.15))
    st.plotly_chart(fig, width="stretch")


def timeline(h, f, metric="Units", show_obs=False, height=430, title=None):
    """History and forecast on ONE continuous timeline; forecast shaded and labelled, P10-P90 band."""
    hc, oc = ("units_unconstrained", "Units_Sold_Clean") if metric == "Units" else ("Revenue_unconstrained_USD", "Revenue_USD_Clean")
    hm, ho = monthly(h, hc), monthly(h, oc)
    fm = fc_monthly(f, A["agg_q"], "units" if metric == "Units" else "revenue")
    fig = go.Figure()
    if len(fm):
        fig.add_vrect(x0=fm.index.min() - pd.Timedelta(days=15), x1=fm.index.max() + pd.Timedelta(days=15), fillcolor=FC_C, opacity=0.08,
                      line_width=0, layer="below", annotation_text="FORECAST", annotation_position="top left", annotation_font_color=FC_C)
    fig.add_trace(go.Scatter(x=hm.index, y=hm.values, name="History (unconstrained demand)", line=dict(color=HIST_C, width=2)))
    if show_obs:
        fig.add_trace(go.Scatter(x=ho.index, y=ho.values, name="History (shipped)", line=dict(color=OBS_C, width=1, dash="dot")))
    if len(fm):
        fig.add_trace(go.Scatter(x=fm.index, y=fm.p90, mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=fm.index, y=fm.p10, mode="lines", fill="tonexty", fillcolor="rgba(224,122,31,0.22)", line=dict(width=0), name="P10–P90 range"))
        x = [hm.index[-1]] + list(fm.index) if len(hm) else list(fm.index)
        y = [hm.values[-1]] + list(fm.point.values) if len(hm) else list(fm.point.values)
        fig.add_trace(go.Scatter(x=x, y=y, mode="lines", name="Forecast (point)", line=dict(color=FC_C, width=2.5, dash="dash")))
    fig.update_layout(title=title or f"{metric} per month", yaxis_title=metric, hovermode="x unified")
    chart(fig, height)
    return hm, fm


def empty_guard(*dfs):
    if any(len(d) == 0 for d in dfs):
        st.warning("No rows match the current filters – clear or relax a filter in the sidebar.")
        return True
    return False


# ================================================================== 1 Executive overview
def v_exec():
    st.header("Executive overview")
    st.caption("History and forecast on one continuous timeline. History shows *unconstrained demand* (stockouts corrected); the forecast is unconstrained demand.")
    if empty_guard(h, f):
        return
    metric = st.radio("Metric", ["Units", "Revenue"], horizontal=True)
    show_obs = st.checkbox("Also show shipped units / revenue (before stockout correction)", value=False)
    hm, fm = timeline(h, f, metric, show_obs)
    hc = "units_unconstrained" if metric == "Units" else "Revenue_unconstrained_USD"
    l12 = monthly(h, hc).iloc[-12:].sum()
    n12, n19 = fm.point.iloc[:12].sum(), fm.point.sum()
    pre = "$" if metric == "Revenue" else ""
    c = st.columns(4)
    c[0].metric(f"Last 12 months ({metric.lower()})", pre + fmt(l12))
    c[1].metric(f"Next 12 months forecast", pre + fmt(n12), f"{(n12 / l12 - 1):+.1%} vs last 12m" if l12 else None)
    c[2].metric("HEADLINE: 19-month forecast", pre + fmt(n19))
    c[3].metric("19-month range (P10–P90, approx.)", f"{pre}{fmt(fm.p10.sum())} – {pre}{fmt(fm.p90.sum())}")
    st.markdown("#### Mix: last 12 months vs next 12 months")
    cols = st.columns(3)
    fcol = "Units_Sold_Forecast" if metric == "Units" else "revenue_point"
    last12 = h[h.month > LAST_HIST - pd.DateOffset(months=12)]
    next12 = f[f.month < FC_START + pd.DateOffset(months=12)]
    for col, (title, dim) in zip(cols, (("Product family", "Product_Family"), ("Region", "Region"), ("Channel", "Sales_Channel"))):
        a = last12.groupby(dim)[hc].sum().rename("Last 12 months")
        b = next12.groupby(dim)[fcol].sum().rename("Next 12 months (forecast)")
        m = pd.concat([a, b], axis=1).fillna(0).reset_index().melt(id_vars=dim, var_name="period", value_name="v")
        fig = px.bar(m, x="v", y=dim, color="period", barmode="group", orientation="h", title=title,
                     color_discrete_map={"Last 12 months": HIST_C, "Next 12 months (forecast)": FC_C})
        fig.update_layout(yaxis_title=None, xaxis_title=metric)
        with col:
            chart(fig, 360)


# ================================================================== 2 Data health
def v_health():
    st.header("Data health")
    st.caption("File-level quality report from the cleaning pipeline (not affected by the sidebar filters).")
    ba = DQS["before_after"]
    c = st.columns(4)
    c[0].metric("Raw train rows", f"{ba['rows'][0]:,}")
    c[1].metric("Clean rows (Date-SKU-Region)", f"{ba['rows'][1]:,}")
    c[2].metric("Issue types logged", len(DQ))
    c[3].metric("Row-level corrections", f"{int(DQ[DQ.classification != 'note'].rows_affected.sum()):,}")
    files = ["All"] + sorted(DQ.file.unique())
    ff = st.selectbox("File", files)
    d = DQ if ff == "All" else DQ[DQ.file == ff]
    st.markdown("#### Issues by type and file (rows affected)")
    fig = px.bar(d.sort_values("rows_affected"), x="rows_affected", y="issue_type", color="file", orientation="h",
                 hover_data=["classification", "action"], height=max(380, 26 * len(d)))
    fig.update_layout(yaxis_title=None, xaxis_title="Rows affected")
    chart(fig)
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Rows affected by file and class")
        piv = DQ.pivot_table(index="file", columns="classification", values="rows_affected", aggfunc="sum", fill_value=0)
        st.dataframe(piv, width="stretch")
    with c2:
        st.markdown("#### Before vs after cleaning")
        rows = [(k.replace("_", " "), v[0], v[1]) for k, v in ba.items()]
        st.dataframe(pd.DataFrame(rows, columns=["metric", "before", "after"]), width="stretch", hide_index=True)
    st.markdown("#### Issue log")
    st.dataframe(d[["file", "issue_type", "rows_affected", "classification", "action", "note"]].sort_values("rows_affected", ascending=False),
                 width="stretch", hide_index=True)


# ================================================================== 3 Demand explorer
def v_explorer():
    st.header("Demand explorer")
    if empty_guard(h):
        return
    last12 = h[h.month > LAST_HIST - pd.DateOffset(months=12)]
    st.markdown("#### Drill-down: family → SKU → region → customer (last 12 months, unconstrained units; click a slice to go deeper)")
    tree = last12.groupby(["Product_Family", "SKU_ID", "Region", "Customer_Name"], as_index=False).units_unconstrained.sum()
    tree = tree[tree.units_unconstrained > 0]
    if len(tree):
        fig = px.sunburst(tree, path=["Product_Family", "SKU_ID", "Region", "Customer_Name"], values="units_unconstrained", maxdepth=2,
                          color_discrete_sequence=px.colors.qualitative.Safe)
        chart(fig, 520)
    st.markdown("#### Selection over time")
    m = h.groupby("month")[["Units_Sold_Clean", "units_unconstrained", "units_model"]].sum(min_count=1)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=m.index, y=m.Units_Sold_Clean, name="Shipped", line=dict(color=OBS_C)))
    fig.add_trace(go.Scatter(x=m.index, y=m.units_unconstrained, name="Unconstrained demand", line=dict(color=HIST_C, width=2)))
    fig.add_trace(go.Scatter(x=m.index, y=m.units_model, name="Model target (events neutralised)", line=dict(color="#2a9d8f", dash="dot")))
    fig.update_layout(hovermode="x unified", yaxis_title="Units")
    chart(fig, 380)
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Seasonality (units by year × month)")
        hh = h.assign(year=h.month.dt.year, mon=h.month.dt.month)
        pv = hh.pivot_table(index="year", columns="mon", values="units_unconstrained", aggfunc="sum")
        st.plotly_chart(px.imshow(pv, aspect="auto", color_continuous_scale="Blues", labels=dict(x="Month", y="Year", color="Units")).update_layout(
            margin=dict(l=10, r=10, t=10, b=10), height=330), width="stretch")
        idx = (hh.groupby("mon").units_unconstrained.sum() / hh.groupby("mon").units_unconstrained.sum().mean())
        st.plotly_chart(px.bar(idx, labels=dict(value="Seasonal index (1 = average month)", mon="Month")).update_layout(
            showlegend=False, margin=dict(l=10, r=10, t=10, b=10), height=250), width="stretch")
    with c2:
        st.markdown("#### Zero months (zero = no order) vs missing rows")
        obs = h[h.Units_Sold_Clean.notna()]
        zs = obs.assign(mon=obs.month.dt.month).groupby("mon").Units_Sold_Clean.apply(lambda s: (s == 0).mean())
        st.plotly_chart(px.bar(zs, labels=dict(value="Share of series-months with zero units", mon="Month")).update_layout(
            showlegend=False, margin=dict(l=10, r=10, t=10, b=10), height=250), width="stretch")
        k = st.columns(3)
        k[0].metric("Explicit zero months", f"{int((obs.Units_Sold_Clean == 0).sum()):,}")
        k[1].metric("Missing rows (not zero)", f"{int(h.is_missing_row.sum()):,}")
        k[2].metric("Units blank → imputed", f"{int(h.is_missing_units.sum()):,}")
        cyc = A["cycles"].sort_values("end").groupby(["SKU_ID", "Region"]).tail(1).set_index(["SKU_ID", "Region"]).cycle
        z = obs.groupby(["SKU_ID", "Region"]).Units_Sold_Clean.agg(zero_share=lambda s: (s == 0).mean(), mean_units="mean").reset_index()
        z = z.merge(A["inter"][["SKU_ID", "Region", "demand_class"]], on=["SKU_ID", "Region"], how="left")
        z["latest_cycle"] = [cyc.get((s, r), "monthly") for s, r in zip(z.SKU_ID, z.Region)]
        st.caption("Most intermittent series in the selection")
        st.dataframe(z.sort_values("zero_share", ascending=False).head(12).round(2), width="stretch", hide_index=True)
    st.markdown("#### Lifecycle (launch, EOL, successors)")
    top = h.groupby("SKU_ID").units_unconstrained.sum().sort_values(ascending=False).index.tolist()
    skus = st.multiselect("SKUs to plot", top, default=top[:4])
    if skus:
        m = A["master"][A["master"].SKU_ID.isin(skus)][["SKU_ID", "Lifecycle_Status", "Launch_Period", "EOL_Period", "Replaces_SKU", "Powertrain_Application", "Size_Class"]]
        st.dataframe(m, width="stretch", hide_index=True)
        hs = h[h.SKU_ID.isin(skus)].groupby(["month", "SKU_ID"]).units_model.sum().reset_index()
        fs = F[F.SKU_ID.isin(skus)].groupby(["month", "SKU_ID"]).Units_Sold_Forecast.sum().reset_index().rename(columns={"Units_Sold_Forecast": "units_model"})
        both = pd.concat([hs.assign(kind="history"), fs.assign(kind="forecast")])
        fig = px.line(both, x="month", y="units_model", color="SKU_ID", line_dash="kind", labels=dict(units_model="Units / month"))
        chart(fig, 380)


# ================================================================== 4 Anomaly monitor
def v_anomaly():
    st.header("Anomaly monitor")
    st.caption("Errors are fixed; real events are modelled or excluded. Every flagged point carries a type, reason and action.")
    if empty_guard(h):
        return
    c = st.columns(2)
    types = sorted(pts.anomaly_type.unique())
    classes = sorted(pts.classification.unique())
    ts = c[0].multiselect("Anomaly type", types, default=types)
    cs = c[1].multiselect("Classification", classes, default=classes)
    p = pts[pts.anomaly_type.isin(ts) & pts.classification.isin(cs)]
    k = st.columns(4)
    k[0].metric("Flagged points", f"{len(p):,}")
    k[1].metric("Errors (fixed)", f"{int(p.classification.str.startswith('error').sum()):,}")
    k[2].metric("Real events / structural", f"{int(p.classification.str.startswith(('real', 'structural')).sum()):,}")
    k[3].metric("Missing-data gaps (imputed)", f"{int((p.classification == 'data gap').sum()):,}")
    m = h.groupby("month")[["Units_Sold_Clean", "units_unconstrained"]].sum(min_count=1)
    from plotly.subplots import make_subplots
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.55, 0.45], vertical_spacing=0.04)
    fig.add_trace(go.Scatter(x=m.index, y=m.Units_Sold_Clean, mode="lines", name="Shipped units", line=dict(color=OBS_C)), row=1, col=1)
    fig.add_trace(go.Scatter(x=m.index, y=m.units_unconstrained, mode="lines", name="Unconstrained demand", line=dict(color=HIST_C)), row=1, col=1)
    palette = px.colors.qualitative.Alphabet
    if len(p):
        g = p.groupby(["month", "anomaly_type"]).agg(n=("SKU_ID", "size"), reason=("reason", "first"), action=("action", "first")).reset_index()
        g["y"] = g.month.map(m.units_unconstrained)
        order = sorted(g.anomaly_type.unique())
        for i, (t, d) in enumerate(g.groupby("anomaly_type")):
            col = palette[i % len(palette)]
            hov = d.n.astype(str) + " flagged rows<br>" + d.reason.str.slice(0, 90) + "<br><i>Action: " + d.action.str.slice(0, 80) + "</i>"
            if n_series <= 5:  # small selection: flagged points sit on the series itself
                fig.add_trace(go.Scatter(x=d.month, y=d.y, mode="markers", name=t, legendgroup=t, marker=dict(size=10, color=col, line=dict(width=1, color="white")),
                                         text=hov, hovertemplate="%{x|%b %Y}<br>%{text}<extra>" + t + "</extra>"), row=1, col=1)
            fig.add_trace(go.Scatter(x=d.month, y=[t] * len(d), mode="markers", name=t, legendgroup=t, showlegend=n_series > 5,
                                     marker=dict(size=np.clip(np.log1p(d.n) * 4 + 5, 6, 24), color=col, opacity=0.75, line=dict(width=1, color="white")),
                                     text=hov, hovertemplate="%{x|%b %Y}<br>%{text}<extra>" + t + "</extra>"), row=2, col=1)
        fig.update_yaxes(categoryorder="array", categoryarray=order[::-1], row=2, col=1)
    fig.update_layout(title="Series and flagged points (lower lanes: one per anomaly type, marker size = flagged rows)", hovermode="closest")
    fig.update_yaxes(title_text="Units", row=1, col=1)
    chart(fig, 620)
    c1, c2 = st.columns(2)
    with c1:
        cnt = p.groupby(["anomaly_type", "classification"]).size().reset_index(name="rows")
        st.plotly_chart(px.bar(cnt, x="rows", y="anomaly_type", color="classification", orientation="h", title="Flagged rows by type and class").update_layout(
            margin=dict(l=10, r=10, t=40, b=10), height=340, yaxis_title=None), width="stretch")
    with c2:
        st.markdown("**Event-level register (estimated impact)**")
        e = EVT[~EVT.anomaly_type.eq("No measurable effect")][["event_id", "anomaly_type", "classification", "scope", "window", "estimated_impact", "action"]]
        st.dataframe(e, width="stretch", hide_index=True, height=300)
        st.caption("Tested and found to have no measurable demand effect: " + ", ".join(EVT[EVT.anomaly_type.eq("No measurable effect")].event_id))
    st.markdown("#### Flagged points (type · reason · action)")
    show = p[["Period", "SKU_ID", "Region", "Customer_Name", "observed_units", "adjusted_units", "anomaly_type", "classification", "reason", "action", "confidence"]]
    st.dataframe(show.sort_values("Period", ascending=False).head(2000), width="stretch", hide_index=True, height=360)
    st.caption(f"Showing the latest {min(len(show), 2000):,} of {len(show):,} rows; use *Data download* for the full register.")


# ================================================================== 5 Forecast & accuracy
def v_forecast():
    st.header("Forecast & accuracy")
    if empty_guard(f):
        return
    metric = st.radio("Metric", ["Units", "Revenue"], horizontal=True, key="fm")
    hm, fm = timeline(h, f, metric, title=f"Forecast vs history – {metric.lower()} per month")
    t = fm.copy()
    t.index = t.index.strftime("%Y-%m")
    st.dataframe(t.round(0).rename(columns={"point": "forecast", "p10": "P10", "p90": "P90"}).T, width="stretch")
    st.caption("Ranges for a selection combine SKU-level errors in quadrature with a common component calibrated on the backtest's total-level error "
               "(summing SKU P10/P90 would overstate the spread). Out-of-sample P10–P90 coverage on SKU-level rows: "
               + ", ".join(f"{v:.0%}" for v in A["loo"].cov_p10_p90) + " (target 80%).")
    st.markdown("### Backtest accuracy (rolling origins 2023-03, 2024-03, 2025-03 · 19-month horizon)")
    if any(sel[c] for c in ("SKU_ID", "Sales_Channel", "Customer_Name")):
        st.info("The backtest is stored at family × region × horizon × demand-class level: only the *Product family* and *Region* filters apply here.")
    b = BT.copy()
    if sel["Product_Family"]:
        b = b[b.family.isin(sel["Product_Family"])]
    if sel["Region"]:
        b = b[b.region.isin(sel["Region"])]
    models = sorted(b.model.unique())
    model = st.selectbox("Model", models, index=models.index("blend_0.85") if "blend_0.85" in models else 0)

    def m(g):
        return pd.Series({"WAPE": g.abs_err.sum() / g.actual.sum(), "Bias": (g.fc.sum() - g.actual.sum()) / g.actual.sum()})
    sm = b[b.model == model]
    o = m(sm)
    k = st.columns(3)
    k[0].metric("WAPE (selected model)", f"{o.WAPE:.1%}")
    k[1].metric("Bias (forecast − actual)", f"{o.Bias:+.1%}")
    base = m(b[b.model == "cycle_aware"])
    k[2].metric("Improvement vs cycle-aware baseline", f"{(base.WAPE - o.WAPE) * 100:+.1f} pts WAPE")
    c1, c2 = st.columns(2)
    hz = b.groupby(["model", "horizon"]).apply(m, include_groups=False).reset_index()
    hz = hz[hz.model.isin(["seasonal_naive", "cycle_aware", "lightgbm", "blend_0.85"])]
    c1.plotly_chart(px.line(hz, x="horizon", y="WAPE", color="model", title="WAPE by horizon (months ahead)").update_layout(yaxis_tickformat=".0%", margin=dict(l=10, r=10, t=40, b=10), height=340), width="stretch")
    c2.plotly_chart(px.line(hz, x="horizon", y="Bias", color="model", title="Bias by horizon").update_layout(yaxis_tickformat=".0%", margin=dict(l=10, r=10, t=40, b=10), height=340), width="stretch")
    c1, c2, c3 = st.columns(3)
    for col, (title, dim) in zip((c1, c2, c3), (("Family", "family"), ("Region", "region"), ("Demand class", "demand_class"))):
        x = sm.groupby(dim).apply(m, include_groups=False).reset_index().melt(id_vars=dim, var_name="metric", value_name="v")
        col.plotly_chart(px.bar(x, x=dim, y="v", color="metric", barmode="group", title=f"{title}: WAPE & bias").update_layout(
            yaxis_tickformat=".0%", margin=dict(l=10, r=10, t=40, b=10), height=340, xaxis_title=None, yaxis_title=None), width="stretch")
    st.markdown("#### All models")
    allm = b.groupby("model").apply(m, include_groups=False).sort_values("WAPE").reset_index()
    st.dataframe(allm.style.format({"WAPE": "{:.1%}", "Bias": "{:+.1%}"}), width="stretch", hide_index=True)


# ================================================================== 6 Macro drivers (optional)
def v_macro():
    st.header("Macro drivers – which indicator leads which family, at what lag")
    st.caption("Correlation of 3-month smoothed YoY demand growth with the indicator (YoY change) lagged 0–12 months. COVID-distorted months excluded.")
    full, best = A["macro_full"], A["macro_best"]
    c = st.columns(3)
    kind = c[0].selectbox("Group by", ["family", "powertrain", "region"])
    per = c[1].selectbox("Period", ["all", "2021H2-2023", "2024-2026"])
    ind = c[2].selectbox("Indicator", sorted(full.indicator.unique()))
    d = full[(full.kind == kind) & (full.period == per) & (full.indicator == ind)]
    pv = d.pivot(index="group", columns="lag", values="corr")
    fig = px.imshow(pv, color_continuous_scale="RdBu", zmin=-1, zmax=1, aspect="auto", labels=dict(x="Lag (months the indicator leads)", y="", color="corr"))
    chart(fig, 340)
    st.markdown("#### Best lag and stability over time")
    b = best[(best.kind == kind) & (best.indicator == ind)][["group", "best_lag", "best_corr", "lag_early", "corr_early", "lag_late", "corr_late", "finding"]]
    st.dataframe(b.round(2), width="stretch", hide_index=True)
    st.info("A relationship counts as *stable* only if the best lag moves ≤ 2 months, the sign does not flip, and |corr| ≥ 0.4 in both 2021H2–2023 and 2024–2026. "
            "Sign flips (e.g. Industrial Utilisation) are treated as spurious.")


# ================================================================== 7 Stockouts (optional)
def v_stock():
    st.header("Stockouts & lost sales")
    if empty_guard(h):
        return
    s = h[h.in_stockout_file]
    k = st.columns(4)
    req, ship = s.Requested_Units.sum(), s.Units_Sold_Clean.sum()
    k[0].metric("Listed stockout rows", f"{len(s):,}")
    k[1].metric("Requested (listed)", fmt(req))
    k[2].metric("Lost units (never shipped)", fmt(s.Lost_Units.sum()))
    k[3].metric("Fill rate (listed rows)", f"{ship / req:.0%}" if req else "-")
    m = h.groupby("month").agg(shipped=("Units_Sold_Clean", "sum"), unc=("units_unconstrained", "sum"))
    m["suppressed"] = (m.unc - m.shipped).clip(lower=0)
    fig = go.Figure()
    fig.add_trace(go.Bar(x=m.index, y=m.shipped, name="Shipped", marker_color=OBS_C))
    fig.add_trace(go.Bar(x=m.index, y=m.suppressed, name="Demand not shipped (stockout correction)", marker_color="#d62728"))
    fig.update_layout(barmode="stack", title="Shipped units vs demand suppressed by supply constraints", yaxis_title="Units")
    chart(fig, 400)
    c1, c2 = st.columns(2)
    with c1:
        r = s.groupby("Reason")[["Requested_Units", "Units_Sold_Clean", "Backordered_Units", "Lost_Units"]].sum().reset_index().melt(id_vars="Reason")
        st.plotly_chart(px.bar(r, x="value", y="Reason", color="variable", orientation="h", title="Listed stockouts by reason").update_layout(
            margin=dict(l=10, r=10, t=40, b=10), height=360, yaxis_title=None), width="stretch")
    with c2:
        u = h.groupby("unc_method").agg(rows=("SKU_ID", "size"), extra_units=("units_unconstrained", "sum"))
        st.markdown("**How unconstrained demand was derived**")
        st.dataframe(u.reset_index(), width="stretch", hide_index=True)
        st.caption("The stockouts file is incomplete: unlisted Electrical Assemblies rows in the Mar-2021…Sep-2022 semiconductor window were scaled by the "
                   "monthly Requested/Shipped uplift measured on listed rows (shipped/baseline was identical for listed and unlisted rows).")


# ================================================================== 8 Procurement plan (optional)
def v_proc():
    st.header("Procurement plan from P90 forecasts")
    if empty_guard(f):
        return
    c = st.columns(3)
    months = c[0].slider("Planning horizon (months from Nov 2026)", 1, 19, 6)
    level = c[1].radio("Planning level", ["P50 (expected)", "P90 (protect service level)"], horizontal=True)
    by = c[2].selectbox("Group by", ["Product_Family", "Region", "SKU_ID", "Customer_Name"])
    d = f[f.month < FC_START + pd.DateOffset(months=months)]
    g = d.groupby(by).agg(forecast=("Units_Sold_Forecast", "sum"), p50=("units_p50", "sum"), p90=("units_p90", "sum"), revenue_p90=("revenue_p90", "sum")).reset_index()
    g["safety_buffer_units"] = g.p90 - g.forecast
    g["buffer_pct"] = g.safety_buffer_units / g.forecast.replace(0, np.nan)
    st.caption("Per-row P90s are summed here, which is deliberately conservative for groups (independent errors diversify); use them as an upper planning bound.")
    plan = "p90" if level.startswith("P90") else "p50"
    st.metric(f"Total units to procure ({level.split()[0]}, next {months} months)", fmt(g[plan].sum()), f"buffer over forecast: {fmt(g.safety_buffer_units.sum())}")
    mm = d.groupby("month").agg(Forecast=("Units_Sold_Forecast", "sum"), P90=("units_p90", "sum")).reset_index()
    fig = go.Figure([go.Bar(x=mm.month, y=mm.Forecast, name="Forecast", marker_color=FC_C), go.Bar(x=mm.month, y=mm.P90 - mm.Forecast, name="Buffer to P90", marker_color="rgba(224,122,31,0.35)")])
    fig.update_layout(barmode="stack", title="Monthly requirement", yaxis_title="Units")
    chart(fig, 360)
    st.dataframe(g.sort_values(plan, ascending=False).round(2), width="stretch", hide_index=True)
    st.download_button("Download plan (CSV)", g.to_csv(index=False).encode(), "procurement_plan.csv", "text/csv")


# ================================================================== 9 Data download (optional)
def v_dl():
    st.header("Data download")
    st.caption("Filtered by the sidebar selection.")
    items = {"Cleaned history (units, revenue, unconstrained demand)": (h.drop(columns=["month"]), "history_clean.csv"),
             "Forecast with P10/P50/P90 and revenue": (f.drop(columns=["month"]), "forecast.csv"),
             "Anomaly register (points)": (pts.drop(columns=["month"]), "anomaly_register.csv"),
             "Data-quality report": (DQ, "dq_report.csv")}
    for label, (df, name) in items.items():
        c = st.columns([4, 1])
        c[0].write(f"**{label}** – {len(df):,} rows")
        c[1].download_button("CSV", df.to_csv(index=False).encode(), name, "text/csv", key=name)


{VIEWS[0]: v_exec, VIEWS[1]: v_health, VIEWS[2]: v_explorer, VIEWS[3]: v_anomaly, VIEWS[4]: v_forecast,
 VIEWS[5]: v_macro, VIEWS[6]: v_stock, VIEWS[7]: v_proc, VIEWS[8]: v_dl}[view]()
