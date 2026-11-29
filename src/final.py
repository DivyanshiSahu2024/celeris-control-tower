"""Day 5: final forecast assembly.

1. Global model blend (Day 4) for all series with history.
2. Lifecycle: zero after EOL; successor launches use predecessor level x ramp learned from the 6 historical Replaces_SKU pairs
   (22% / 44% / 73% / 76% ... of the predecessor's pre-launch level, plateau ~1.0-1.05); predecessors run at 55% during the overlap.
3. Known events: Orion Driveline NA retooling shutdown (Jul-Aug 2027) at 22% of normal (Nexon strike analogue).
   Price rises (Jan 2027 +4.5%, Jan 2028 +4.0%): no pull-forward -- history shows none without an announcement.
4. P10/P50/P90 from backtest-calibrated errors, revenue at list prices, hierarchy tables that add up exactly.
"""
import numpy as np
import pandas as pd
from .config import CLEAN, OUT, RAW
from .baselines import load_matrices, forecast_all, lifecycle_mask
from .model import final_forecast
from .uncertainty import IntervalModel, QS

RAMP = [0.22, 0.44, 0.65, 0.78, 0.88, 0.95]  # months 0..5 since launch, then plateau
PLATEAU = 1.05
OVERLAP_FACTOR = 0.55
ORION_FACTOR = 0.22
BLEND_W = 0.85


def ramp(k):
    return 0.0 if k < 0 else (RAMP[k] if k < len(RAMP) else PLATEAU)


def build_final():
    d, Y, TRUTH, W, meta = load_matrices()
    master = pd.read_parquet(CLEAN / "clean_master.parquet")
    m = master.set_index("SKU_ID")
    T, N = Y.shape
    cols = Y.columns
    ext = pd.period_range(Y.index[0], "2028-05", freq="M")
    tg = np.arange(T, len(ext))
    fam, reg = meta.Product_Family.values, np.asarray(cols.get_level_values(1))
    cust = meta.Customer_Name.values

    P, _ = final_forecast(blend_w=BLEND_W)                      # 19 x N (blend)
    C = forecast_all(Y, T - 1, tg, "cycle_aware", fam=fam, reg=reg)  # rule-based, no lifecycle
    on = lifecycle_mask(cols, ext, master)[tg]
    fc = pd.DataFrame(P * on, index=ext[tg], columns=cols)
    notes = pd.DataFrame("", index=fc.index, columns=cols)

    # --- predecessor overlap with planned successors
    pairs = m[m.Replaces_SKU.notna() & (m.Launch_Period.apply(lambda x: pd.Period(x, "M")) > Y.index[-1])]
    for succ, r in pairs.iterrows():
        L = pd.Period(r.Launch_Period, "M")
        E = pd.Period(m.EOL_Period[r.Replaces_SKU], "M") if pd.notna(m.EOL_Period[r.Replaces_SKU]) and m.EOL_Period[r.Replaces_SKU] != "NaT" else ext[-1]
        pc = [c for c in cols if c[0] == r.Replaces_SKU]
        win = (fc.index >= L) & (fc.index <= E)
        fc.loc[win, pc] *= OVERLAP_FACTOR
        notes.loc[win, pc] = "predecessor overlap x0.55"

    # --- Orion retooling shutdown
    oc = [cols[j] for j in range(N) if cust[j] == "Orion Driveline" and reg[j] == "North America"]
    sh = fc.index.isin([pd.Period("2027-07", "M"), pd.Period("2027-08", "M")])
    fc.loc[sh, oc] *= ORION_FACTOR
    notes.loc[sh, oc] = "Orion retooling shutdown x0.22"

    # --- assemble onto test rows
    test = pd.read_csv(RAW / "test.csv")
    test["P"] = pd.PeriodIndex(test.Date, freq="M")
    long = pd.DataFrame({"P": np.repeat(fc.index.values, N), "SKU_ID": np.tile(cols.get_level_values(0), len(fc)),
                         "Region": np.tile(reg, len(fc)), "f": fc.values.ravel(), "note": notes.values.ravel()})
    long["P"] = pd.PeriodIndex(long.P, freq="M")
    sub = test.merge(long, on=["P", "SKU_ID", "Region"], how="left")

    # --- new launches without history: predecessor level x macro shape x ramp
    Cd = pd.DataFrame(C, index=ext[tg], columns=cols)
    Pd_ = pd.DataFrame(P, index=ext[tg], columns=cols)
    shape = {}
    for (f_, r_), idx in pd.Series(range(N)).groupby([fam, reg]).groups.items():
        den = Cd.iloc[:, list(idx)].sum(axis=1).replace(0, np.nan)
        shape[(f_, r_)] = (Pd_.iloc[:, list(idx)].sum(axis=1) / den).fillna(1.0)
    miss = sub.f.isna()
    for (sku, region), g in sub[miss].groupby(["SKU_ID", "Region"]):
        pred = m.Replaces_SKU.get(sku)
        family = m.Product_Family[sku]
        sh_ = shape.get((family, region), pd.Series(1.0, index=Cd.index))
        if isinstance(pred, str) and (pred, region) in Cd.columns:
            base, how = Cd[(pred, region)] * sh_, f"successor of {pred}"
        else:
            idx = [j for j in range(N) if fam[j] == family and reg[j] == region]
            base, how = (Pd_.iloc[:, idx].replace(0, np.nan).mean(axis=1).fillna(0)), "family-region average (predecessor absent in region)"
        L = pd.Period(m.Launch_Period[sku], "M")
        for ix, r in g.iterrows():
            sub.loc[ix, "f"] = base.get(r.P, 0.0) * ramp((r.P - L).n)
            sub.loc[ix, "note"] = f"new launch: {how}, ramp"
    sub["f"] = sub.f.fillna(0).clip(lower=0)

    # --- intervals (calibrated on backtest rows)
    rows = pd.read_parquet(OUT / "backtest_rows.parquet")
    im = IntervalModel().fit(rows)
    cls = pd.read_csv(CLEAN / "series_intermittency.csv").set_index(["SKU_ID", "Region"]).demand_class
    c = pd.Series(list(zip(sub.SKU_ID, sub.Region))).map(cls.to_dict()).fillna("other").values
    c = np.where(sub.note.str.contains("new launch|overlap|shutdown"), "other", c)
    q = im.predict(sub.f.values, c)
    out = sub[["Date", "SKU_ID", "Region", "Product_Family", "Business_Unit", "Customer_Name", "Sales_Channel", "note"]].copy()
    out["Units_Sold_Forecast"] = np.round(sub.f.values).astype(int)
    out["units_p10"], out["units_p50"], out["units_p90"] = (np.round(q[:, i]).astype(int) for i in range(3))
    out["units_p10"] = np.minimum(out.units_p10, out.Units_Sold_Forecast)  # point forecast never outside the band
    out["units_p90"] = np.maximum(out.units_p90, out.Units_Sold_Forecast)
    out["demand_class"] = c

    # --- revenue at list prices
    lp = pd.read_csv(CLEAN / "price_list_by_sku_year.csv", index_col=0)
    fam_of = m.Product_Family

    def price(s, yr):
        if s in lp.index and pd.notna(lp.at[s, yr]):
            return lp.at[s, yr]
        pred = m.Replaces_SKU.get(s)  # new SKU: predecessor's list price (family median as fallback)
        if isinstance(pred, str) and pred in lp.index:
            return lp.at[pred, yr]
        same = [k for k in lp.index if fam_of.get(k) == fam_of[s]]
        return float(lp.loc[same, yr].median())
    out["unit_price_usd"] = [price(s, d_[:4]) for s, d_ in zip(out.SKU_ID, out.Date)]
    for k in ("Units_Sold_Forecast", "units_p10", "units_p50", "units_p90"):
        out[k.replace("Units_Sold_Forecast", "revenue_point").replace("units_", "revenue_")] = (out[k] * out.unit_price_usd).round(2)
    return out


def hierarchy(out):
    """Coherent hierarchy: every level is the exact sum of SKU-region rows. Interval widths at aggregate levels come from
    empirical aggregate errors (not from summing SKU quantiles)."""
    aq = pd.read_csv(OUT / "aggregate_error_quantiles.csv").set_index("level")
    spec = {"total": (["Date"], "total"), "family": (["Date", "Product_Family"], "family"), "region": (["Date", "Region"], "region"),
            "channel": (["Date", "Sales_Channel"], "region"), "business_unit": (["Date", "Business_Unit"], "family"),
            "family_region": (["Date", "Product_Family", "Region"], "family_region")}
    parts = []
    for lv, (keys, qk) in spec.items():
        g = out.groupby(keys, as_index=False).agg(units_point=("Units_Sold_Forecast", "sum"), revenue_point=("revenue_point", "sum"))
        g["units_p10"] = (g.units_point * aq.q10[qk]).round().astype(int)
        g["units_p50"] = (g.units_point * aq.q50[qk]).round().astype(int)
        g["units_p90"] = (g.units_point * aq.q90[qk]).round().astype(int)
        g["revenue_p10"], g["revenue_p50"], g["revenue_p90"] = (g.revenue_point * aq[c][qk] for c in ("q10", "q50", "q90"))
        g.insert(0, "level", lv)
        parts.append(g)
    H = pd.concat(parts, ignore_index=True)
    return H


def run_final():
    out = build_final()
    out.to_csv(OUT / "forecast_final.csv", index=False)
    out.to_parquet(OUT / "forecast_final.parquet", index=False)
    sub = out[["Date", "SKU_ID", "Region", "Units_Sold_Forecast"]]
    t = pd.read_csv(RAW / "test.csv")
    assert len(sub) == len(t) and (sub[["Date", "SKU_ID", "Region"]].values == t[["Date", "SKU_ID", "Region"]].values).all()
    assert sub.Units_Sold_Forecast.notna().all() and (sub.Units_Sold_Forecast >= 0).all()
    sub.to_csv(OUT / "submission.csv", index=False)
    H = hierarchy(out)
    H.to_parquet(OUT / "forecast_hierarchy.parquet", index=False)
    H.to_csv(OUT / "forecast_hierarchy.csv", index=False)
    return out, H
