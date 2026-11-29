"""Day 4: which macro indicator leads which product family, at what lag, is it stable, and the EV shift."""
import numpy as np
import pandas as pd
from .config import CLEAN, OUT

IND = ["ISM_Manufacturing_PMI", "Auto_Production_YoY_Pct", "Vehicle_Inventory_Days", "Raw_Material_Cost_Index",
       "New_Vehicle_Orders_Index", "Industrial_Util_Rate_Pct", "Fuel_Price_Index", "EV_Adoption_Index"]
COVID_YOY = ("2020-02", "2021-06")  # yoy growth contaminated by the 2020 collapse / rebound
LAGS = range(0, 13)


def _growth(tot):
    """3-month smoothed year-over-year log growth (smooths ordering-cycle noise)."""
    s = tot.rolling(3).sum()
    return np.log(s / s.shift(12))


def _corr_table(g, mac, lags=LAGS):
    rows = []
    for c in IND:
        x = mac[c] - mac[c].shift(12) if c != "Auto_Production_YoY_Pct" else mac[c]
        for L in lags:
            j = pd.concat([g, x.shift(L)], axis=1).dropna()
            rows.append((c, L, j.iloc[:, 0].corr(j.iloc[:, 1]) if len(j) > 12 else np.nan, len(j)))
    return pd.DataFrame(rows, columns=["indicator", "lag", "corr", "n"])


def run_macro_analysis():
    d = pd.read_parquet(CLEAN / "demand_adjusted.parquet")
    mac = pd.read_parquet(CLEAN / "clean_macro.parquet").set_index("Period")[IND]
    mac.index = pd.PeriodIndex(mac.index, freq="M")
    d["P"] = pd.PeriodIndex(d.Period, freq="M")
    res, stab = [], []
    groups = {("family", f): d.Product_Family == f for f in d.Product_Family.unique()}
    groups.update({("powertrain", p): d.Powertrain_Application == p for p in d.Powertrain_Application.unique()})
    groups.update({("region", r): d.Region == r for r in d.Region.unique()})
    groups[("all", "All")] = d.Region != "x"
    keep_ea = ~((d.Product_Family == "Electrical Assemblies") & d.Period.between("2021-03", "2022-09"))  # unconstrained is estimated there
    for (kind, name), m in groups.items():
        tot = d[m].groupby("P").units_model.sum()
        # mature series only: exclude the launch ramp of the new MEA region
        if kind == "region" and name == "Middle East & Africa":
            tot = tot[tot.index >= pd.Period("2023-01", "M")]
        g = _growth(tot)
        g = g[~((g.index >= pd.Period(COVID_YOY[0], "M")) & (g.index <= pd.Period(COVID_YOY[1], "M")))]
        full = _corr_table(g, mac).assign(kind=kind, group=name, period="all")
        res.append(full)
        for lab, (a, b) in (("2021H2-2023", ("2021-07", "2023-12")), ("2024-2026", ("2024-01", "2026-10"))):
            gg = g[(g.index >= pd.Period(a, "M")) & (g.index <= pd.Period(b, "M"))]
            res.append(_corr_table(gg, mac).assign(kind=kind, group=name, period=lab))
    R = pd.concat(res, ignore_index=True)
    R.to_csv(OUT / "macro_leadlag_full.csv", index=False)
    best = (R[R.period == "all"].assign(a=lambda x: x["corr"].abs()).sort_values("a", ascending=False)
            .groupby(["kind", "group", "indicator"]).head(1)).drop(columns="a")
    best = best.rename(columns={"lag": "best_lag", "corr": "best_corr"})
    # stability: best lag & corr in the two sub-periods
    def bl(p):
        x = R[R.period == p].assign(a=lambda x: x["corr"].abs()).sort_values("a", ascending=False).groupby(["kind", "group", "indicator"]).head(1)
        return x.set_index(["kind", "group", "indicator"])[["lag", "corr"]]
    s1, s2 = bl("2021H2-2023"), bl("2024-2026")
    st = best.set_index(["kind", "group", "indicator"]).join(s1.add_suffix("_early")).join(s2.add_suffix("_late")).reset_index()
    st["lag_shift"] = st.lag_late - st.lag_early
    st["sign_flip"] = np.sign(st.corr_early) != np.sign(st.corr_late)
    st["stable"] = (st.lag_shift.abs() <= 2) & ~st.sign_flip & (np.minimum(st.corr_early.abs(), st.corr_late.abs()) >= 0.4)
    st["finding"] = np.where(st.stable, "stable lead/lag", np.where(st.sign_flip, "sign flips over time (do not rely)", "lag unstable over time"))
    st.to_csv(OUT / "macro_leadlag_best.csv", index=False)
    return R, st
