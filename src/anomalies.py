"""Day 2: anomalies, unconstrained demand and the modelling target.

Outputs (data/clean/):
  demand_adjusted.parquet : one row per Date-SKU-Region with
      units_observed      cleaned shipped units
      units_unconstrained demand incl. stockout correction (what customers requested)
      units_model         unconstrained demand with errors repaired and non-repeatable events neutralised
      train_weight        0..1 weight for model fitting
  anomaly_register.parquet/csv (outputs/) : point- and event-level register (type, reason, action)
  ordering_cycles.csv, event_impacts.csv, stockout_uplift.csv
"""
import numpy as np
import pandas as pd
from .config import CLEAN, OUT

COVID = {"Asia Pacific": ("2020-02", "2020-03"), "Europe": ("2020-03", "2020-05"), "India": ("2020-04", "2020-06"),
         "Latin America": ("2020-04", "2020-06"), "North America": ("2020-04", "2020-06")}
COVID_RECOVERY = 3  # extra months of depressed demand after the listed window (observed in the data)
EA_WINDOW = ("2021-03", "2022-09")
JMAX = 4


def P(s):
    return pd.Period(s, "M")


# ------------------------------------------------------------------ matrices
def to_matrix(g, col):
    m = g.pivot(index="P", columns=["SKU_ID", "Region"], values=col)
    return m


def stockout_correction(g):
    """Listed rows: demand = Requested_Units. Unlisted Electrical-Assemblies rows inside the semiconductor window are
    equally suppressed (shipped/baseline identical for listed and unlisted rows), so they are scaled by the monthly
    Requested/Shipped uplift measured on the listed rows."""
    g = g.copy()
    ea_win = (g.Product_Family == "Electrical Assemblies") & (g.P >= P(EA_WINDOW[0])) & (g.P <= P(EA_WINDOW[1]))
    lst = g[g.in_stockout_file & (g.Reason == "Semiconductor allocation") & (g.Units_Sold_Clean > 0)]
    up = lst.groupby("P").agg(req=("Requested_Units", "sum"), ship=("Units_Sold_Clean", "sum"))
    up["uplift"] = up.req / up.ship
    up.reset_index().assign(P=lambda d: d.P.astype(str)).to_csv(CLEAN / "stockout_uplift.csv", index=False)
    g["units_unconstrained"] = g.Units_Sold_Clean
    g["unc_method"] = "observed"
    m = g.in_stockout_file
    g.loc[m, "units_unconstrained"] = g.loc[m, "Requested_Units"]
    g.loc[m, "unc_method"] = "stockout_file_requested"
    unl = ea_win & ~g.in_stockout_file & g.Units_Sold_Clean.notna()
    g.loc[unl, "units_unconstrained"] = (g.loc[unl, "Units_Sold_Clean"] * g.loc[unl, "P"].map(up.uplift)).round()
    g.loc[unl, "unc_method"] = "estimated_semiconductor_uplift"
    g["unc_method"] = np.where(g.Units_Sold_Clean.isna() & ~g.in_stockout_file, "missing", g.unc_method)
    return g, up


# ------------------------------------------------------------------ cycles
def detect_cycles(Z, valid):
    """Z: T x N zero indicator (1 = order zero); returns step p (T x N), off-phase flag (T x N) and a segment table.
    Order cycle = zeros concentrated on fixed residues mod p (p in 2,3,6)."""
    T, N = Z.shape
    pstep = np.ones((T, N), dtype=int)
    off = np.zeros((T, N), dtype=bool)
    segs = []
    W = 12
    for s in range(N):
        z, v = Z[:, s], valid[:, s]
        sig = [None] * (T - W + 1)
        for a in range(0, T - W + 1):
            vz = v[a:a + W]
            if vz.sum() < 9:
                continue
            zz = z[a:a + W]
            idx = np.arange(a, a + W)
            for p in (2, 3):
                rate = np.full(p, np.nan)
                for r in range(p):
                    mk = (idx % p == r) & vz
                    if mk.sum():
                        rate[r] = zz[mk].mean()
                if np.all(np.isnan(rate)):
                    continue
                offr = rate > 0.7
                onr = rate < 0.3
                if offr.any() and onr.any() and np.all(offr | onr | np.isnan(rate)):
                    sig[a] = (p, tuple(np.where(offr)[0]))
                    break
            else:
                sig[a] = (1, ())
        # label each month with signature of the window centred on it
        for t in range(T):
            a = min(max(t - W // 2, 0), T - W)
            sg = sig[a]
            if sg and sg[0] > 1:
                pstep[t, s] = sg[0]
                off[t, s] = (t % sg[0]) in sg[1]
        # segments = runs of identical window signatures (>=4 windows)
        run_start, cur = 0, sig[0]
        for a in range(1, len(sig) + 1):
            if a == len(sig) or sig[a] != cur:
                if cur is not None and a - run_start >= 4:
                    segs.append((s, run_start, a - 1 + W - 1, cur[0], cur[1]))
                if a < len(sig):
                    run_start, cur = a, sig[a]
    return pstep, off, segs


# ------------------------------------------------------------------ seasonality
def seasonal_index(G, fam, reg, mask):
    """G: T x N matrix of demand; fam/reg: series labels; mask: T x N bool of cells to ignore.
    Returns dict (family, region) -> array(12) seasonal index (mean 1), month-of-year 1..12."""
    idx = G.index
    out = {}
    X = G.where(~mask)
    for (f, r), cols in pd.Series(range(len(fam))).groupby([fam, reg]).groups.items():
        tot = X.iloc[:, list(cols)].sum(axis=1, min_count=1)
        ma = tot.rolling(12, center=True, min_periods=12).mean()
        ma = (ma + ma.shift(-1)) / 2
        ratio = (tot / ma).replace([np.inf, -np.inf], np.nan)
        mo = pd.Series([p.month for p in idx], index=idx)
        si = ratio.groupby(mo).median().reindex(range(1, 13))
        si = si.fillna(1.0)
        out[(f, r)] = (si / si.mean()).values
    return out


# ------------------------------------------------------------------ expected values
def expected_from_neighbours(D, pstep, valid_cell):
    """Same-phase neighbours (t +/- j*p) of the deseasonalised matrix D -> robust median, mean and MAD."""
    T, N = D.shape
    Emed, Emean, Emad = np.full((T, N), np.nan), np.full((T, N), np.nan), np.full((T, N), np.nan)
    t = np.arange(T)
    for s in range(N):
        d = np.where(valid_cell[:, s], D[:, s], np.nan)
        p = pstep[:, s]
        nb = []
        for j in range(1, JMAX + 1):
            for sgn in (-1, 1):
                ix = t + sgn * j * p
                ok = (ix >= 0) & (ix < T)
                v = np.full(T, np.nan)
                v[ok] = d[ix[ok]]
                nb.append(v)
        nb = np.vstack(nb)  # 8 x T
        with np.errstate(all="ignore"):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                med = np.nanmedian(nb, axis=0)
                Emed[:, s] = med
                # winsorise at 2.5x median before averaging so past spikes do not inflate the expectation
                cap = np.where(np.isnan(med), np.inf, np.maximum(med * 2.5, 1.0))
                Emean[:, s] = np.nanmean(np.minimum(nb, cap[None, :]), axis=0)
                Emad[:, s] = np.nanmedian(np.abs(nb - med[None, :]), axis=0) * 1.4826
    return Emed, Emean, Emad


# ------------------------------------------------------------------ main
def run_anomalies():
    g = pd.read_parquet(CLEAN / "clean_sales.parquet")
    g["P"] = pd.PeriodIndex(g.Period, freq="M")
    g, uplift = stockout_correction(g)

    UNC = to_matrix(g, "units_unconstrained")
    OBS = to_matrix(g, "Units_Sold_Clean")
    cols = UNC.columns
    sku, reg = cols.get_level_values(0), cols.get_level_values(1)
    meta = g.drop_duplicates(["SKU_ID", "Region"]).set_index(["SKU_ID", "Region"]).reindex(cols)
    fam, cust, chan = meta.Product_Family.values, meta.Customer_Name.values, meta.Sales_Channel.values
    periods = UNC.index
    T, N = UNC.shape
    in_grid = to_matrix(g.assign(_o=1.0), "_o").notna().values
    U = UNC.values.astype(float)
    mo = np.array([p.month for p in periods])
    yr = np.array([p.year for p in periods])

    # ---------------- event masks (cells excluded from baselines) ----------------
    EVT = np.full((T, N), "", dtype=object)

    def mark(mask, eid):
        EVT[mask & (EVT == "")] = eid

    pidx = {p: i for i, p in enumerate(periods)}
    reg_a = np.asarray(reg)
    for r, (a, b) in COVID.items():
        t0, t1 = pidx[P(a)], pidx[P(b)] + COVID_RECOVERY
        m = np.zeros((T, N), bool); m[t0:t1 + 1, :] = True
        mark(m & (reg_a == r)[None, :], "COVID-19")
    m = np.zeros((T, N), bool); m[pidx[P("2023-03")]:pidx[P("2023-05")] + 1, :] = True
    mark(m & (reg_a == "Latin America")[None, :] & np.isnan(U), "ERP-LATAM")
    m = np.zeros((T, N), bool); m[pidx[P("2023-10")]:pidx[P("2023-11")] + 1, :] = True
    mark(m & ((cust == "Nexon Motor Group") & (reg_a == "Europe"))[None, :], "STRIKE-NEXON")
    m = np.zeros((T, N), bool); m[pidx[P("2024-01")]:pidx[P("2024-03")] + 1, :] = True
    mark(m & ((chan == "Export") & np.isin(reg_a, ["Europe", "Middle East & Africa"]))[None, :], "REDSEA")
    m = np.zeros((T, N), bool); m[pidx[P("2022-01")]:pidx[P("2022-12")] + 1, :] = True
    mark(m & (reg_a == "Middle East & Africa")[None, :], "MEA-RAMP")
    m = np.zeros((T, N), bool); m[pidx[P("2022-11")]:pidx[P("2023-01")] + 1, :] = True
    mark(m, "EARLYBUY-2022")

    ev_cell = EVT != ""
    valid = in_grid & ~np.isnan(U)

    # ---------------- seasonal index (excluding event cells) ----------------
    Gm = pd.DataFrame(U, index=periods, columns=cols)
    SI = seasonal_index(Gm, fam, reg_a, pd.DataFrame(ev_cell, index=periods, columns=cols))
    si_mat = np.ones((T, N))
    for s in range(N):
        si_mat[:, s] = SI[(fam[s], reg_a[s])][mo - 1]
    D = U / si_mat

    # ---------------- ordering cycles ----------------
    Z = np.where(valid, (U == 0).astype(float), np.nan)
    pstep, off, segs = detect_cycles(np.nan_to_num(Z), valid & ~ev_cell)
    seg_df = pd.DataFrame(segs, columns=["s", "t0", "t1", "p", "off"])
    seg_df["SKU_ID"], seg_df["Region"] = sku[seg_df.s], reg_a[seg_df.s]
    seg_df["start"] = [str(periods[i]) for i in seg_df.t0]
    seg_df["end"] = [str(periods[min(i, T - 1)]) for i in seg_df.t1]
    seg_df["cycle"] = np.where(seg_df.p == 1, "monthly", np.where(seg_df.p == 2, "every 2nd month",
                              np.where(seg_df.p == 3, np.where(seg_df.off.map(len) == 1, "2 of 3 months", "quarterly"), "6-month")))
    seg_df["off"] = seg_df.off.astype(str)
    seg_df[["SKU_ID", "Region", "start", "end", "p", "cycle", "off"]].to_csv(OUT / "ordering_cycles.csv", index=False)

    # ---------------- expected values & outliers ----------------
    Dcalc = np.where(ev_cell, np.nan, D)
    Emed, Emean, Emad = expected_from_neighbours(Dcalc, pstep, valid & ~ev_cell)
    Eu_med, Eu_mean = Emed * si_mat, Emean * si_mat
    obs = np.where(valid, U, np.nan)
    resid = obs - Eu_med
    thr_hi = np.maximum(3.0 * Eu_med, Eu_med + 6 * Emad * si_mat)
    spike = (valid & ~ev_cell & ~off & (obs > thr_hi) & (resid >= 15) & (obs > 0) & (Eu_med >= 5)
             & (obs > 3 * np.nan_to_num(Eu_mean)))
    # lower tail is naturally heavy (CV ~0.4): only extreme drops are flagged, and demand is left unchanged
    drop = valid & ~ev_cell & ~off & (obs > 0) & (obs <= 0.2 * Eu_med) & (Eu_med - obs >= 25)

    # ---------------- early-buying factors (family level) ----------------
    fam_u = pd.DataFrame(np.where(valid, D, np.nan), index=periods, columns=cols).T.groupby(fam).sum().T
    eb = {}
    for f in fam_u.columns:
        s = fam_u[f]
        out = {}
        for (m, yy_off) in ((11, 0), (12, 0), (1, 1)):
            val = np.nan
            ys = [2019, 2021, 2023, 2024, 2025]
            ref = []
            for y in ys:
                base = np.nanmean([s.get(P(f"{y}-{x:02d}"), np.nan) for x in (8, 9, 10)])
                ref.append(s.get(P(f"{y + yy_off}-{m:02d}"), np.nan) / base)
            base22 = np.nanmean([s.get(P(f"2022-{x:02d}"), np.nan) for x in (8, 9, 10)])
            val = (s.get(P(f"{2022 + yy_off}-{m:02d}"), np.nan) / base22) / np.nanmedian(ref)
            out[m] = float(val)
        eb[f] = out
    eb_df = pd.DataFrame(eb).T.rename(columns={11: "Nov-2022", 12: "Dec-2022", 1: "Jan-2023"})
    eb_df.index.name = "Product_Family"
    eb_df.round(3).to_csv(OUT / "early_buying_factors.csv")

    # ---------------- unconstrained: probable unlisted stockouts, imputation of missing ----------------
    unc = np.where(valid, U, np.nan).copy()
    method = np.array(g.pivot(index="P", columns=["SKU_ID", "Region"], values="unc_method").values, dtype=object)
    missing = in_grid & np.isnan(U)
    imp = np.round(np.where(off, 0.0, Eu_mean))
    # fallback where no neighbours: local series mean
    fb = np.nanmean(np.where(valid, U, np.nan), axis=0)[None, :] * np.ones((T, 1))
    imp = np.where(np.isnan(imp), fb, imp)
    unc[missing] = imp[missing]
    method[missing] = "imputed_missing"

    # ---------------- model target ----------------
    y = unc.copy()
    w = np.ones((T, N))
    why = np.full((T, N), "", dtype=object)
    repl = np.round(np.where(off, 0.0, Eu_mean))
    repl = np.where(np.isnan(repl), unc, repl)
    # (a) COVID / strike / Red Sea / MEA ramp : non-repeatable -> neutralise
    for eid in ("COVID-19", "STRIKE-NEXON", "REDSEA"):
        mk = (EVT == eid) & in_grid
        y[mk] = repl[mk]; w[mk] = 0; why[mk] = eid
    mk = (EVT == "MEA-RAMP") & in_grid
    w[mk] = 0; why[mk] = "MEA-RAMP"
    # (b) imputed cells are not observations: weight 0 (LatAm ERP-migration blanks are the largest group)
    mk = missing & in_grid
    w[mk] = 0
    mk2 = (EVT == "ERP-LATAM") & in_grid
    why[mk2] = "ERP-LATAM"
    # (c) early buying: deflate by family factor
    for f, row in eb_df.iterrows():
        sm = fam == f
        for lab, p in (("Nov-2022", P("2022-11")), ("Dec-2022", P("2022-12")), ("Jan-2023", P("2023-01"))):
            fct = row[lab]
            if not np.isfinite(fct) or fct <= 0:
                continue
            mk = sm & in_grid[pidx[p], :] & (EVT[pidx[p], :] == "EARLYBUY-2022")
            y[pidx[p], mk] = np.round(unc[pidx[p], mk] / fct)
            w[pidx[p], mk] = np.minimum(w[pidx[p], mk], 0.5); why[pidx[p], mk] = "EARLYBUY-2022"
    # (d) one-off spikes (real but not repeatable) & probable stockouts
    sp = spike & (why == "")
    y[sp] = repl[sp]; w[sp] = 0; why[sp] = "one-off order"

    # ---------------- helios structural break (kept, flagged) ----------------
    helios = (cust == "Helios Auto Parts") & (reg_a == "India")
    pre = [pidx[p] for p in pd.period_range("2025-03", "2025-08", freq="M")]
    post = [pidx[p] for p in pd.period_range("2025-09", "2026-10", freq="M")]
    hy = np.nansum(unc[:, helios], axis=1)
    step = hy[post].mean() / hy[pre].mean()
    ctl_h = ((cust != "Helios Auto Parts") & (reg_a == "India"))
    cy = np.nansum(unc[:, ctl_h], axis=1)
    step_did = step / (cy[post].mean() / cy[pre].mean())

    # ---------------- assemble outputs ----------------
    def melt(mat, name):
        return pd.DataFrame({"P": periods.repeat(N), "SKU_ID": np.tile(np.asarray(sku), T),
                             "Region": np.tile(reg_a, T), name: np.asarray(mat).reshape(-1)})
    base_df = melt(obs, "units_observed")
    for nm, mat in (("units_unconstrained", unc), ("units_model", y), ("train_weight", w), ("expected_units", Eu_mean),
                    ("cycle_p", pstep.astype(float)), ("cycle_off", off.astype(float))):
        base_df[nm] = melt(mat, nm)[nm].values
    base_df["event_id"] = melt(np.where(why == "", EVT, why).astype(object), "e")["e"].values
    base_df["unc_method"] = melt(method, "m")["m"].values
    base_df["flag_spike"] = melt(spike.astype(float), "x")["x"].values > 0
    base_df["flag_drop"] = melt(drop.astype(float), "x")["x"].values > 0
    # keep only grid cells
    keep = melt(in_grid.astype(float), "k")["k"].values > 0
    base_df = base_df[keep]
    out = g.drop(columns=["unc_method", "units_unconstrained"]).merge(
        base_df.drop(columns=["units_observed"]).rename(columns={"P": "P"}), on=["P", "SKU_ID", "Region"], how="left")
    out["unc_method"] = out["unc_method"].fillna("observed")
    out["Revenue_unconstrained_USD"] = (out.units_unconstrained * out.Unit_Price_USD_Clean).round(2)
    out.assign(P=out.P.astype(str)).drop(columns=["P"]).to_parquet(CLEAN / "demand_adjusted.parquet", index=False)

    # ---------------- anomaly register ----------------
    reg_rows = []
    def add(sub, atype, cls, reason, action, expected=None, conf="high"):
        if len(sub) == 0:
            return
        d = pd.DataFrame({"Period": sub.Period.values, "SKU_ID": sub.SKU_ID.values, "Region": sub.Region.values,
                          "Product_Family": sub.Product_Family.values, "Customer_Name": sub.Customer_Name.values,
                          "Sales_Channel": sub.Sales_Channel.values, "observed_units": sub.Units_Sold_Clean.values,
                          "adjusted_units": sub.units_unconstrained.values if atype != "Model-target adjustment" else sub.units_model.values,
                          "anomaly_type": atype, "classification": cls, "reason": reason, "action": action, "confidence": conf})
        reg_rows.append(d)
    o = out
    add(o[o.unc_method == "stockout_file_requested"], "Stockout (listed)", "real event (supply constraint)",
        "Supply-constrained month listed in inventory_stockouts.csv",
        "Demand = Requested_Units (unconstrained)")
    add(o[o.unc_method == "estimated_semiconductor_uplift"], "Stockout (unlisted, estimated)", "real event (supply constraint)",
        "Electrical Assemblies inside the Mar-2021..Sep-2022 semiconductor allocation; file lists only ~69% of rows",
        "Demand = shipped x monthly Requested/Shipped uplift from listed rows", conf="medium")
    add(o[(o.flag_drop == True) & (o.unc_method == "observed") & (o.event_id == "")], "Unexplained demand drop", "unknown (possible unlisted stockout)",
        "Units <=20% of the same-phase expectation with no calendar event or listed stockout", "Flagged only; demand unchanged (lower tail is naturally heavy)", conf="low")
    add(o[(o.unc_method == "imputed_missing") & (o.event_id != "ERP-LATAM")], "Missing value", "data gap",
        "Units missing in the ERP extract (not a zero, rule 3)", "Imputed from same-phase neighbours (0 in off-phase of an ordering cycle)", conf="medium")
    add(o[o.event_id == "COVID-19"], "COVID-19 demand shock", "real event (non-repeatable)",
        "Regional COVID-19 lockdown window (+3 months recovery) from events calendar", "Excluded from fit; value neutralised to expectation")
    add(o[o.event_id == "STRIKE-NEXON"], "Customer strike", "real event (non-repeatable)",
        "Labour strike at Nexon Motor Group European plants (Oct-Nov 2023): orders -80%, partial catch-up after", "Excluded from fit")
    add(o[o.event_id == "REDSEA"], "Logistics disruption (timing shift)", "real event (non-repeatable)",
        "Red Sea disruption: Export shipments to Europe/MEA -31% Jan-Feb, +32% Mar (catch-up); net ~0", "Excluded from fit")
    add(o[o.event_id == "MEA-RAMP"], "Market entry ramp-up", "structural change",
        "Middle East & Africa opened Jan-2022; volume ramps 15% -> 100% of mature level during 2022", "Weight 0 in fit; ramp kept in history")
    add(o[o.event_id == "ERP-LATAM"], "ERP migration data loss", "error (data loss)",
        "ERP migration in Latin America (Mar-May 2023): transactions not migrated, units blank", "Imputed from same-phase neighbours; weight 0", conf="medium")
    add(o[o.event_id == "EARLYBUY-2022"], "Early buying before 2023 price rise", "real event (non-repeatable)",
        "9% price increase announced 15-Nov-2022: pull-forward Nov/Dec, dip Jan", "Deflated by family factor; weight 0.5")
    add(o[o.event_id == "one-off order"], "One-off order (spike)", "real event (non-repeatable)",
        "Units > 3x same-phase median and > median + 6 robust SD, no calendar event", "Excluded from fit; neutralised to expectation", conf="medium")
    register = pd.concat(reg_rows, ignore_index=True)
    register.insert(0, "level", "point")

    # event-level register (aggregate impacts)
    ev = []
    def evrow(eid, atype, cls, scope, window, impact, reason, action):
        ev.append(dict(level="event", event_id=eid, anomaly_type=atype, classification=cls, scope=scope, window=window,
                       estimated_impact=impact, reason=reason, action=action))
    evrow("EA-SEMI", "Semiconductor shortage", "real event (supply constraint)", "Electrical Assemblies, all regions",
          "2021-03..2022-09", f"shipped ~{1 / uplift.uplift.mean():.0%} of requested", "Allocation below customer demand", "Unconstrained demand estimated")
    evrow("COVID-19", "Pandemic", "real event", "Region windows (+3m recovery)", "2020-02..2020-09", "-35% to -85% in lockdown months", "Lockdowns", "Excluded from fit")
    sl = (slice(pidx[P("2023-03")], pidx[P("2023-05")] + 1), reg_a == "Latin America")
    la_blank = float((np.isnan(U[sl[0]][:, sl[1]]) & in_grid[sl[0]][:, sl[1]]).sum() / in_grid[sl[0]][:, sl[1]].sum())
    evrow("ERP-LATAM", "ERP data loss", "error", "Latin America", "2023-03..2023-05", f"{la_blank:.0%} of rows have blank units (normal 0.6%); volumes of the rest unchanged",
          "Transactions not migrated", "Blank units imputed, weight 0")
    evrow("STRIKE-NEXON", "Customer strike", "real event", "Nexon Motor Group | Europe", "2023-10..2023-11", "-77% to -80%", "Strike", "Excluded from fit")
    evrow("REDSEA", "Logistics timing shift", "real event", "Export, Europe + MEA", "2024-01..2024-03", "-31%, -32%, +32% (catch-up)", "Shipping delays", "Excluded from fit")
    evrow("HELIOS-LINE", "Structural level shift", "real, permanent", "Helios Auto Parts | India", "2025-09..", f"x{step_did:.2f} vs peer customers in India", "Second assembly line", "Kept; level-shift flag as feature")
    evrow("MEA-RAMP", "Market entry", "structural", "Middle East & Africa", "2022-01..2022-12", "15% -> 100% of mature volume", "New region", "Weight 0 in 2022")
    for f, row in eb_df.iterrows():
        evrow("EARLYBUY-2022", "Early buying", "real event", f, "2022-11..2023-01",
              f"Nov x{row['Nov-2022']:.2f}, Dec x{row['Dec-2022']:.2f}, Jan x{row['Jan-2023']:.2f}", "9% price rise announced 15-Nov-2022", "Deflated")
    for e in ("Hannover Messe 2024-04", "CRM upgrade 2025-02", "Dealer conference India 2026-09", "New APAC sales director 2023-07", "Catalogue rebrand 2019-10"):
        evrow(e, "No measurable effect", "not an anomaly", "-", "-", "within normal variation", "Tested vs control / yoy", "Ignored")
    event_df = pd.DataFrame(ev)
    event_df.to_csv(OUT / "event_impacts.csv", index=False)

    # cycle changes
    sd = seg_df.sort_values(["SKU_ID", "Region", "t0"])
    chg = []
    for (s_, r_), d in sd.groupby(["SKU_ID", "Region"]):
        d = d.reset_index(drop=True)
        for i in range(1, len(d)):
            if (d.p[i], d.off[i]) != (d.p[i - 1], d.off[i - 1]) and d.p[i] != d.p[i - 1]:
                chg.append((s_, r_, d.start[i], d.cycle[i - 1], d.cycle[i]))
    cc = pd.DataFrame(chg, columns=["SKU_ID", "Region", "Period", "from_cycle", "to_cycle"])
    if len(cc):
        cc = cc.merge(g.drop_duplicates(["SKU_ID", "Region"])[["SKU_ID", "Region", "Product_Family", "Customer_Name", "Sales_Channel"]], on=["SKU_ID", "Region"])
        cc = cc.assign(level="point", anomaly_type="Ordering-cycle change", classification="real (customer behaviour)",
                       reason=cc.from_cycle + " -> " + cc.to_cycle, action="Forecast with the latest cycle; cycle features", confidence="medium")
        register = pd.concat([register, cc], ignore_index=True)
    gs = g.sort_values("P")
    gs["prev"] = gs.groupby(["SKU_ID", "Region"]).Customer_Name.shift()
    sw = gs[gs.prev.notna() & (gs.prev != gs.Customer_Name)]
    cust_chg = gs.groupby(["SKU_ID", "Region"]).Customer_Name.agg(lambda s: (s != s.shift()).sum() - 1)
    if len(sw):
        swr = pd.DataFrame({"level": "point", "Period": sw.Period.values, "SKU_ID": sw.SKU_ID.values, "Region": sw.Region.values,
                            "Product_Family": sw.Product_Family.values, "Customer_Name": sw.Customer_Name.values,
                            "Sales_Channel": sw.Sales_Channel.values, "anomaly_type": "Customer switch",
                            "classification": "real (account change)", "reason": (sw.prev + " -> " + sw.Customer_Name).values,
                            "action": "Level shift possible; use current customer for forecast", "confidence": "high"})
        register = pd.concat([register, swr], ignore_index=True)
    register = pd.concat([register, event_df], ignore_index=True)
    register.to_parquet(OUT / "anomaly_register.parquet", index=False)
    register.to_csv(OUT / "anomaly_register.csv", index=False)
    summ = dict(n_point=int((register.level == "point").sum()), cycle_changes=int(len(cc)), customer_switch_series=int((cust_chg > 0).sum()),
                helios_step_did=float(step_did), latam_blank_share=la_blank)
    pd.Series(summ).to_json(OUT / "anomaly_summary.json")
    return out, register, summ
