"""Cleaning pipeline: raw ERP extract -> one clean row per Date-SKU-Region.

Every correction is logged to a DQLog (file, issue type, rows affected, action).
Business rules referenced: R1 Date authoritative, R2 dedupe by latest Load_Timestamp,
R3 zero != missing, R4 prices per SKU / 1 Jan changes, R5 lifecycle bounds.
"""
import re
import difflib
import numpy as np
import pandas as pd
from .config import *  # noqa
from .dq import DQLog

TRAIN_F, MACRO_F, MASTER_F, STOCK_F = "train.csv", "macro_indicators.csv", "sku_master.csv", "inventory_stockouts.csv"
DATE_FORMATS = ("%Y-%m", "%Y/%m", "%Y-%m-%d", "%m/%Y", "%m-%Y", "%b %Y", "%b-%Y")


# ----------------------------------------------------------------- helpers
def norm_sku(s):
    s = str(s).strip().upper().replace("_", "-")
    m = re.match(r"^([A-Z]+)-?(\d+)$", s)
    return f"{m.group(1)}-{int(m.group(2)):03d}" if m else s


def parse_month(s):
    s = str(s).strip()
    for f in DATE_FORMATS:
        try:
            return pd.to_datetime(s, format=f).to_period("M")
        except (ValueError, TypeError):
            continue
    return pd.NaT


def _key(s):
    return re.sub(r"[^a-z]", "", s.lower().replace("inc.", ""))


def build_customer_map(names: pd.Series):
    """Map spelling variants (case, spacing, 'Inc.', typos) to canonical customer names."""
    counts = names.value_counts()
    # canonical = most frequent spellings that are properly cased and have no suffix/double spaces
    canon = [n for n in counts.index if n == n.strip() and "  " not in n and "Inc." not in n
             and n != n.upper() and counts[n] > 1500]
    ckeys = {_key(c): c for c in canon}
    mp = {}
    for n in counts.index:
        k = _key(n)
        if k in ckeys:
            mp[n] = ckeys[k]
        else:
            best = difflib.get_close_matches(k, list(ckeys), n=1, cutoff=0.8)
            mp[n] = ckeys[best[0]] if best else n
    return mp, canon


def _surcharge_mask(period):
    return (period >= pd.Period(SURCHARGE["start"], "M")) & (period <= pd.Period(SURCHARGE["end"], "M"))


# ----------------------------------------------------------------- master
def clean_master(dq: DQLog):
    sm = pd.read_csv(RAW / MASTER_F)
    sm["SKU_ID"] = sm.SKU_ID.map(norm_sku)
    sm["Launch_Period"] = pd.PeriodIndex(sm.Launch_Date, freq="M")
    sm["EOL_Period"] = pd.PeriodIndex(sm.EOL_Date.where(sm.EOL_Date.notna(), None), freq="M")
    return sm


# ----------------------------------------------------------------- train
def clean_train(dq: DQLog, master: pd.DataFrame):
    raw = pd.read_csv(RAW / TRAIN_F, dtype=str)
    n0 = len(raw)
    dq.summary["train_rows_raw"] = n0
    dq.summary["train_nulls_raw"] = raw.isna().sum().to_dict()
    df = raw.copy()

    # --- dates (R1) -------------------------------------------------------
    uniq = {d: parse_month(d) for d in df.Date.unique()}
    df["Period"] = df.Date.map(uniq)
    dq.add(TRAIN_F, "Non-ISO date format", (~df.Date.str.fullmatch(r"\d{4}-\d{2}")).sum(),
           "Parsed 7 formats into YYYY-MM")
    df["Load_TS"] = pd.to_datetime(df.Load_Timestamp)
    expected = df.Load_TS.dt.to_period("M") - 1  # warehouse loads the month after the delivery month
    bad_date = (df.Period != expected)
    dq.add(TRAIN_F, "Impossible Date (e.g. year 2062)", bad_date.sum(),
           "Replaced by Load_Timestamp month - 1 (loads always occur 1 month after Date)")
    df.loc[bad_date, "Period"] = expected[bad_date]
    y, m = pd.to_numeric(df.Year), pd.to_numeric(df.Month)
    dq.add(TRAIN_F, "Year disagrees with Date", (y != df.Period.dt.year).sum(), "Recomputed from Date (rule 1)")
    dq.add(TRAIN_F, "Month disagrees with Date", (m != df.Period.dt.month).sum(), "Recomputed from Date (rule 1)")
    df["Year"], df["Month"] = df.Period.dt.year, df.Period.dt.month

    # --- labels -----------------------------------------------------------
    sku_n = df.SKU_ID.map(norm_sku)
    dq.add(TRAIN_F, "SKU_ID format variants", (sku_n != df.SKU_ID).sum(), "Normalised to AAA-NNN")
    df["SKU_ID"] = sku_n
    unk = ~df.SKU_ID.isin(master.SKU_ID)
    dq.add(TRAIN_F, "SKU not in master", unk.sum(), "Rows dropped", note="none expected")
    df = df[~unk]

    reg = df.Region.str.strip().str.lower().map(REGIONS)
    dq.add(TRAIN_F, "Region label variants", (reg.notna() & (reg != df.Region)).sum(), "Mapped to 6 canonical regions")
    df["Region"] = reg
    ch = df.Sales_Channel.str.strip().str.lower().map(CHANNELS)
    dq.add(TRAIN_F, "Sales_Channel label variants", (ch != df.Sales_Channel).sum(), "Mapped to 4 canonical channels")
    df["Sales_Channel"] = ch

    cmap, canon = build_customer_map(df.Customer_Name)
    cust = df.Customer_Name.map(cmap)
    dq.add(TRAIN_F, "Customer_Name variants/typos", (cust != df.Customer_Name).sum(),
           f"Mapped to {len(canon)} canonical customers (case/spacing/'Inc.'/typos)")
    df["Customer_Name"] = cust

    # hierarchy from master (family/description) and family->BU majority (master BU contradicts transactions)
    mm = master.set_index("SKU_ID")
    fam_missing = df.Product_Family.isna()
    dq.add(TRAIN_F, "Missing Product_Family", fam_missing.sum(), "Filled from sku_master")
    df["Product_Family"] = df.SKU_ID.map(mm.Product_Family)
    dq.add(TRAIN_F, "Missing SKU_Description", df.SKU_Description.isna().sum(), "Filled from sku_master")
    df["SKU_Description"] = df.SKU_ID.map(mm.SKU_Description)
    fam_bu = (df.groupby("Product_Family").Business_Unit.agg(lambda s: s.value_counts().index[0]))
    bu_new = df.Product_Family.map(fam_bu)
    dq.add(TRAIN_F, "Business_Unit contradicts sku_master", (df.Business_Unit != df.SKU_ID.map(mm.Business_Unit)).sum(),
           "Used family->BU mapping from transactions (each family has exactly one BU); master row(s) wrong",
           category="master-data conflict", note="e.g. PMP-004")
    df["Business_Unit"] = bu_new

    # --- duplicates (R2) --------------------------------------------------
    df["Row_Order"] = np.arange(len(df))
    dup_mask = df.Record_ID.duplicated(keep=False)
    value_cols = ["Units_Sold", "Unit_Price_USD", "Revenue_USD"]
    conflicting = df[dup_mask].groupby("Record_ID")[value_cols].nunique(dropna=False).gt(1).any(axis=1).sum()
    dq.add(TRAIN_F, "Duplicate Record_ID (double load)", df.Record_ID.duplicated().sum(),
           "Kept row with latest Load_Timestamp (rule 2)", note=f"{conflicting} pairs had differing values")
    df = df.sort_values(["Load_TS", "Row_Order"]).drop_duplicates("Record_ID", keep="last")

    # --- numeric parsing --------------------------------------------------
    u_raw = df.Units_Sold
    dq.add(TRAIN_F, "Units with thousands separator", u_raw.str.contains(",", na=False).sum(), "Parsed numerically")
    dq.add(TRAIN_F, "Units placeholder '-'", (u_raw == "-").sum(), "Treated as missing (not zero)")
    df["U"] = pd.to_numeric(u_raw.str.replace(",", "", regex=False), errors="coerce")
    df["P"] = pd.to_numeric(df.Unit_Price_USD)
    df["R"] = pd.to_numeric(df.Revenue_USD)
    dq.add(TRAIN_F, "Missing Units_Sold", df.U.isna().sum(), "Recovered from Revenue/price where possible, else marked missing")
    dq.add(TRAIN_F, "Missing Revenue_USD", df.R.isna().sum(), "Recomputed as Units x price")

    # --- region recovery --------------------------------------------------
    df = recover_region(df, dq)

    # --- price table (R4) -------------------------------------------------
    df = build_prices_and_fix(df, dq)

    df["Units_Sold_Clean"] = df.U
    df["Revenue_USD_Clean"] = np.where(df.U.notna(), (df.U * df.P).round(2), np.nan)
    keep = ["Record_ID", "Period", "SKU_ID", "Region", "Customer_Name", "Sales_Channel", "Product_Family",
            "Business_Unit", "SKU_Description", "Units_Sold_Clean", "P", "Revenue_USD_Clean", "fix_tags"]
    df = df[keep].rename(columns={"P": "Unit_Price_USD_Clean"})
    return df


def recover_region(df, dq):
    miss = df[df.Region.isna()]
    if miss.empty:
        return df
    known = df[df.Region.notna()]
    key_known = set(zip(known.SKU_ID, known.Period, known.Region))
    combo = known.groupby(["SKU_ID", "Region"]).agg(ch=("Sales_Channel", lambda s: set(s)),
                                                   cu=("Customer_Name", lambda s: set(s))).to_dict("index")
    fixed = {}
    for idx, r in miss.iterrows():
        cands = []
        for (s, reg), v in combo.items():
            if s != r.SKU_ID or r.Sales_Channel not in v["ch"] or r.Customer_Name not in v["cu"]:
                continue
            if (r.SKU_ID, r.Period, reg) in key_known:
                continue
            if reg == "Middle East & Africa" and r.Period < pd.Period(MEA_OPEN, "M"):
                continue
            cands.append(reg)
        if len(cands) == 1:
            fixed[idx] = cands[0]
    df.loc[list(fixed), "Region"] = pd.Series(fixed)
    dq.add(TRAIN_F, "Missing Region", len(miss),
           f"Recovered {len(fixed)} by matching SKU+channel+customer to the one region with no row that month",
           note=f"{len(miss) - len(fixed)} unresolved -> dropped from SKU-Region series (kept in totals audit)")
    unresolved = df.Region.isna()
    df.attrs["unresolved_region_rows"] = int(unresolved.sum())
    return df[~unresolved]


def build_prices_and_fix(df, dq):
    df = df.copy()
    df["yr"] = df.Period.dt.year
    sur = _surcharge_mask(df.Period)
    # list price per SKU-year: modal observed price excluding surcharge months and obviously scaled prices
    cand = df[(df.P > 0) & ~sur]
    lp = cand.groupby(["SKU_ID", "yr"]).P.agg(lambda g: g.round(2).value_counts().index[0]).unstack()
    # SKU-years observed only inside the 2022 surcharge window: list = modal surcharged price / 1.06
    surc = df[(df.P > 0) & sur & (df.P < 5e4)]
    sl = (surc.groupby(["SKU_ID", "yr"]).P.agg(lambda g: g.round(2).value_counts().index[0]) / SURCHARGE["factor"]).round(2)
    sl = sl.unstack().reindex(index=lp.index, columns=lp.columns)
    lp = lp.fillna(sl)
    # fill gaps using neighbouring year x announced increases
    years = list(range(2019, 2029))
    lp = lp.reindex(columns=years)
    for _ in range(3):
        for yv in years:
            prev, nxt = yv - 1, yv + 1
            if prev in lp:
                lp[yv] = lp[yv].fillna(lp[prev] * (1 + PRICE_INC[yv]))
        for yv in reversed(years):
            if yv + 1 in lp:
                lp[yv] = lp[yv].fillna(lp[yv + 1] / (1 + PRICE_INC[yv + 1]))
    lp = lp.round(2)
    lp.to_csv(CLEAN / "price_list_by_sku_year.csv")
    L = pd.Series([lp.at[s, y] for s, y in zip(df.SKU_ID, df.yr)], index=df.index)
    E = (L * np.where(sur, SURCHARGE["factor"], 1.0))
    ratio = df.P / E
    tags = pd.Series("", index=df.index)

    def tag(mask, name):
        nonlocal tags
        tags = tags.where(~mask, tags + name + ";")

    # ---- price-scale errors
    is_zero = df.P == 0
    is_cents = (ratio / 100 - 1).abs() < .01
    is_x10 = (ratio / 10 - 1).abs() < .01
    is_eur = ((ratio / 0.89 - 1).abs() < .015)
    df["P0"] = df.P
    dq.add(TRAIN_F, "Price in cents (x100)", is_cents.sum(), "Price / 100; revenue was already USD")
    df.loc[is_cents, "P"] = df.P[is_cents] / 100
    dq.add(TRAIN_F, "Price in EUR (Europe Direct OEM, Q1 2022; ~0.89x list)", is_eur.sum(),
           "Replaced by USD list price; revenue recomputed", note="currency mistake")
    df.loc[is_eur, "P"] = E[is_eur]
    n10 = is_x10 & df.U.notna()
    dq.add(TRAIN_F, "Unit-of-measure error: India Aftermarket H2 2021 sold in 10-packs (price x10, units /10)",
           is_x10.sum(), "Units x10, price /10; revenue unchanged", note="unit mistake")
    df.loc[is_x10, "P"] = df.P[is_x10] / 10
    df.loc[n10, "U"] = df.U[n10] * 10
    dq.add(TRAIN_F, "Zero price with non-zero/missing units", (is_zero & (df.U != 0)).sum(),
           "Price restored from list-price table")
    df.loc[is_zero & (df.U != 0), "P"] = E[is_zero & (df.U != 0)]
    dq.add(TRAIN_F, "Zero-order rows carry price 0 (price is per SKU, rule 4)", (is_zero & (df.U == 0)).sum(),
           "Price set to list price; units and revenue stay 0 (zero = no order)", category="inconsistency")
    df.loc[is_zero & (df.U == 0), "P"] = E[is_zero & (df.U == 0)]
    tag(is_cents, "price_cents"); tag(is_eur, "price_eur"); tag(is_x10, "uom_x10"); tag(is_zero & (df.U != 0), "price_missing")
    trusted_R = ~is_eur & ~is_zero & df.R.notna()  # revenue in USD and consistent with the (restored) price
    df.loc[is_x10 | is_cents, "R"] = df.R  # unchanged

    # ---- units / revenue reconciliation
    typ = df[(df.U > 0)].groupby(["SKU_ID", "Region"]).U.median()
    typ_i = pd.Series([typ.get((s, r), np.nan) for s, r in zip(df.SKU_ID, df.Region)], index=df.index)
    ok_price = (df.P / E - 1).abs() < 0.005
    chk = trusted_R & df.U.notna() & (df.P > 0) & ok_price
    imp = df.R / df.P
    mism = chk & ((df.U * df.P - df.R).abs() > max(1.0, 0))
    f = df.U / imp
    u_big = mism & (((f - 10).abs() < .5) | ((f - 100).abs() < 5))
    r_big = mism & ((f - 0.1).abs() < .02)
    other = mism & ~u_big & ~r_big
    dq.add(TRAIN_F, "Units inflated x10/x100 (units x price != revenue)", u_big.sum(), "Units = Revenue/price", note="unit mistake")
    df.loc[u_big, "U"] = imp[u_big].round()
    dq.add(TRAIN_F, "Revenue inflated x10", r_big.sum(), "Revenue recomputed = Units x price")
    # remaining non-reconciling rows: if Revenue/price is a whole number the units were corrupted, otherwise
    # the revenue was (true revenue is always units x price, so true Revenue/price is an integer)
    frac = (imp - imp.round()).abs()
    use_imp = other & (frac < 0.02)
    dq.add(TRAIN_F, "Units x price != revenue (other)", other.sum(),
           f"Units = Revenue/price where that is a whole number ({int(use_imp.sum())} rows), else revenue recomputed = units x price",
           category="error")
    df.loc[use_imp, "U"] = imp[use_imp].round()
    tag(u_big, "units_fix"); tag(r_big, "rev_fix"); tag(other, "recon_other")

    # ---- missing units recovered from revenue
    rec = df.U.isna() & trusted_R & (df.R > 0) & (df.P > 0)
    dq.add(TRAIN_F, "Missing units recovered from revenue/price", rec.sum(), "Units = round(Revenue/price)")
    df.loc[rec, "U"] = (df.R / df.P)[rec].round()
    tag(rec, "units_from_rev")
    # explicit "0" revenue and missing units cannot be told apart from absent data -> remain missing
    still = df.U.isna()
    dq.add(TRAIN_F, "Units still missing after recovery", still.sum(),
           "Left missing (NOT zero, rule 3); imputed later as demand estimate", category="missing")

    # ---- negatives
    neg = df.U < 0
    dq.add(TRAIN_F, "Negative units (sign error)", neg.sum(), "Absolute value; magnitudes match series level")
    df.loc[neg, "U"] = df.U[neg].abs()
    tag(neg, "sign_fix")
    df["fix_tags"] = tags.str.rstrip(";")
    return df.drop(columns=["P0"])


# ----------------------------------------------------------------- macro
def clean_macro(dq: DQLog):
    m = pd.read_csv(RAW / MACRO_F)
    dq.summary["macro_rows_raw"] = len(m)
    dup = m.Date.duplicated(keep=False)
    dq.add(MACRO_F, "Duplicate month (conflicting values)", m.Date.duplicated().sum(),
           "Kept the later row (consistent with latest-load rule); both rows were plausible")
    m = m.drop_duplicates("Date", keep="last").reset_index(drop=True)
    m["Period"] = pd.PeriodIndex(m.Date, freq="M")
    m["Year"], m["Month"] = m.Period.dt.year, m.Period.dt.month
    # unit error: 2019 auto production stored as fraction instead of percent
    frac = (m.Year == 2019)
    dq.add(MACRO_F, "Unit error: Auto_Production_YoY_Pct as fraction in 2019", frac.sum(), "x100 (percent)")
    m.loc[frac, "Auto_Production_YoY_Pct"] *= 100
    # decimal-shift outlier in PMI
    num = [c for c in m.columns if c not in ("Date", "Year", "Month", "Period")]
    pmi = m.ISM_Manufacturing_PMI
    shift = pmi < 15
    dq.add(MACRO_F, "Decimal-shift outlier (PMI 4.79 vs ~47)", shift.sum(), "x10", note="neighbours 47.2/46.1")
    m.loc[shift, "ISM_Manufacturing_PMI"] *= 10
    nmiss = m[num].isna().sum().sum()
    dq.add(MACRO_F, "Missing indicator values", nmiss, "Linear interpolation between neighbouring months")
    m[num] = m[num].interpolate(limit_direction="both")
    m["is_forecast_window"] = m.Period >= pd.Period(TEST_START, "M")
    return m[["Date", "Period", "Year", "Month"] + num + ["is_forecast_window"]]


# ----------------------------------------------------------------- stockouts
def clean_stockouts(dq: DQLog):
    s = pd.read_csv(STOCK_F if False else RAW / STOCK_F)
    s["SKU_ID"] = s.SKU_ID.map(norm_sku)
    s["Period"] = pd.PeriodIndex(s.Date, freq="M")
    ident = s.Requested_Units + s.Carried_In_Units - s.Shipped_Units - s.Backordered_Units - s.Lost_Units
    dq.add(STOCK_F, "Identity Requested+Carried-Shipped-Backordered-Lost != 0", (ident != 0).sum(), "Flagged")
    dq.add(STOCK_F, "Zero requested and carried units", ((s.Requested_Units == 0) & (s.Carried_In_Units == 0)).sum(),
           "Kept; not informative", category="note")
    dq.summary["stockout_rows"] = len(s)
    return s


# ----------------------------------------------------------------- grid
def build_grid(tx, master, stock, dq: DQLog):
    test = pd.read_csv(RAW / "test.csv")
    test["Period"] = pd.PeriodIndex(test.Date, freq="M")

    # one row per Date-SKU-Region
    dupkey = tx.duplicated(["SKU_ID", "Region", "Period"], keep=False)
    dq.add(TRAIN_F, "Multiple rows for same Date-SKU-Region after id-dedupe", dupkey.sum(),
           "Summed units (distinct Record_IDs, same key)", category="error")
    agg = tx.groupby(["SKU_ID", "Region", "Period"], as_index=False).agg(
        Units_Sold_Clean=("Units_Sold_Clean", lambda s: s.sum(min_count=1)),
        Revenue_USD_Clean=("Revenue_USD_Clean", lambda s: s.sum(min_count=1)),
        Unit_Price_USD_Clean=("Unit_Price_USD_Clean", "max"),
        Customer_Name=("Customer_Name", "first"), Sales_Channel=("Sales_Channel", "first"),
        fix_tags=("fix_tags", lambda s: ";".join(sorted(set(";".join(s).split(";")) - {""}))))

    # lifecycle window (R5); master contradicting transactions is fixed in favour of transactions
    sm = master.set_index("SKU_ID")
    first_sale = agg[agg.Units_Sold_Clean > 0].groupby("SKU_ID").Period.min()
    launch = sm.Launch_Period.copy()
    early = first_sale[first_sale < launch.reindex(first_sale.index)]
    dq.add(MASTER_F, "Launch_Date later than first sale", len(early),
           "Launch moved back to first observed sale month", category="master-data conflict",
           note=", ".join(early.index))
    launch.loc[early.index] = early
    eol = sm.EOL_Period
    after_eol = agg.merge(eol.rename("EOL"), left_on="SKU_ID", right_index=True)
    dq.add(MASTER_F, "Sales after EOL_Date", ((after_eol.Period > after_eol.EOL) & (after_eol.Units_Sold_Clean > 0)).sum(),
           "None found")

    combos = pd.concat([agg[["SKU_ID", "Region"]], test[["SKU_ID", "Region"]]]).drop_duplicates()
    first_obs = agg.groupby(["SKU_ID", "Region"]).Period.min().rename("first_obs")
    combos = combos.merge(first_obs, on=["SKU_ID", "Region"], how="left")
    t0, t1 = pd.Period("2019-01", "M"), pd.Period(TRAIN_END, "M")
    rows = []
    for r in combos.itertuples():
        start = max(t0, launch[r.SKU_ID])
        if r.Region == "Middle East & Africa":
            start = max(start, pd.Period(MEA_OPEN, "M"))
        end = t1 if pd.isna(eol[r.SKU_ID]) else min(t1, eol[r.SKU_ID])
        if start > end:
            continue
        for p in pd.period_range(start, end, freq="M"):
            rows.append((r.SKU_ID, r.Region, p))
    grid = pd.DataFrame(rows, columns=["SKU_ID", "Region", "Period"])
    g = grid.merge(agg, on=["SKU_ID", "Region", "Period"], how="left")

    # rows outside the window (explicit rows kept? e.g. zero rows before launch) are reported
    outside = len(agg) - g.Units_Sold_Clean.notna().sum() - g.Units_Sold_Clean.isna().sum() * 0
    inwin = agg.merge(grid, on=["SKU_ID", "Region", "Period"], how="inner")
    dq.add(TRAIN_F, "Rows outside lifecycle window (zero rows before launch/after EOL)", len(agg) - len(inwin),
           "Dropped (rule 5)")

    # missing row vs zero (R3)
    g["row_present"] = g.Units_Sold_Clean.notna() | g.fix_tags.notna() | g.Customer_Name.notna()
    g["is_missing_row"] = ~g.row_present
    g["is_missing_units"] = g.Units_Sold_Clean.isna()
    dq.add(TRAIN_F, "Missing rows inside lifecycle window (not zero)", g.is_missing_row.sum(),
           "Kept as missing (NaN) in the grid; imputed in the anomaly stage, never set to 0",
           category="missing")
    # channel/customer: fill within combo
    g = g.sort_values(["SKU_ID", "Region", "Period"])
    for c in ["Sales_Channel", "Customer_Name"]:
        g[c] = g.groupby(["SKU_ID", "Region"])[c].transform(lambda s: s.ffill().bfill())
    g = g.merge(master[["SKU_ID", "Product_Family", "Business_Unit", "SKU_Description", "Size_Class",
                        "Powertrain_Application", "Lifecycle_Status"]], on="SKU_ID", how="left")
    # price for missing rows from list table
    lp = pd.read_csv(CLEAN / "price_list_by_sku_year.csv", index_col=0)
    sur = _surcharge_mask(g.Period)
    base = np.array([lp.at[s, str(y)] if str(y) in lp.columns else np.nan for s, y in zip(g.SKU_ID, g.Period.dt.year)]) \
        if False else np.array([lp.at[s, str(p.year)] for s, p in zip(g.SKU_ID, g.Period)])
    g["List_Price_USD"] = base * np.where(sur, SURCHARGE["factor"], 1.0)
    g["List_Price_USD"] = g.List_Price_USD.round(2)
    g["Unit_Price_USD_Clean"] = g.Unit_Price_USD_Clean.fillna(g.List_Price_USD).round(2)
    g["fix_tags"] = g.fix_tags.fillna("")
    # --- stockouts file is the system of record for Shipped_Units (= Units_Sold) in the months it lists
    sk = stock.set_index(["SKU_ID", "Region", "Period"]).Shipped_Units
    idx = pd.MultiIndex.from_frame(g[["SKU_ID", "Region", "Period"]])
    shipped = pd.Series(sk.reindex(idx).values, index=g.index)
    has = shipped.notna()
    diff = has & g.Units_Sold_Clean.notna() & (g.Units_Sold_Clean != shipped)
    fill = has & g.Units_Sold_Clean.isna()
    dq.add(STOCK_F, "Cleaned units differ from Shipped_Units (mostly 10-pack rounding)", diff.sum(),
           "Units_Sold set to Shipped_Units (file defines what train should show)")
    dq.add(STOCK_F, "Missing Units/row recovered from Shipped_Units", fill.sum(), "Units_Sold = Shipped_Units")
    g.loc[diff | fill, "Units_Sold_Clean"] = shipped[diff | fill]
    g.loc[diff | fill, "fix_tags"] = (g.fix_tags[diff | fill] + ";stock_shipped").str.strip(";")
    g["is_missing_row"] = g.is_missing_row & ~fill
    g["is_missing_units"] = g.Units_Sold_Clean.isna()
    g["Revenue_USD_Clean"] = np.where(g.Units_Sold_Clean.notna(), (g.Units_Sold_Clean * g.Unit_Price_USD_Clean).round(2), np.nan)
    # stockout flag from the file (incomplete -> detection of unlisted stockouts happens in the anomaly stage)
    g = g.merge(stock[["SKU_ID", "Region", "Period", "Requested_Units", "Carried_In_Units", "Backordered_Units",
                       "Lost_Units", "Stockout_Days", "Reason"]], on=["SKU_ID", "Region", "Period"], how="left")
    g["in_stockout_file"] = g.Requested_Units.notna()
    g["Date"] = g.Period.astype(str)
    return g.drop(columns=["row_present"]), test, launch


def run_cleaning():
    dq = DQLog()
    master = clean_master(dq)
    tx = clean_train(dq, master)
    macro = clean_macro(dq)
    stock = clean_stockouts(dq)
    grid, test, launch = build_grid(tx, master, stock, dq)
    # persist
    CLEAN.mkdir(parents=True, exist_ok=True)
    tx.assign(Period=tx.Period.astype(str)).to_parquet(CLEAN / "clean_transactions.parquet", index=False)
    grid.assign(Period=grid.Period.astype(str)).to_parquet(CLEAN / "clean_sales.parquet", index=False)
    macro.assign(Period=macro.Period.astype(str)).to_parquet(CLEAN / "clean_macro.parquet", index=False)
    stock.assign(Period=stock.Period.astype(str)).to_parquet(CLEAN / "clean_stockouts.parquet", index=False)
    m2 = master.assign(Launch_Period=launch.reindex(master.SKU_ID).astype(str).values,
                       EOL_Period=master.EOL_Period.astype(str))
    m2.to_parquet(CLEAN / "clean_master.parquet", index=False)
    raw = pd.read_csv(RAW / TRAIN_F, dtype=str)
    dq.summary.update(dict(
        clean_tx_rows=len(tx), grid_rows=len(grid),
        before_after={
            "distinct_region_labels": [int(raw.Region.nunique()), int(grid.Region.nunique())],
            "distinct_channel_labels": [int(raw.Sales_Channel.nunique()), int(grid.Sales_Channel.nunique())],
            "distinct_sku_strings": [int(raw.SKU_ID.nunique()), int(grid.SKU_ID.nunique())],
            "distinct_customer_strings": [int(raw.Customer_Name.nunique()), int(tx.Customer_Name.nunique())],
            "distinct_date_formats": [int(raw.Date.str.replace(r"\d", "9", regex=True).str.replace(r"[A-Za-z]{3}", "Mon", regex=True).nunique()), 1],
            "duplicate_record_ids": [int(raw.Record_ID.duplicated().sum()), 0],
            "negative_units": [int((pd.to_numeric(raw.Units_Sold.str.replace(",", "", regex=False), errors="coerce") < 0).sum()), int((grid.Units_Sold_Clean < 0).sum())],
            "missing_units": [int(raw.Units_Sold.isna().sum() + (raw.Units_Sold == "-").sum()), int(grid.Units_Sold_Clean.isna().sum())],
            "rows": [len(raw), len(grid)],
        }))
    dq.save(OUT / "dq_report.csv", OUT / "dq_report.json")
    return dq, grid, tx, macro, stock
