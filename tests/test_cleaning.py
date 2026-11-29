"""Run with: pytest -q  (requires data/clean from run_pipeline.py)."""
import pandas as pd, numpy as np, pytest, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from src.cleaning import norm_sku, parse_month, build_customer_map

G = ROOT / "data/clean/clean_sales.parquet"
pytestmark = pytest.mark.skipif(not G.exists(), reason="run run_pipeline.py first")

@pytest.fixture(scope="module")
def g(): return pd.read_parquet(G)

def test_sku_normalisation():
    assert norm_sku(" bss_7 ") == "BSS-007" and norm_sku("PTC053") == "PTC-053"

@pytest.mark.parametrize("s,e", [("2019-01", "2019-01"), ("01/2019", "2019-01"), ("Jan-2019", "2019-01"),
                                 ("2019/01", "2019-01"), ("2019-01-15", "2019-01"), ("Jan 2019", "2019-01")])
def test_date_formats(s, e): assert str(parse_month(s)) == e

def test_unique_key(g): assert not g.duplicated(["SKU_ID", "Region", "Period"]).any()
def test_no_negative_units(g): assert (g.Units_Sold_Clean.dropna() >= 0).all()
def test_six_regions_four_channels(g): assert g.Region.nunique() == 6 and g.Sales_Channel.nunique() == 4
def test_revenue_reconciles(g):
    x = g.dropna(subset=["Units_Sold_Clean"])
    assert ((x.Units_Sold_Clean * x.Unit_Price_USD_Clean - x.Revenue_USD_Clean).abs() < 0.02).all()
def test_missing_is_not_zero(g):
    assert g.loc[g.is_missing_row, "Units_Sold_Clean"].isna().all()
    assert g.Units_Sold_Clean.isna().sum() == g.is_missing_units.sum()
def test_price_same_across_regions(g):
    n = g.groupby(["SKU_ID", "Period"]).Unit_Price_USD_Clean.nunique()
    assert (n == 1).mean() > 0.999
def test_no_sales_outside_lifecycle(g):
    m = pd.read_parquet(ROOT / "data/clean/clean_master.parquet").set_index("SKU_ID")
    x = g[g.Units_Sold_Clean > 0].merge(m[["Launch_Period", "EOL_Period"]], left_on="SKU_ID", right_index=True)
    assert (x.Period >= x.Launch_Period).all()
    assert (x.EOL_Period.isna() | (x.EOL_Period == "NaT") | (x.Period <= x.EOL_Period)).all()
def test_dates_in_range(g): assert g.Period.min() == "2019-01" and g.Period.max() == "2026-10"
def test_customers_canonical(g): assert g.Customer_Name.nunique() == 12
def test_macro_clean():
    m = pd.read_parquet(ROOT / "data/clean/clean_macro.parquet")
    assert len(m) == 113 and not m.isna().any().any() and m.ISM_Manufacturing_PMI.min() > 30
    assert not m.Period.duplicated().any() and m.Auto_Production_YoY_Pct.iloc[:12].abs().max() > 0.5
def test_stockout_shipped_matches(g):
    s = g[g.in_stockout_file]
    assert (s.Units_Sold_Clean == pd.read_parquet(ROOT / "data/clean/clean_stockouts.parquet")
            .set_index(["SKU_ID", "Region", "Period"]).Shipped_Units.reindex(
        pd.MultiIndex.from_frame(s[["SKU_ID", "Region", "Period"]])).values).all()
