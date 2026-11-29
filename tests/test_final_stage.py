import sys, pandas as pd, numpy as np, pytest
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
F = ROOT / "outputs/forecast_final.parquet"
pytestmark = pytest.mark.skipif(not F.exists(), reason="run run_pipeline.py first")

@pytest.fixture(scope="module")
def f(): return pd.read_parquet(F)
@pytest.fixture(scope="module")
def H(): return pd.read_parquet(ROOT / "outputs/forecast_hierarchy.parquet")

def test_matches_test_rows_and_submission(f):
    t = pd.read_csv(ROOT / "data/raw/test.csv"); s = pd.read_csv(ROOT / "outputs/submission.csv")
    assert len(f) == len(t) == len(s) and (f[["Date", "SKU_ID", "Region"]].values == t[["Date", "SKU_ID", "Region"]].values).all()
    assert (s.Units_Sold_Forecast.values == f.Units_Sold_Forecast.values).all()

def test_interval_ordering(f):
    assert ((f.units_p10 <= f.units_p50) & (f.units_p50 <= f.units_p90)).all()
    assert ((f.units_p10 <= f.Units_Sold_Forecast) & (f.Units_Sold_Forecast <= f.units_p90)).all() and (f.units_p10 >= 0).all()

def test_hierarchy_is_coherent(f, H):
    tot = f.groupby("Date").Units_Sold_Forecast.sum(); rev = f.groupby("Date").revenue_point.sum()
    for lv in ("total", "family", "region", "channel", "business_unit", "family_region"):
        h = H[H.level == lv].groupby("Date")[["units_point", "revenue_point"]].sum()
        assert (h.units_point == tot).all() and np.allclose(h.revenue_point, rev)

def test_revenue_equals_units_times_price(f):
    assert np.allclose(f.revenue_point, (f.Units_Sold_Forecast * f.unit_price_usd).round(2), atol=0.01)
    assert (f.unit_price_usd > 0).all()

def test_new_launch_ramp_and_eol(f):
    x = f[f.SKU_ID == "PMP-020"].groupby("Date").Units_Sold_Forecast.sum()
    assert x[x.index < "2027-06"].sum() == 0 and x["2027-06"] < x["2027-09"] and x["2027-09"] > 0
    assert f[(f.SKU_ID == "PMP-003") & (f.Date > "2027-08")].Units_Sold_Forecast.sum() == 0

def test_events_applied(f):
    assert (f.note == "Orion retooling shutdown x0.22").sum() == 124
    assert f.note.str.contains("predecessor overlap").sum() > 0

def test_interval_coverage_out_of_sample():
    r = pd.read_csv(ROOT / "outputs/interval_calibration_loo.csv")
    assert r.cov_p10_p90.between(0.77, 0.85).all()
