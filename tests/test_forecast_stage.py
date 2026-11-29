import sys, pandas as pd, numpy as np, pytest
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
SUB = ROOT / "outputs/submission_baseline.csv"
pytestmark = pytest.mark.skipif(not SUB.exists(), reason="run run_pipeline.py first")

def test_submission_format():
    s, t = pd.read_csv(SUB), pd.read_csv(ROOT / "data/raw/test.csv")
    assert list(s.columns) == ["Date", "SKU_ID", "Region", "Units_Sold_Forecast"] and len(s) == len(t)
    assert (s[["Date", "SKU_ID", "Region"]].values == t[["Date", "SKU_ID", "Region"]].values).all()
    assert s.Units_Sold_Forecast.notna().all() and (s.Units_Sold_Forecast >= 0).all()
    assert (s.Units_Sold_Forecast == s.Units_Sold_Forecast.round()).all()

def test_eol_rows_are_zero():
    s = pd.read_csv(SUB); m = pd.read_parquet(ROOT / "data/clean/clean_master.parquet").set_index("SKU_ID")
    x = s.merge(m[["EOL_Period"]], left_on="SKU_ID", right_index=True)
    x = x[x.EOL_Period.notna() & (x.EOL_Period != "NaT")]
    assert (x[x.Date > x.EOL_Period].Units_Sold_Forecast == 0).all() and (x.Date > x.EOL_Period).sum() == 156

def test_new_launches_forecast_positive_after_launch():
    s = pd.read_csv(SUB)
    for sku, start in (("PMP-020", "2027-06"), ("PTC-029", "2027-03"), ("THM-012", "2027-10")):
        assert s[(s.SKU_ID == sku) & (s.Date >= start)].Units_Sold_Forecast.sum() > 0

def test_cycle_aware_beats_naive_in_backtest():
    o = pd.read_csv(ROOT / "outputs/backtest_baselines_overall.csv").groupby("model").wape.mean()
    assert o["cycle_aware"] < o["seasonal_naive"] < o["level_x_si"]

def test_features_have_no_future_leakage():
    from src.baselines import load_matrices
    from src.features import build_frame
    d, Y, TRUTH, W, meta = load_matrices()
    master = pd.read_parquet(ROOT / "data/clean/clean_master.parquet"); macro = pd.read_parquet(ROOT / "data/clean/clean_macro.parquet")
    ext = pd.period_range(Y.index[0], "2028-05", freq="M")
    o = 60
    a = build_frame(Y, W, meta, master, macro, [o], horizons=[1, 12, 19], ext_periods=ext, with_target=False)
    Y2 = Y.copy(); Y2.iloc[o + 1:] = Y2.iloc[o + 1:] * 7 + 500
    b = build_frame(Y2, W, meta, master, macro, [o], horizons=[1, 12, 19], ext_periods=ext, with_target=False)
    cols = [c for c in a.columns if c not in ("y", "w")]
    pd.testing.assert_frame_equal(a[cols], b[cols], check_exact=False, rtol=1e-6)
