import sys, pandas as pd, numpy as np, pytest
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
SUB = ROOT / "outputs/submission.csv"
pytestmark = pytest.mark.skipif(not SUB.exists(), reason="run run_pipeline.py first")

def test_final_submission_format():
    s, t = pd.read_csv(SUB), pd.read_csv(ROOT / "data/raw/test.csv")
    assert list(s.columns) == ["Date", "SKU_ID", "Region", "Units_Sold_Forecast"] and len(s) == len(t)
    assert (s[["Date", "SKU_ID", "Region"]].values == t[["Date", "SKU_ID", "Region"]].values).all()
    assert s.Units_Sold_Forecast.notna().all() and (s.Units_Sold_Forecast >= 0).all() and s.Units_Sold_Forecast.dtype.kind == "i"

def test_eol_zero_in_final():
    s = pd.read_csv(SUB); m = pd.read_parquet(ROOT / "data/clean/clean_master.parquet").set_index("SKU_ID")
    x = s.merge(m[["EOL_Period"]], left_on="SKU_ID", right_index=True); x = x[x.EOL_Period.notna() & (x.EOL_Period != "NaT")]
    assert (x[x.Date > x.EOL_Period].Units_Sold_Forecast == 0).all()

def test_model_beats_baselines_in_backtest():
    s = pd.read_csv(ROOT / "outputs/backtest_summary.csv", index_col=0)
    assert s.loc["lightgbm", "wape"] < s.loc["cycle_aware", "wape"] - 0.02
    assert s.loc["blend_0.85", "wape"] <= s.loc["lightgbm", "wape"] + 0.002
    assert abs(s.loc["blend_0.85", "bias"]) < 0.03

def test_backtest_covers_all_origins_and_horizons():
    M = pd.read_csv(ROOT / "outputs/backtest_metrics.csv")
    assert set(M.origin) == {"2023-03", "2024-03", "2025-03"} and M.horizon.min() == 1 and M.horizon.max() == 19
    for c in ("model", "family", "region", "demand_class", "actual", "fc", "abs_err", "wape", "bias"): assert c in M

def test_no_target_or_time_proxy_features():
    from src.model import feature_list
    f = feature_list(pd.read_parquet(ROOT / "data/features/test_frame.parquet").columns)
    assert not {"y", "w", "year", "t_idx", "origin", "series_id"} & set(f)

def test_macro_findings():
    b = pd.read_csv(ROOT / "outputs/macro_leadlag_best.csv")
    x = b[(b.kind == "family") & (b.group == "Electrical Assemblies") & (b.indicator == "ISM_Manufacturing_PMI")].iloc[0]
    assert x.stable and 2 <= x.best_lag <= 4 and x.best_corr > 0.8
