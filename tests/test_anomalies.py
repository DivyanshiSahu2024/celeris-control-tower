import sys, pandas as pd, numpy as np, pytest
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
F = ROOT / "data/clean/demand_adjusted.parquet"
pytestmark = pytest.mark.skipif(not F.exists(), reason="run run_pipeline.py first")

@pytest.fixture(scope="module")
def d(): return pd.read_parquet(F)

def test_no_missing_model_target(d): assert d.units_unconstrained.notna().all() and d.units_model.notna().all()
def test_non_negative(d): assert (d.units_unconstrained >= 0).all() and (d.units_model >= 0).all()
def test_unique_key(d): assert not d.duplicated(["SKU_ID", "Region", "Period"]).any()
def test_stockout_rows_use_requested(d):
    s = d[d.in_stockout_file]; assert (s.units_unconstrained == s.Requested_Units).all()
def test_shipped_never_exceeds_requested_plus_carried(d):
    s = d[d.in_stockout_file & d.Units_Sold_Clean.notna()]
    assert (s.Units_Sold_Clean <= s.Requested_Units + s.Carried_In_Units).all()
def test_imputed_cells_have_zero_weight(d): assert (d.loc[d.unc_method == "imputed_missing", "train_weight"] == 0).all()
def test_missing_never_zero_filled(d):
    m = d[(d.unc_method == "imputed_missing") & (d.cycle_off == 0)]; assert (m.units_unconstrained > 0).mean() > 0.7
def test_ea_shortage_corrected(d):
    ea = d[(d.Product_Family == "Electrical Assemblies") & d.Period.between("2021-03", "2022-09")]
    assert ea.units_unconstrained.sum() > 1.25 * ea.Units_Sold_Clean.sum()
def test_covid_neutralised(d):
    c = d[d.event_id == "COVID-19"]; assert len(c) > 5000 and (c.train_weight == 0).all()
def test_register_schema():
    r = pd.read_parquet(ROOT / "outputs/anomaly_register.parquet")
    for c in ("level", "anomaly_type", "classification", "reason", "action"): assert c in r
    assert {"point", "event"} <= set(r.level)
    assert r[r.level == "point"][["Period", "SKU_ID", "Region"]].notna().all().all()
def test_errors_and_events_separated():
    r = pd.read_parquet(ROOT / "outputs/anomaly_register.parquet")
    assert r.loc[r.anomaly_type == "ERP migration data loss", "classification"].str.startswith("error").all()
    assert r.loc[r.anomaly_type == "COVID-19 demand shock", "classification"].str.startswith("real").all()
