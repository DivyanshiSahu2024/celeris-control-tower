"""Headless smoke test: every view renders without exceptions, with and without filters."""
import sys, pytest
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(not (ROOT / "outputs/forecast_final.parquet").exists(), reason="run run_pipeline.py first")
from streamlit.testing.v1 import AppTest

def _app():
    return AppTest.from_file(str(ROOT / "app/app.py"), default_timeout=180)

def _views(at):
    return list(at.sidebar.radio(key="view").options)

def test_all_views_render_unfiltered():
    at = _app().run(); assert not at.exception
    for v in _views(at):
        at.sidebar.radio(key="view").set_value(v).run()
        assert not at.exception, (v, [e.value for e in at.exception])

def test_all_views_render_filtered():
    at = _app().run()
    at.sidebar.multiselect(key="f_Product_Family").set_value(["Electrical Assemblies"]).run()
    at.sidebar.multiselect(key="f_Region").set_value(["Europe"]).run()
    for v in _views(at):
        at.sidebar.radio(key="view").set_value(v).run()
        assert not at.exception, (v, [e.value for e in at.exception])

def test_empty_selection_is_handled():
    at = _app().run()
    at.sidebar.multiselect(key="f_Product_Family").set_value(["Electrical Assemblies"]).run()
    sku = at.sidebar.multiselect(key="f_SKU_ID").options[0]
    at.sidebar.multiselect(key="f_SKU_ID").set_value([sku]).run()
    at.sidebar.multiselect(key="f_Region").set_value(["Europe"]).run()
    at.sidebar.multiselect(key="f_Customer_Name").set_value(["Nexon Motor Group"]).run()
    for v in _views(at)[:5]:
        at.sidebar.radio(key="view").set_value(v).run()
        assert not at.exception, (v, [e.value for e in at.exception])
