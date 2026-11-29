from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
CLEAN = ROOT / "data" / "clean"
OUT = ROOT / "outputs"
for _d in (CLEAN, OUT, ROOT / "data" / "features"):  # fresh checkouts have no output folders
    _d.mkdir(parents=True, exist_ok=True)
TRAIN_END = "2026-10"
TEST_START, TEST_END = "2026-11", "2028-05"
# Annual list-price increases (events_calendar, effective 1 Jan)
PRICE_INC = {2019: .02, 2020: .02, 2021: .025, 2022: .05, 2023: .09, 2024: .045,
             2025: .037, 2026: .037, 2027: .045, 2028: .04}
SURCHARGE = {"start": "2022-07", "end": "2022-12", "factor": 1.06}
MEA_OPEN = "2022-01"
REGIONS = {"india": "India", "apac": "Asia Pacific", "asia pacific": "Asia Pacific",
           "asia-pacific": "Asia Pacific", "eu": "Europe", "europe": "Europe", "latam": "Latin America",
           "latin america": "Latin America", "latin-america": "Latin America", "north america": "North America",
           "n. america": "North America", "middle east and africa": "Middle East & Africa",
           "me&a": "Middle East & Africa", "mea": "Middle East & Africa", "middle east & africa": "Middle East & Africa"}
CHANNELS = {"direct oem": "Direct OEM", "direct-oem": "Direct OEM", "oem direct": "Direct OEM",
            "tier-1 distributor": "Tier-1 Distributor", "tier 1 distributor": "Tier-1 Distributor",
            "t1 distributor": "Tier-1 Distributor", "aftermarket": "Aftermarket", "after-market": "Aftermarket",
            "export": "Export"}
