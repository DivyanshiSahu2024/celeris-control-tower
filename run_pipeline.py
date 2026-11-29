"""One-command pipeline: python run_pipeline.py
raw -> clean -> anomalies/unconstrained demand -> baselines -> features -> macro lead/lag -> global model backtest -> interval calibration -> final forecast + hierarchy.
(dashboard stages are added later)"""
import time
from src.cleaning import run_cleaning
from src.anomalies import run_anomalies
from src.baselines import run_baselines, make_forecast, write_submission
from src.features import run_features
from src.macro_analysis import run_macro_analysis
from src.model import run_model
from src.uncertainty import run_uncertainty
from src.final import run_final
from src.config import OUT


def baselines_stage():
    run_baselines()
    out, _ = make_forecast("cycle_aware")
    write_submission(OUT / "submission_baseline.csv", out)


STAGES = [("cleaning", run_cleaning), ("anomalies + unconstrained demand", run_anomalies),
          ("baselines + backtest", baselines_stage), ("feature frames", run_features),
          ("macro lead/lag", run_macro_analysis), ("global model backtest", run_model),
          ("prediction-interval calibration", run_uncertainty), ("final forecast (launches, events, P10/P50/P90, hierarchy)", run_final)]

if __name__ == "__main__":
    import subprocess, sys
    names = [n for n, _ in STAGES]
    if len(sys.argv) > 2 and sys.argv[1] == "--stage":      # worker: run one stage in this process
        dict(STAGES)[sys.argv[2]]()
    else:                                                    # driver: one subprocess per stage (frees memory between stages)
        for name in names:
            t = time.time()
            subprocess.run([sys.executable, __file__, "--stage", name], check=True)
            print(f"[{name}] done in {time.time() - t:.0f}s", flush=True)
