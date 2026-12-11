# Development

## Repository map

| Directory | Responsibility |
|---|---|
| `src/data` | Universe construction, downloads, cleaning, and cached panels |
| `src/factors` | Rolling PCA and factor selection |
| `src/signals` | OU estimation, pair screening, and Kalman filters |
| `src/meta_label` | HMM filtering, trade labels, purged validation, and classifiers |
| `src/portfolio` | Optimization, volatility scaling, and position state |
| `src/backtest` | Chronological execution, modeled costs, accounting, and statistical evaluation |
| `cpp_engine` | Standalone multithreaded C++ screening engine and Python verification harness |
| `tests` | Synthetic estimator, leakage, accounting, and C++ consistency tests |

## Setup and checks

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
make -C cpp_engine
python -m pytest tests/ -q
```

The C++ tests skip if the binary has not been built. Build it before checking the complete suite. The engine is invoked as a subprocess by the Python harness; there is no in-process pybind11 binding in this repository.

NumPy scalar extraction uses `.item()` to avoid deprecated implicit conversion of an array to a Python float. PyArrow is declared because the data pipeline reads and writes Parquet caches.

## Running the pipeline

```bash
python -m src.run_backtest --quickstart
python -m src.run_backtest
```

Both commands can download historical market data. Configuration lives in `configs/default.yaml`; do not interpret the current-constituent universe as a point-in-time membership database. The framework separates estimation windows from execution and applies explicit position lifecycle and cost assumptions. See status.md for the data boundaries.

After a data preparation run, `python cpp_engine/verify_and_benchmark.py` checks Python/C++ agreement before timing the screening stage. This command needs the processed data panel and a compiled binary. Saved research artifacts remain in the repository; no performance figures are asserted in the front-page README.
