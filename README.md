# CoIntegral

A market-neutral equity backtesting engine for Indian equities, combining statistical mean-reversion signals, regime detection, and cost-aware portfolio construction.

## Features

- Walk-forward estimation, chronological validation, cached market data, and deterministic experiments.
- Ornstein–Uhlenbeck factor-residual mean reversion and Kalman-filtered cointegrated pairs.
- HMM regime filtering, LightGBM meta-labeling, and purged/embargoed validation.
- Convex portfolio optimization, volatility targeting, position lifecycle rules, and modeled execution costs.
- Multithreaded C++ pair screening with a Python verification harness.
- Tests for estimators, causality, portfolio accounting, and screening consistency.

## Stack

Python, C++17, NumPy, pandas, SciPy, statsmodels, scikit-learn, hmmlearn, LightGBM, CVXPY, and pytest.

## Run

Requires Python and a C++17 compiler.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
make -C cpp_engine
python -m pytest tests/ -q
python -m src.run_backtest --quickstart
```

Historical downloads require provider access. Raw data, processed datasets, and compiled binaries are excluded from Git.

## Documentation

[Architecture and development](docs/development.md) · [Data and implementation status](docs/status.md) · [Configuration](configs/default.yaml)
