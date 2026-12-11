# CoIntegral

A market-neutral equity backtesting engine for Indian equities, combining statistical mean-reversion signals, regime detection, and cost-aware portfolio construction.

## Features

- Walk-forward estimation, chronological validation, cached market data, and deterministic experiments.
- Ornstein–Uhlenbeck factor-residual mean reversion and Kalman-filtered cointegrated pairs.
- HMM regime filtering, LightGBM meta-labeling, and purged/embargoed validation.
- Convex portfolio optimization, volatility targeting, position lifecycle rules, and modeled execution costs.
- Multithreaded C++ pair screening with a Python verification harness.
- Tests for estimators, causality, portfolio accounting, and screening consistency.

## How it fits together

A data layer builds cached market panels, followed by rolling factor estimation and signal generation. The OU path models factor-residual mean reversion; the pair path screens candidates and maintains a changing hedge ratio. Regime features and meta-labeling decide which signal instances enter the portfolio process.

Portfolio construction separates position shape from volatility scaling. An explicit position lifecycle controls entries, convergence exits, stops, and holding limits, while the backtest applies timing and cost conventions consistently. The C++ component accelerates screening through a standalone executable; its Python harness checks agreement before timing it.

| Location | Responsibility |
|---|---|
| `src/data`, `src/factors` | Market panels and factor estimation |
| `src/signals`, `src/meta_label` | Signals, regimes, labels, and trade selection |
| `src/portfolio`, `src/backtest` | Positions, constraints, execution, and accounting |
| `cpp_engine` | Screening implementation and verification harness |
| `tests` | Numerical, causality, and integration checks |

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
