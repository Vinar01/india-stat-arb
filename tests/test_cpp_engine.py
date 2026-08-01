"""Verify the C++ screening engine agrees with the Python reference.

Skipped when the binary has not been built, so the suite still runs on a machine
without a toolchain.
"""
from __future__ import annotations

import subprocess
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.signals.kalman_pairs import prescreen_pairs

ROOT = Path(__file__).resolve().parent.parent
BINARY = ROOT / "cpp_engine" / "build" / "pair_screen_bench"

pytestmark = pytest.mark.skipif(
    not BINARY.exists(), reason="C++ engine not built (run `make` in cpp_engine/)"
)


@pytest.fixture(scope="module")
def panel(tmp_path_factory):
    """A synthetic log-price panel with a few planted co-moving pairs."""
    rng = np.random.default_rng(0)
    n_obs, n_series = 252, 60

    trends = np.cumsum(rng.standard_normal((n_obs, n_series)) * 0.01, axis=0)
    # Plant pairs that track each other closely in levels.
    for i in range(0, 10, 2):
        trends[:, i + 1] = trends[:, i] + rng.standard_normal(n_obs) * 0.002

    frame = pd.DataFrame(4.0 + trends, columns=[f"S{i}" for i in range(n_series)])

    csv_path = tmp_path_factory.mktemp("cpp") / "log_prices.csv"
    frame.to_csv(csv_path, index=False)
    return frame, csv_path


def _run_engine(csv_path: Path, top_n: int) -> pd.DataFrame:
    completed = subprocess.run(
        [str(BINARY), str(csv_path), str(top_n)],
        capture_output=True, text=True, check=True,
    )
    return pd.read_csv(StringIO(completed.stdout))


def test_distance_ranking_matches_python(panel):
    log_prices, csv_path = panel
    top_n = 100

    cpp = _run_engine(csv_path, top_n)
    python = prescreen_pairs(np.exp(log_prices), top_n)

    cpp_set = {frozenset((r.y_ticker, r.x_ticker)) for r in cpp.itertuples()}
    python_set = {frozenset(p[:2]) for p in python}

    assert cpp_set == python_set


def test_distance_values_match_python(panel):
    log_prices, csv_path = panel

    cpp = _run_engine(csv_path, 50)
    python = pd.DataFrame(prescreen_pairs(np.exp(log_prices), 50),
                          columns=["y_ticker", "x_ticker", "distance"])

    merged = python.merge(cpp, on=["y_ticker", "x_ticker"], suffixes=("_py", "_cpp"))

    assert len(merged) == len(python)
    np.testing.assert_allclose(merged["distance_py"], merged["distance_cpp"], atol=1e-8)


def test_planted_pairs_rank_first(panel):
    """Sanity: the co-moving pairs must dominate the top of the ranking."""
    _, csv_path = panel
    cpp = _run_engine(csv_path, 10)

    planted = {frozenset((f"S{i}", f"S{i + 1}")) for i in range(0, 10, 2)}
    top_five = {frozenset((r.y_ticker, r.x_ticker)) for r in cpp.head(5).itertuples()}

    assert len(planted & top_five) >= 4


def test_thread_count_does_not_change_results(panel):
    """Parallelism must not introduce nondeterminism."""
    _, csv_path = panel

    single = _run_engine(csv_path, 50)
    multi = subprocess.run([str(BINARY), str(csv_path), "50", "1"],
                           capture_output=True, text=True, check=True)
    single_threaded = pd.read_csv(StringIO(multi.stdout))

    pd.testing.assert_frame_equal(single, single_threaded)


def test_hedge_ratio_is_reasonable_for_planted_pairs(panel):
    """Planted pairs share a level path, so the hedge ratio should be near 1."""
    _, csv_path = panel
    cpp = _run_engine(csv_path, 10)

    planted = cpp[
        cpp.apply(lambda r: frozenset((r.y_ticker, r.x_ticker))
                  in {frozenset((f"S{i}", f"S{i + 1}")) for i in range(0, 10, 2)}, axis=1)
    ]

    assert len(planted) > 0
    assert planted["hedge_ratio"].between(0.5, 1.5).all()
