"""Verify the C++ screening engine against the Python reference and time both.

A faster engine that computes something subtly different is worse than no engine
at all, so correctness is checked before any speedup is reported. Both stages are
compared: the distance ranking and the Dickey-Fuller statistic.

Run from the repository root:
    python cpp_engine/verify_and_benchmark.py
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.signals.kalman_pairs import prescreen_pairs  # noqa: E402

BINARY = ROOT / "cpp_engine" / "build" / "pair_screen_bench"


def python_dickey_fuller(residual: np.ndarray) -> float:
    """Reference implementation, mirroring the C++ kernel."""
    n = len(residual)
    if n < 30:
        return 0.0

    x, y = residual[:-1], residual[1:]
    x_mean, y_mean = x.mean(), y.mean()
    x_centred = x - x_mean
    variance = (x_centred ** 2).sum()
    if variance <= 0:
        return 0.0

    b = (x_centred * (y - y_mean)).sum() / variance
    a = y_mean - b * x_mean
    residuals = y - (a + b * x)
    sigma2 = (residuals ** 2).sum() / max(n - 3, 1)
    se = np.sqrt(sigma2 / variance)
    return float((b - 1.0) / se) if se > 0 else 0.0


def _parse_metric(stderr: str, key: str) -> float:
    """Pull a `key=value` metric out of the engine's stderr report."""
    for token in stderr.replace("\n", " ").split():
        if token.startswith(f"{key}="):
            return float(token.split("=", 1)[1])
    return float("nan")


def load_panel(quickstart: bool) -> pd.DataFrame:
    suffix = "quick" if quickstart else "full"
    close = pd.read_parquet(ROOT / "data" / "processed" / f"close_{suffix}.parquet")
    eligible = pd.read_parquet(ROOT / "data" / "processed" / f"eligible_{suffix}.parquet")

    as_of = close.index[-1]
    window = close.tail(252)
    mask = eligible.tail(252).all(axis=0) & window.notna().all(axis=0)
    print(f"Formation window ending {as_of.date()}")
    return window.loc[:, mask]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--top-n", type=int, default=2000)
    parser.add_argument("--quickstart", action="store_true")
    args = parser.parse_args()

    if not BINARY.exists():
        raise SystemExit(f"Build the engine first:  cd cpp_engine && make")

    prices = load_panel(args.quickstart)
    n_series = prices.shape[1]
    print(f"{n_series} series x {prices.shape[0]} observations "
          f"= {n_series * (n_series - 1) // 2:,} pairs\n")

    log_prices = np.log(prices)
    csv_path = ROOT / "data" / "processed" / "log_prices_for_cpp.csv"
    log_prices.to_csv(csv_path, index=False)

    # --- Python reference -------------------------------------------------
    start = time.perf_counter()
    python_pairs = prescreen_pairs(prices, args.top_n)
    python_distance_seconds = time.perf_counter() - start

    start = time.perf_counter()
    python_adf = {}
    for y_ticker, x_ticker, _ in python_pairs:
        y = log_prices[y_ticker].to_numpy()
        x = log_prices[x_ticker].to_numpy()
        # Slope of an intercept-bearing regression, matching `ols_slope` in the
        # C++ kernel. A no-intercept slope gives a different residual and hence a
        # different ADF statistic — the two must agree for the check to mean
        # anything.
        x_centred = x - x.mean()
        beta = (x_centred * (y - y.mean())).sum() / (x_centred ** 2).sum()
        residual = y - beta * x
        python_adf[(y_ticker, x_ticker)] = python_dickey_fuller(residual - residual.mean())
    python_adf_seconds = time.perf_counter() - start

    # --- C++ engine -------------------------------------------------------
    start = time.perf_counter()
    completed = subprocess.run(
        [str(BINARY), str(csv_path), str(args.top_n)],
        capture_output=True, text=True, check=True,
    )
    cpp_seconds = time.perf_counter() - start

    print("C++ engine reported:")
    for line in completed.stderr.strip().splitlines():
        print(f"  {line}")

    cpp_compute_ms = _parse_metric(completed.stderr, "total_ms")
    cpp_pairs = pd.read_csv(pd.io.common.StringIO(completed.stdout))

    # --- Correctness ------------------------------------------------------
    python_frame = pd.DataFrame(python_pairs, columns=["y_ticker", "x_ticker", "distance"])

    python_set = {frozenset(p[:2]) for p in python_pairs}
    cpp_set = {frozenset((r.y_ticker, r.x_ticker)) for r in cpp_pairs.itertuples()}
    overlap = len(python_set & cpp_set) / max(len(python_set), 1)

    merged = python_frame.merge(cpp_pairs, on=["y_ticker", "x_ticker"],
                                suffixes=("_py", "_cpp"))
    distance_error = (merged["distance_py"] - merged["distance_cpp"]).abs().max()

    adf_errors = [
        abs(python_adf[(row.y_ticker, row.x_ticker)] - row.adf_stat)
        for row in merged.itertuples()
        if (row.y_ticker, row.x_ticker) in python_adf
    ]
    adf_error = max(adf_errors) if adf_errors else float("nan")

    print("\nCorrectness")
    print(f"  candidate-set overlap      : {overlap * 100:.2f}%")
    print(f"  max |distance difference|  : {distance_error:.3e}")
    print(f"  max |ADF stat difference|  : {adf_error:.3e}")

    python_total_ms = (python_distance_seconds + python_adf_seconds) * 1000
    print("\nTiming")
    print(f"  Python distance stage    : {python_distance_seconds * 1000:8.1f} ms")
    print(f"  Python ADF stage         : {python_adf_seconds * 1000:8.1f} ms")
    print(f"  Python total (compute)   : {python_total_ms:8.1f} ms")
    print(f"  C++ total (compute)      : {cpp_compute_ms:8.1f} ms")
    print(f"  C++ wall clock (w/ I/O)  : {cpp_seconds * 1000:8.1f} ms")

    # Compute-vs-compute is the meaningful comparison: the wall-clock figure is
    # dominated by process startup and CSV serialisation, which exist only
    # because this harness shells out. An in-process binding would not pay them,
    # so quoting the wall-clock ratio would understate the kernel and quoting it
    # as the headline number would be misleading in the other direction.
    if cpp_compute_ms > 0:
        print(f"  speedup (compute only)   : {python_total_ms / cpp_compute_ms:8.1f}x")
        print(f"  I/O + startup overhead   : {cpp_seconds * 1000 - cpp_compute_ms:8.1f} ms")

    ok = overlap > 0.99 and distance_error < 1e-6 and (np.isnan(adf_error) or adf_error < 1e-4)
    print("\nPASS: implementations agree" if ok
          else "\nFAIL: implementations disagree — do not report the speedup")


if __name__ == "__main__":
    main()
