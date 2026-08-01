# Statistical Arbitrage on Indian Equities

A walk-forward statistical arbitrage research pipeline on the NIFTY 500 (2010–2024),
combining two classical signal families with a machine-learning trade filter, and
evaluated with the significance machinery that separates a real edge from a
well-chosen backtest.

The design goal throughout was **defensibility**: every parameter is estimated by a
named procedure rather than hand-tuned, every component can be ablated to show what
it contributes, and every performance claim is accompanied by a significance test.

---

## What this does

| Layer | Method | Why this and not something simpler |
|---|---|---|
| Signal A | Factor-residual mean reversion, modelled as an **Ornstein-Uhlenbeck SDE** | Closed-form half-life and equilibrium sigma; the exact AR(1) transition means no discretisation error |
| Signal B | **Cointegrated pairs with Kalman-filtered hedge ratios** | A hedge ratio fixed at formation goes stale; the filter tracks drift causally |
| Filter | **Gaussian HMM regime detection → LightGBM meta-labelling** | Mean reversion is regime-dependent; the classifier decides *whether to act*, not direction |
| Sizing | **Convex optimisation** (shape) + **EWMA vol targeting** (scale) | Separating shape from scale keeps a risk decision from silently changing the bets |
| Validation | Purged/embargoed CV, deflated Sharpe, block bootstrap | One backtest path is not evidence; these say how much of the result is luck |

---

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# End-to-end smoke test: small universe, short history, ~2 minutes.
python -m src.run_backtest --quickstart

# Full run: 471 names, 2010-2024. Downloads ~15 years of data on first run.
python -m src.run_backtest

# Test suite
pytest tests/ -q

# C++ screening engine: build, verify against Python, benchmark
cd cpp_engine && make && cd ..
python cpp_engine/verify_and_benchmark.py
```

Results are written to `results/`: performance summary, daily returns per variant,
meta-model feature importances, and bootstrap significance tests.

---

## Results

Out-of-sample, 2020–2024 (1,232 trading days), net of modelled Indian execution
costs. The risk-free rate is subtracted only from the long-only benchmark; a
dollar-neutral book's return is already a spread.

| Variant | Gross | Costs | Net | Sharpe | Max DD | PSR |
|---|---|---|---|---|---|---|
| Full model | +2.50% | −2.46% | **+0.04%** | 0.01 | −13.4% | 0.51 |
| OU only | +2.20% | −1.98% | +0.22% | 0.07 | −9.4% | 0.56 |
| Pairs only | +0.64% | −0.62% | +0.02% | 0.01 | −11.4% | 0.51 |
| No hysteresis | +3.14% | −3.09% | +0.05% | 0.01 | −15.4% | 0.51 |
| No meta-labelling | +1.45% | −2.89% | −1.44% | −0.38 | −22.1% | 0.20 |
| Equal-weight benchmark | — | — | +26.2% | 0.95 | −42.4% | 0.99 |

Gross, cost and net are pre-leverage so they reconcile; Sharpe, drawdown and PSR
are post-leverage. The benchmark is long-only and directional — it is a reference
point for the period, not a like-for-like comparison with a market-neutral book,
and 2020–2024 was an exceptional Indian bull market.

**The headline finding is that the strategy is not profitable.** It sits almost
exactly at break-even, and the capacity analysis explains why.

### The edge sits precisely at the cost frontier

| Variant | Annual turnover | Break-even cost | Modelled cost | Coverage |
|---|---|---|---|---|
| OU only | 12.2× | 18.0 bps | 16.2 bps | **1.11** |
| Full model | 14.6× | 17.1 bps | 16.8 bps | **1.02** |
| Pairs only | 10.7× | 6.0 bps | 5.8 bps | **1.04** |
| No meta-labelling | 16.8× | 8.6 bps | 17.2 bps | **0.50** |

Coverage is break-even cost ÷ modelled cost; above 1.0 the edge survives, below
1.0 it does not. Every variant lands within a few percent of 1.0. The signals
carry a real but marginal gross edge (~2.5%/year) that transaction costs consume
almost exactly. This is what a competitively arbitraged market looks like: the
edge is bid down to the cost of capturing it.

That conclusion is more useful than a raw P&L number, because it says what would
have to change for the strategy to work — execution cost per unit turnover, not
the signal.

### What the ablations show

- **Meta-labelling is the component that earns its complexity.** Removing it
  halves cost coverage (1.02 → 0.50) and turns net return from +0.04% to −1.44%.
  It works by declining low-quality trades, cutting turnover where the expected
  edge does not justify the cost. Notably its purged-CV AUC is only 0.495 —
  near chance at *classification* — yet it still adds value, because the trades
  it declines are disproportionately the expensive ones.
- **Hysteresis raises net return via costs, not via signal.** It cuts turnover
  18.9× → 14.6× annually. Gross return falls (3.14% → 2.50%) because some
  profitable churn is given up, but costs fall further.
- **Volatility targeting binds against its leverage cap and never reaches its
  target.** The unlevered book realises 3.4% annualised volatility against a 10%
  target, so the scale layer runs at essentially maximum leverage throughout
  (mean 1.99× against a 2.0× cap) and still only reaches 6.8%. It scales return
  and risk together, leaving the Sharpe ratio unchanged (0.012 → 0.014).

  This is a capital-deployment finding, not a risk-management one: mean gross
  exposure is only ~24% of the budget, because too few signals clear the entry
  threshold to fill the book. The strategy is constrained by signal scarcity
  rather than by risk appetite, which also means fixed costs are amortised over
  a much smaller base than they should be.

### Signal quality: the underlying honest result

Testing the signal directly, independent of portfolio construction:

| Period | n | Spearman IC | p-value | Mean P&L/trade |
|---|---|---|---|---|
| 2011–2014 | 461 | +0.020 | 0.67 | −35.6 bps |
| 2015–2017 | 1,494 | −0.047 | 0.07 | +15.6 bps |
| 2018–2019 | 1,525 | +0.027 | 0.30 | −6.5 bps |
| 2020–2024 | 4,521 | +0.018 | 0.22 | −12.8 bps |

Mean reversion predicts a **negative** IC. Only 2015–2017 has the right sign, and
even that is not significant at the 5% level. **The OU residual signal has no
statistically detectable predictive power in this universe at daily frequency.**
The apparent gross edge in the backtest comes from portfolio construction —
diversification, sector neutrality, and exit discipline — rather than from
forecasting skill.

Deflated Sharpe ratios are 0.00 across every variant. Given ~2,000 signals
evaluated, the observed Sharpes are entirely consistent with chance. The
significance machinery is working, and what it reports is: **no edge here.**

### Disclosure

The out-of-sample period was evaluated twice. The first run produced a net
−4.60%/year. Diagnosis attributed this to turnover, not to the signal: the
config specified exit and stop thresholds that the code never applied, so the
book was rebuilt from scratch every rebalance. Fixing that — plus adding an
optimiser turnover penalty and a re-entry block — produced the second and final
evaluation reported above. No signal, threshold, universe, or cost parameter was
changed after seeing results. Both runs are reported.

## Method detail

### Signal A — Ornstein-Uhlenbeck residual mean reversion

Returns are projected onto rolling PCA factors; the number of factors is chosen per
window by the **Marchenko-Pastur bound** — eigenvalues above `(1 + √(N/T))²` exceed
what pure noise can produce — rather than being fixed by hand.

The cumulative residual is modelled as

```
dX_t = κ(μ − X_t) dt + σ dW_t
```

This SDE has a closed-form transition density, so it maps to an **exact** AR(1)
(not an Euler approximation), and `(κ, μ, σ)` follow by direct inversion of the OLS
fit. Two quantities are then analytic rather than separately estimated:

```
half-life  = ln(2)/κ            equilibrium sd = σ/√(2κ)
s-score    = (X_t − μ)/σ_eq
```

**The unit-root gate.** A positive κ is *not* evidence of mean reversion. In finite
samples a pure random walk fits AR(1) with `b` just below 1, which mechanically
implies κ > 0 — in testing, a random walk produced κ > 0 with an AR(1) R² above 0.99.
Every residual must therefore reject a **Dickey-Fuller unit-root null** before it can
generate a signal. Because the model is an AR(1) by construction, no lag augmentation
is needed: the plain DF specification is correctly specified here.

### Signal B — Cointegrated pairs with a Kalman-filtered hedge ratio

1. **Pre-screen** all pairs by normalised-price distance (Gatev, Goetzmann &
   Rouwenhorst, 2006).
2. **Engle-Granger** test on the shortlist, with **Benjamini-Hochberg FDR
   correction** applied at the *selection* stage — testing ~69,000 pairs at α=0.05
   yields thousands of false positives by chance alone.
3. **Kalman filter** the hedge ratio for survivors:

```
β_t = β_{t−1} + w_t,   w ~ N(0, Q)          (state: slow drift, no preferred level)
y_t = β_t x_t + v_t,   v ~ N(0, R)          (observation)
```

`R` is warm-started from the formation-window OLS residual variance; `Q` is the only
free parameter and is chosen by **maximum likelihood** via the prediction-error
decomposition, on training data only. The trading signal is the standardised
one-step-ahead innovation `e_t/√F_t`, which is N(0,1) under the model and therefore
directly comparable to the OU s-score.

> **Why distance and not return correlation?** They select different pairs, and
> correlation selects the wrong ones. On this universe the highest return-correlation
> pair (two cement producers, r = 0.84) has an Engle-Granger p-value of **0.80** —
> the names move together day to day while their price *levels* drift apart without
> bound. Distance targets level co-movement, which is what cointegration formalises.

### Regime detection and meta-labelling

A Gaussian HMM is fitted to `[NIFTY 500 return, India VIX]`, with the state count
chosen by **BIC** among converged models only (a non-converged EM run has not found
a local optimum, so its likelihood is not comparable).

**Filtered, never smoothed.** `hmmlearn`'s `predict_proba` returns *smoothed*
posteriors `P(s_t | y_1..T)`, conditioned on the entire sample **including the
future**. Using those as a trading feature is a lookahead bug that produces
excellent fake results. This project implements the forward recursion by hand to
obtain **filtered** posteriors `P(s_t | y_1..t)`, and a test asserts that appending
future data does not change past estimates.

The LightGBM meta-model then predicts whether a *given signal instance* is one that
historically converged, using triple-barrier labels and **purged, embargoed**
walk-forward CV. A test confirms the model scores ≈0.5 AUC on pure noise — if it
scored higher, the CV would be leaking.

### Execution realism for India

| Item | Treatment |
|---|---|
| Long leg | Cash equity delivery — STT 0.10% **both** sides |
| Short leg | **Single-stock futures** — STT 0.02%, **sell side only** |
| Lot sizes | Futures trade in exchange-defined lots; weights rounded post-hoc |
| Shortability | Restricted to F&O-eligible names (~210 of 500) |
| Impact | Square-root model, `impact = c · σ · √(order/ADV)` |
| Also modelled | Stamp duty, exchange charges, GST on brokerage, monthly futures roll |

India prohibits naked short selling and its stock-lending market is thin, so the
short leg goes through futures — which here are also five times cheaper in tax.
Assuming symmetric costs would misstate the strategy in either direction.

---

## Position management

Signals decide *what* to trade; the position book decides *when to stop*. Trades
are managed by an explicit state machine with entry/exit hysteresis:

```
enter  when |signal| ≥ 1.25σ
hold   while |signal| >  0.50σ          ← wide band: no churn on small moves
exit   when |signal| ≤ 0.50σ            (converged)
    or when |signal| ≥ 3.00σ            (diverged — cut it)
    or after 60 trading days            (thesis did not play out)
```

This is not a detail. Rebuilding the portfolio from scratch each rebalance means
a name drifting from 1.26σ to 1.24σ is fully liquidated and re-bought — turnover
with no informational content. Positions stopped or expired are additionally
blocked from re-entry until their signal genuinely resets, since a trade cut
because its relationship broke is still extreme at the moment it is cut.

The `no_hysteresis` ablation quantifies exactly what this is worth.

## Validation

- **Purged + embargoed walk-forward CV** — overlapping label windows make ordinary
  k-fold leak; purging removes overlapping training labels and the embargo drops
  the serially-correlated observations immediately after each validation block.
- **Probabilistic Sharpe Ratio** — accounts for skew and kurtosis, which make an
  observed Sharpe less trustworthy than normal theory implies.
- **Deflated Sharpe Ratio** — corrects for selection bias across the many signals
  tested; trying enough strategies guarantees a good-looking Sharpe with no skill.
- **Stationary block bootstrap** (Politis–Romano) — paired resampling of strategy
  pairs, preserving autocorrelation and volatility clustering, for CIs and p-values
  on metric *differences*.
- **Ablations** — `full`, `no_meta_label`, `no_vol_target`, `ou_only`, `pairs_only`,
  plus an equal-weight benchmark, so each component justifies itself with a number.

### Lookahead controls

The timing convention is explicit and enforced by tests:

```
signal date t  →  execute at close of t+1  →  first P&L on t+2
```

Tests assert that (a) perturbing a future return cannot change any earlier day's
P&L, (b) truncating the sample reproduces the earlier path exactly, (c) the Kalman
recursion and HMM filter are causal, and (d) the EWMA vol forecast for day *t* does
not move when day *t*'s return changes.

---

## C++ screening engine

Pair screening is the pipeline's genuine `O(n²)` bottleneck: ~69,000 pairs
re-screened on every reselection date, each needing a 252-day distance computation
plus an ADF regression for survivors. `cpp_engine/` implements both stages with
dynamic work-stealing across threads.

Measured on 373 series × 252 observations (69,378 pairs), 10 threads:

| | Python | C++ |
|---|---|---|
| Distance stage | 8.6 ms | — |
| ADF stage | 66.4 ms | — |
| **Compute total** | **74.9 ms** | **3.3 ms** (**22.8×**) |
| Wall clock incl. CSV I/O + process start | — | 29.9 ms |

Both figures are reported deliberately. The 22.8× is the kernel speedup; the
wall-clock number is dominated by CSV serialisation that exists only because the
harness shells out, and an in-process binding would not pay it. `verify_and_benchmark.py`
refuses to print a speedup unless both implementations agree first — currently
100% candidate overlap with distance and ADF statistics matching to 5×10⁻¹⁰.

---

## Layout

```
src/data/         universe construction, download, cleaning, corporate-action checks
src/factors/      rolling PCA, Marchenko-Pastur factor selection
src/signals/      OU estimator, Kalman filter, pair selection with FDR
src/meta_label/   HMM regimes, triple-barrier labels, purged CV, LightGBM
src/portfolio/    cvxpy optimiser, EWMA vol targeting
src/backtest/     walk-forward engine, India cost model, metrics, significance
cpp_engine/       multithreaded pair screening + verification harness
tests/            76 tests, weighted toward lookahead and leakage controls
```

---

## Data sources

| Data | Source | Note |
|---|---|---|
| Prices | Yahoo Finance (`.NS` tickers) | Auto-adjusted; re-checked for split artefacts |
| Universe | NSE `ind_nifty500list.csv` | Includes NSE's own sector classification |
| F&O lots | NSE `fo_mktlots.csv` | Host is `nsearchives.nseindia.com` — the older `archives.` host silently serves a **PDF** at this path |
| India VIX | Yahoo Finance `^INDIAVIX` | |
| Market index | Yahoo Finance `^CRSLDX` | NIFTY 500, defines the trading calendar |

---

## Limitations

Stated plainly, because a disclosed simplification is more credible than a hidden one.

1. **Survivorship bias.** NSE does not publish free point-in-time constituent
   history, so the universe is the *current* NIFTY 500. Names that were delisted or
   fell out of the index are absent, which flatters results to an unquantified degree.
   This is the single largest caveat.
2. **F&O eligibility is current, not point-in-time.** A name shortable today is
   assumed shortable throughout, which is not true historically.
3. **Data quality.** Yahoo's corporate-action adjustments for Indian equities are
   less reliable than for US large caps. The pipeline voids detected split artefacts
   rather than guessing a repair ratio, but errors certainly remain.
4. **Lot rounding is post-hoc**, not a mixed-integer optimisation.
5. **Costs are modelled, not measured.** Statutory rates are exact and current
   (Oct 2024), but slippage and impact coefficients are assumptions, and the
   statutory rates themselves change with policy.
6. **Daily close only.** No intraday execution modelling; the strategy is assumed
   to transact at closing prices.
7. **Deflated Sharpe trial count is a judgment call.** The number of "trials" is
   taken as the count of evaluated signal instances, which is one defensible
   convention among several.

## Summary

The strategy does not make money. What the project establishes is *why*, with
enough precision to be actionable:

1. The OU residual signal has **no statistically significant predictive power**
   in this universe at daily frequency (IC insignificant in all four sub-periods).
2. The combined system nevertheless generates a **~2.5%/year gross edge** from
   portfolio construction — diversification, neutrality constraints, and exit
   discipline — rather than from forecasting.
3. That edge is consumed almost exactly by transaction costs: **break-even at
   17.1 bps against a modelled 16.8 bps**, a coverage ratio of 1.02.
4. **Meta-labelling doubles cost coverage** (0.50 → 1.02) by declining trades
   whose expected edge does not justify their cost — despite near-chance
   classification accuracy.
5. Deflated Sharpe ratios are **0.00 across every variant**: given ~2,000 signals
   evaluated, the results are indistinguishable from luck.

Point 5 is the one that matters. The significance machinery was built to detect
exactly this situation, and it did. A version of this project reporting Sharpe
2.0 would almost certainly be reporting a lookahead bug instead.

## Resume framing

Two bullets, deliberately hedged — every number below is reproducible from this
repository, and none of them claims profitability.

> **Quantitative research.** Built a walk-forward statistical arbitrage pipeline
> on NIFTY 500 equities (2010–2024): Ornstein–Uhlenbeck factor-residual mean
> reversion with closed-form half-life and a Dickey–Fuller unit-root gate, plus
> Kalman-filtered cointegrated pairs with MLE-calibrated state noise, filtered by
> HMM-regime-conditioned meta-labelling under purged/embargoed CV. Established
> via deflated Sharpe ratios and stationary block bootstrap that the strategy's
> ~2.5%/yr gross edge sits at the transaction-cost frontier (break-even 17.1 bps
> vs. 16.8 bps modelled), and that the residual signal carries no statistically
> significant predictive power — a negative result the validation framework was
> built to detect.

> **Engineering.** Implemented India-specific execution modelling (STT asymmetry
> between cash-delivery longs and single-stock-futures shorts, lot-size
> constraints, square-root market impact, futures roll) and a multithreaded C++
> pair-screening engine achieving 22.8× compute speedup over the NumPy reference
> at 5×10⁻¹⁰ agreement, with 95 tests concentrated on lookahead and leakage
> controls.

## Extensions

Sector-neutral factor construction using observable NSE sector indices rather than
latent PCA factors; intraday execution modelling; an in-process pybind11 binding to
remove the C++ harness's I/O overhead; and testing whether the fitted regime states
transfer to other emerging markets.

## References

Avellaneda & Lee (2010), *Statistical arbitrage in the US equities market*.
Gatev, Goetzmann & Rouwenhorst (2006), *Pairs trading: performance of a relative-value arbitrage rule*.
Engle & Granger (1987), *Co-integration and error correction*.
Bailey & López de Prado (2014), *The deflated Sharpe ratio*.
López de Prado (2018), *Advances in Financial Machine Learning*.
Politis & Romano (1994), *The stationary bootstrap*.
