# Implementation status

The research backtesting pipeline and standalone C++ screening engine are implemented. The existing test suite was run successfully during repository preparation, including compiled-engine checks.

## Remaining work and limitations

- The universe uses current NIFTY constituents, not a complete point-in-time constituent/delisting history. Historical F&O eligibility is also approximated.
- The C++ engine uses a subprocess/CSV harness. An in-process pybind11 extension remains unimplemented.
- Execution uses daily-close conventions, modeled slippage/impact, and post-hoc lot rounding. These are research approximations rather than validated live execution.
- Corporate-action coverage and provider revisions limit exact historical replay.
- Live trading, exchange/broker connectivity, production risk controls, and prospective validation are outside the implemented scope.

The project should be presented as an engineering and research framework. Public source availability does not establish profitability or production readiness.
