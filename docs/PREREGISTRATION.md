# Battery research track: pre-registration

> **DRAFT, NOT YET PRE-REGISTERED.** The rule list (Prompt 2) and strategy list (Prompt 3)
> are still missing. The pre-registration takes effect only with the commit whose message
> is exactly "pre-registration", which removes this banner. Until then nothing below is
> binding and no battery result may be produced.

This document is committed **before any battery or tournament result exists**. It fixes,
in advance, what is tested, with which parameters, and what counts as a pass. The commit
whose message is exactly "pre-registration" is the reference point.

**Any rule or strategy added after this commit is labelled "post-hoc"** in every report
and table, and cannot be presented as having passed a pre-registered test.

## Data and periods

- Daily data: in-sample 2010-01-01 .. 2024-12-31; HOLDOUT 2025-01-01 .. latest.
- Intraday (1-minute) data: in-sample = all but the last 9 months; HOLDOUT = the last
  9 months.
- The holdout is enforced in code (`kite_trader/research/battery/holdout.py`): battery and
  tournament code cannot read holdout dates. Only the final holdout-evaluation script
  (Prompt 4) may run with `--unlock-holdout`; each unlock is logged with timestamp and git
  commit to `logs/holdout_unlocks.log`.
- Universe, survivorship: today's index constituents applied to the past (results are
  optimistic; stated in every report).

## Costs

All results are net of the full Zerodha charge model for the product (MIS intraday, CNC
delivery; `kite_trader/costs/products.py`) and of slippage per order = half-spread by
liquidity tier (60-day median traded value: 0.02% / 0.05% / 0.10% / 0.20%) + impact
0.1 x sqrt(order value / median daily traded value). Orders above 2% of a stock's median
daily traded value are skipped and counted. Capital tiers: Rs 10,000 / 1,00,000 /
5,00,000 / 25,00,000 with 3 / 10 / 20 / 30 maximum positions.

## Layer 1: rule list (signal level)

Textbook parameters. **No parameter tuning in Layer 1.**

> PENDING: the full rule list from Prompt 2, verbatim, with its parameters and the
> pre-listed forward-return horizons per timeframe.

## Strategy list

> PENDING: the full strategy list from Prompt 3, verbatim, with textbook parameters.

## Baselines

- Random entries: same timeframe, horizons, trade count and holding periods as the rule or
  strategy being tested (fixed seed, `config/battery.yaml`).
- NIFTY 500 (strategy level); NIFTY benchmarks as listed with the rules.

## Signal-level pass gate

A rule passes only if ALL of the following hold:

- (a) mean forward return net of the cost hurdle > 0 at one or more pre-listed horizons,
- (b) beats the random-entry baseline with Benjamini-Hochberg FDR-adjusted p < 0.05 across
  ALL rule x horizon x timeframe tests,
- (c) positive net mean in >= 60% of calendar years (daily) or months (intraday).

## Strategy-level pass gate

A strategy passes only if ALL of the following hold:

- (a) excess CAGR vs NIFTY 500 >= 2%/yr after all costs,
- (b) Sharpe above NIFTY 500's,
- (c) beats the 95th percentile of 200 random strategies with the same trade count and
  holding periods,
- (d) walk-forward out-of-sample excess > 0,
- (e) holdout excess > 0.

## Post-hoc rule

Any rule or strategy added after this commit is labelled "post-hoc".
