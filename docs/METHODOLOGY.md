# Methodology (Phase 3: the battery)

How the battery tests worked, and why each choice was made. The binding definitions are
in [PREREGISTRATION.md](PREREGISTRATION.md), committed before any result. This page
explains them. Code is under [kite_trader/research/battery/](../kite_trader/research/battery/),
and parameters are in [config/battery.yaml](../config/battery.yaml).

## 1. Protocol

1. **Pre-register** the rules, parameters, horizons, costs, baselines and pass gates
   (commit `cb0bfc2`). Anything added later is labelled *post-hoc* in every table.
2. **Layer 1, signals:** does a rule's event predict a forward return above the cost of
   a round trip, better than random entries on the same dates?
3. **Layer 2, strategies:** turned into a portfolio with slots, sizing, exits and full
   costs, does it beat NIFTY 500, its own random twins and a walk-forward test?
4. **Holdout:** only the Layer 2 survivors are run once on locked 2025+ data.

Amendments are committed with a timing disclosure, and none changes a gate:
1. the intraday exit cutoff at 15:10;
2. data cleaning, driven by the QA report;
3. the dated-universe robustness run, adopted before the holdout unlock.

## 2. Data

- **Source.** Kite Connect historical API: daily candles from 2010 and 1-minute candles
  for about 24 months. Everything is cached as Parquet, and downloads are resumable. Index
  data is price-only (no dividends), and so are the strategies.
- **Periods.**
  - Daily in-sample: 2010-01-01 .. 2024-12-31. Backtests trade from 2011-01-03; 2010 is
    warm-up.
  - Daily holdout: 2025-01-01 .. latest (2026-12-08 at the unlock).
  - Intraday in-sample: all but the last 9 months of minute data; the holdout is the last
    9 months.
- **Intraday bars.** 5-minute bars resampled from 1-minute data, anchored at 09:15.
  1-minute data is used only to order a stop and a target hit inside one 5-minute bar.
  Every intraday exit is at 15:10 IST or the day's last continuous bar if the data ends
  earlier, read from the data, never assumed.
- **Universe.** The current NIFTY 500 (official CSV), series EQ + BE. Point-in-time
  eligibility on each date, using data through that date only:
  - at least 252 trading days of history;
  - close at or above Rs 20;
  - no split-detector flag in the last 252 days (an overnight move that differs from
    NIFTY 500's by more than 30%);
  - a liquidity tier from the 60-day median traded value.

  Results are also reported for the top 200 by liquidity on each date, which has less
  survivorship bias.
- **Cleaning (amendment 2).**
  - Each history is trimmed to its last contiguous segment (no gap of 20 or more missing
    trading days), which removes pre-listing junk.
  - One broken series (PRIVISCL) is excluded.
  - Zero-volume bars cannot signal or fill.
  - Layer 1 drops forward returns beyond +/-50% daily or +/-20% intraday that the index
    does not explain, and lists every one it drops.
- **Dated universe (amendment 3).** The NIFTY 500 as it stood on 2024-12-31 was rebuilt
  from NSE Indices press releases and two archived official lists. A forward rebuild and a
  backward rebuild agree on all 500 companies (see
  [data/static/nifty500_2024-12-31.md](../data/static/nifty500_2024-12-31.md)).
  - Renamed symbols are matched only by ISIN.
  - Six members have no Kite data. They are left out and listed, never filled in.

## 3. The holdout lock

All battery code reads prices, volumes and anything derived from them through one class,
`BatteryData` ([data.py](../kite_trader/research/battery/data.py)). Its `HoldoutGuard`
([holdout.py](../kite_trader/research/battery/holdout.py)) raises `HoldoutLockedError` for
any request that touches a holdout date.

`--unlock-holdout` is honoured only for scripts listed in `holdout.unlock_scripts`, and the
list holds one script: `scripts/run_battery_holdout.py`. Every unlock appends the
timestamp, git commit and script to `logs/holdout_unlocks.log`. Tests check that other
scripts are refused.

The holdout script was committed before it ran. It reads the survivors from the in-sample
results files, so nothing could be chosen after seeing the holdout. It ran once:
2026-12-09T11:46:06+05:30, commit `674969a`, clean tree.

## 4. Costs

The same cost model is used everywhere. Small accounts are hit hardest by the fixed parts.

- **Charges.** Zerodha's schedule per product
  ([costs/products.py](../kite_trader/costs/products.py), `round_trip(product, buy, sell)`):

  | | MIS (intraday) | CNC (delivery) |
  |---|---|---|
  | Brokerage | min(0.03%, Rs 20) per order | 0 |
  | STT | 0.025% sell | 0.1% buy and sell |
  | Exchange | 0.00322% | 0.00322% |
  | SEBI | Rs 10 per crore | Rs 10 per crore |
  | GST | 18% on brokerage + SEBI + exchange | same |
  | Stamp duty | 0.003% buy | 0.015% buy |
  | DP charge | none | Rs 15.34 per scrip per sell day |

- **Slippage per order** ([costs/slippage.py](../kite_trader/costs/slippage.py)):
  - A half-spread by liquidity tier, from the 60-day median traded value: 0.02% at Rs 200
    cr/day or more, 0.05% at Rs 50 cr or more, 0.10% at Rs 10 cr or more, 0.20% below that.
  - Plus market impact of 0.1 x sqrt(order value / median daily traded value).
  - Orders above 2% of the median daily traded value are skipped and counted.
- **Fills.**
  - Whole shares only.
  - Every fill is rounded to the 0.05 tick against the trader.
  - Stops pay slippage.
  - When a daily bar touches both stop and target, the stop is assumed to fill first.
- **Exactness.** Money in the live code is `Decimal`. The backtester mirrors the charges in
  float for speed, and a unit test checks it against the exact `Decimal` `round_trip`.
- **Layer 1 hurdle.** Round-trip charges + 2 x slippage at the Rs 1,00,000 tier's
  position size: CNC for daily, MIS for intraday.

## 5. Layer 1: signal battery

- **Rules.** 27 textbook rules with textbook parameters: trend and momentum, mean
  reversion, candlestick patterns and volume ([rules.py](../kite_trader/research/battery/rules.py)).
  Every indicator is causal: a value at bar t uses bars up to t only.
- **Events.**
  - Daily: event at day t's close, entry at t+1's open, exit at the close of t+h for
    h = 1, 5, 10, 20 days.
  - Intraday: signal bar closing 09:30-14:30, entry at the next bar's open, exit after 15,
    30 or 60 minutes, or at the 15:10 cutoff. A horizon that would run past 15:10 is not
    measured.
- **Random baseline.** For each event, a random eligible stock is drawn from the same
  date (and, intraday, the same time-of-day bucket) and given the event's direction. That
  is 200 draws per test, each with the rule's exact per-date counts and long/short mix.
  This isolates stock-selection skill from market timing on the same dates.
- **p-values.** One-sided, from a normal fitted to the 200 random means (z = excess /
  null sd). The empirical p cannot go below 1/201, too coarse for 212 tests.
  Benjamini-Hochberg FDR is applied across **all** 212 rule x horizon x timeframe tests
  at once. Day-clustered standard errors are reported alongside.
- **Signal gate (all three must hold).**
  - (a) Net mean above 0 at one or more horizons.
  - (b) Beats random at BH-adjusted p < 0.05.
  - (c) Positive net mean in at least 60% of calendar years (daily) or months (intraday).

## 6. Layer 2: strategy tournament

- **Engine** ([portfolio.py](../kite_trader/research/battery/portfolio.py)).
  - Strategies emit candidate trades.
  - A simulator fills equal-weight slots in time order, most liquid first.
  - Size = equity / max positions, in whole shares, with the full costs above.
  - Daily equity is marked to market and compounds. Intraday is flat every day.
- **Capital tiers.** Rs 10,000 / 1,00,000 / 5,00,000 / 25,00,000, with 3 / 10 / 20 / 30
  slots. The tiers show how fixed costs (the DP charge, the Rs 20 brokerage cap,
  whole-share rounding) and impact scale with size.
- **Strategies** ([strategies.py](../kite_trader/research/battery/strategies.py)).
  - Every Layer 1 rule wrapped as a strategy:
    - daily swing (CNC): opposite signal, a 2 x ATR stop or a 20-day time stop;
    - intraday (MIS): opposite signal, a 1.5 x ATR stop or the 15:10 cutoff.
  - 4 factor strategies, rebalanced monthly to the top N, each with and without a market
    filter (NIFTY 500 above its 200-day SMA) and with a keep-buffer (hold names still in
    the top 2N):
    - 12-1 momentum (volatility-adjusted);
    - low volatility;
    - closeness to the 52-week high;
    - a momentum + low-volatility rank combo.
  - One event proxy (gap + volume, as a stand-in for results days).
  - The no-buffer quant variants are post-hoc.
- **Random strategies** ([baselines.py](../kite_trader/research/battery/baselines.py)).
  There are 200 per strategy x tier. Each one shuffles the strategy's own holding spans
  and idle gaps within each slot, then places random eligible, tradable, affordable and
  liquid stocks into them. It runs through the same simulator and costs.
- **Walk-forward.** For the quant strategies' free choices (buffer on/off, filter on/off):
  pick the best variant over 5 in-sample years, then trade it in the next year. Chaining
  those out-of-sample years gives the walk-forward excess.
- **Strategy gate (all five must hold).**
  - (a) Excess CAGR vs NIFTY 500 of at least 2%/yr after all costs.
  - (b) Sharpe above NIFTY 500's.
  - (c) Above the 95th percentile of its random strategies.
  - (d) Walk-forward out-of-sample excess above 0.
  - (e) Holdout excess above 0.
- **Benchmarks.** The intraday benchmark is NIFTY 50, because NIFTY 500 has no minute
  data. Kite's factor-index series have glitches (reported automatically), so only their
  CAGR is used.

## 7. Holdout evaluation

The survivors are the pre-registered Layer 2 rows that pass (a)-(d) on the pre-registered
universe: 25 rows. Each is run on 2025-01-01 .. 2026-12-08 on both universes.

- **Gate (e)** is the holdout excess vs NIFTY 500 on the pre-registered universe.
- **Reported, not gates:**
  - the dated-universe excess;
  - the excess vs Nifty200 Momentum 30;
  - the holdout random percentile.

No survivor was added, dropped or re-parameterised after the unlock.

## 8. Known weaknesses

These are stated in every report: survivorship bias in-sample, price-only data, a short
intraday history (walk-forward not evaluable), one two-year holdout regime, overlapping
multi-day horizons in Layer 1, and random strategies that match trade count and holding
periods but not stock liquidity. See [BATTERY_RESULTS.md](BATTERY_RESULTS.md#caveats).
