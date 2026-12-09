# Battery experiment: final results

> **Holdout unlock:** 2026-12-09T11:46:06+05:30 by `scripts/run_battery_holdout.py` at
> commit `674969aa23a2369d5712da6015068c211791fc3c` (clean tree). Recorded in
> `logs/holdout_unlocks.log` and copied to [battery_results/unlock.json](battery_results/unlock.json).
> This was the only unlock.
>
> **The holdout is now spent.** Every number from 2025-01-01 on has been seen. Any further
> tuning, a new rule, a parameter change or a re-selection must be tested on fresh data,
> which means forward paper trading. It must not be tested on this holdout again.

Periods:
- Daily in-sample: backtests trade 2011-01-03 .. 2024-12-31; data from 2010 serves as
  warm-up.
- Daily holdout: 2025-01-01 .. 2026-12-08, about two years.
- Intraday: in-sample only. No intraday rule or strategy survived, so the intraday holdout
  (the last 9 months of minute data) was never read.

Pre-registration: [PREREGISTRATION.md](PREREGISTRATION.md), including amendments 1-3.

Inputs:
- Layer 1 run `layer1_20261206_235122`.
- Layer 2 run `layer2_20261209_001206`.
- Holdout run [battery_results/run.json](battery_results/run.json).

## Verdict

**No strategy shows a clean edge: nothing beats costs, random selection and the market
both in-sample and on a holdout free of look-ahead.**

- **Classic rules and the event proxy.** None of the 27 classic technical rules (daily
  and intraday) or the post-results event proxy earns money after costs in-sample.
  - No signal passed the Layer 1 gate.
  - Every Layer 2 classic or event strategy lags the market by 10 to 90 percentage points
    a year.
- **Quant strategies.** Only these passed the in-sample strategy gates (a)-(d): 25
  pre-registered rows, all momentum or 52-week-high based.
- **Holdout, pre-registered universe.** The holdout was a weak market (NIFTY 500
  +4.3%/yr). 11 of the 25 rows pass gate (e):
  - plain 12-1 momentum (keep-buffer, no market filter) at every capital tier in both the
    full and the top-200 universe, at +4 to +100 points/yr over NIFTY 500 and the 84th to
    100th percentile of its random strategies;
  - momentum with the market filter at three tiers.

  By the letter of the pre-registration, `momentum_12_1` passes all five gates.
- **Robustness run (amendment 3).** This run uses the NIFTY 500 as it actually stood on
  2024-12-31, so it carries no look-ahead in the stock list. There the same strategy:
  - beats NIFTY 500 in only 3 of 8 rows, at -15.7 to +2.1 points/yr;
  - never reaches its random 95th percentile.

  Today's NIFTY 500 list includes stocks that entered the index *because* they rallied in
  2025-26, and a momentum strategy finds exactly those stocks. Most of the holdout
  outperformance is therefore survivorship bias, not skill.
- **Momentum 30 comparison.** Most momentum rows also beat the Nifty200 Momentum 30
  index, but that index fell 3.3%/yr in the holdout, so this is a low bar.

**What to take from it:** 12-1 momentum is the only idea worth forward paper trading.
Realistic expectations after costs are close to the index, not the 30%+/yr of the
backtest.

## Master table

Rows cover strategy family x timeframe x universe x capital tier. Columns:
- **In-sample excess:** CAGR minus NIFTY 500 (daily) or NIFTY 50 (intraday), in points/yr,
  net of all costs.
- **Random pct:** the percentile of the best strategy among its 200 matched random
  strategies.
- **Pass (a)-(d):** all rows, with pre-registered rows in brackets. The post-hoc no-buffer
  variants count only outside the brackets.
- **Holdout excess:** pre-registered universe; the range covers all selected rows,
  post-hoc included.

FDR p-values apply to signals, so they are in the Layer 1 table below.

| family | timeframe | universe | capital Rs | strategies | best in-sample excess CAGR (strategy) | median in-sample excess | random pct of best | pass (a)-(d) (pre-reg.) | pre-reg. also pass (e) | holdout excess range |
|---|---|---|---|---|---|---|---|---|---|---|
| classic | daily | nifty500 | 10,000 | 27 | -11.4 (shooting_star) | -43.3 | - | 0 (0) | - | - |
| classic | daily | nifty500 | 100,000 | 27 | -10.7 (three_soldiers_crows) | -23.8 | 62.0 | 0 (0) | - | - |
| classic | daily | nifty500 | 500,000 | 27 | -11.2 (three_soldiers_crows) | -18.6 | 51.5 | 0 (0) | - | - |
| classic | daily | nifty500 | 2,500,000 | 27 | -11.3 (morning_evening_star) | -17.4 | 58.0 | 0 (0) | - | - |
| classic | daily | top200 | 10,000 | 27 | -11.4 (shooting_star) | -42.6 | - | 0 (0) | - | - |
| classic | daily | top200 | 100,000 | 27 | -11.4 (shooting_star) | -22.6 | - | 0 (0) | - | - |
| classic | daily | top200 | 500,000 | 27 | -11.4 (shooting_star) | -17.5 | - | 0 (0) | - | - |
| classic | daily | top200 | 2,500,000 | 27 | -11.2 (morning_evening_star) | -16.9 | 56.0 | 0 (0) | - | - |
| classic | intraday | nifty500 | 10,000 | 26 | -62.3 (donchian_20) | -80.2 | 100.0 | 0 (0) | - | - |
| classic | intraday | nifty500 | 100,000 | 26 | -70.5 (donchian_20) | -82.7 | 100.0 | 0 (0) | - | - |
| classic | intraday | nifty500 | 500,000 | 26 | -79.1 (donchian_55) | -87.1 | 100.0 | 0 (0) | - | - |
| classic | intraday | nifty500 | 2,500,000 | 26 | -86.8 (shooting_star) | -92.2 | 100.0 | 0 (0) | - | - |
| event | daily | nifty500 | 10,000 | 1 | -42.1 (post_results_drift_proxy) | -42.1 | 0.0 | 0 (0) | - | - |
| event | daily | nifty500 | 100,000 | 1 | -30.8 (post_results_drift_proxy) | -30.8 | 0.0 | 0 (0) | - | - |
| event | daily | nifty500 | 500,000 | 1 | -16.3 (post_results_drift_proxy) | -16.3 | 0.0 | 0 (0) | - | - |
| event | daily | nifty500 | 2,500,000 | 1 | -14.8 (post_results_drift_proxy) | -14.8 | 0.0 | 0 (0) | - | - |
| event | daily | top200 | 10,000 | 1 | -39.5 (post_results_drift_proxy) | -39.5 | 0.0 | 0 (0) | - | - |
| event | daily | top200 | 100,000 | 1 | -19.3 (post_results_drift_proxy) | -19.3 | 0.0 | 0 (0) | - | - |
| event | daily | top200 | 500,000 | 1 | -15.6 (post_results_drift_proxy) | -15.6 | 0.0 | 0 (0) | - | - |
| event | daily | top200 | 2,500,000 | 1 | -14.3 (post_results_drift_proxy) | -14.3 | 0.0 | 0 (0) | - | - |
| quant | daily | nifty500 | 10,000 | 16 | +28.1 (momentum_12_1_nobuffer) | +0.2 | 100.0 | 4 (2) | 2 | +7.1 .. +100.5 |
| quant | daily | nifty500 | 100,000 | 16 | +32.4 (momentum_12_1) | +3.5 | 100.0 | 4 (2) | 2 | +4.2 .. +56.2 |
| quant | daily | nifty500 | 500,000 | 16 | +27.4 (momentum_12_1) | +5.0 | 100.0 | 6 (2) | 2 | -10.6 .. +30.1 |
| quant | daily | nifty500 | 2,500,000 | 16 | +21.6 (momentum_12_1) | +4.5 | 100.0 | 9 (5) | 1 | -11.0 .. +20.7 |
| quant | daily | top200 | 10,000 | 16 | +29.8 (momentum_12_1_nobuffer) | -2.1 | 100.0 | 4 (2) | 1 | -12.1 .. +27.0 |
| quant | daily | top200 | 100,000 | 16 | +25.7 (momentum_12_1) | +1.4 | 100.0 | 4 (2) | 1 | -5.7 .. +25.5 |
| quant | daily | top200 | 500,000 | 16 | +17.3 (momentum_12_1_nobuffer) | +4.0 | 100.0 | 9 (5) | 1 | -8.9 .. +11.0 |
| quant | daily | top200 | 2,500,000 | 16 | +16.5 (momentum_12_1_nobuffer) | +3.2 | 100.0 | 9 (5) | 1 | -10.2 .. +7.3 |

Layer 1 signal battery: Benjamini-Hochberg FDR across all 212 rule x horizon x timeframe
tests.

| timeframe | rule x horizon tests | gate (a): net > 0 | gate (b): beats random, BH p < 0.05 | gate (c): >= 60% periods | min BH p | pass all | holdout |
|---|---|---|---|---|---|---|---|
| daily | 108 | 2 | 9 | 1 | 1.3e-12 | 0 | not run (no survivor) |
| intraday | 104 | 0 | 8 | 0 | 0 | 0 | not run (no survivor) |

Where a "random pct" cell shows "-", the strategy made no trades (shooting_star on daily
CNC is short-only).

### Survivors on the holdout

Pre-registered survivor rows (gate (e) = holdout excess vs NIFTY 500 > 0 on the
pre-registered universe):
- **IS / HO:** in-sample / holdout.
- **Mom 30:** the Nifty200 Momentum 30 index (holdout CAGR -3.3%).
- **dated:** the same strategy and tier on the NIFTY 500 constituents as of 2024-12-31
  (amendment 3; 6 gaps).

Holdout NIFTY 500 CAGR: +4.3%.

| strategy | universe | capital Rs | IS CAGR | IS excess | HO CAGR | HO excess vs NIFTY 500 | HO excess vs Mom 30 | HO random pct | HO max DD | gate (e) | dated: HO excess vs NIFTY 500 | dated: vs Mom 30 | dated: random pct |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| high_52w | nifty500 | 2,500,000 | 15.9 | +4.5 | 1.7 | -2.6 | +5.0 | 38 | -19.9 | fail | -6.7 | +1.0 | 48 |
| high_52w | top200 | 500,000 | 15.5 | +4.1 | 3.3 | -1.0 | +6.6 | 42 | -19.0 | fail | -4.9 | +2.8 | 22 |
| high_52w | top200 | 2,500,000 | 16.1 | +4.8 | 3.4 | -0.9 | +6.8 | 40 | -20.4 | fail | -6.6 | +1.1 | 4 |
| momentum_12_1 | nifty500 | 10,000 | 36.5 | +25.2 | 104.8 | +100.5 | +108.1 | 100 | -22.9 | **pass** | -15.7 | -8.0 | 28 |
| momentum_12_1 | nifty500 | 100,000 | 43.7 | +32.4 | 60.5 | +56.2 | +63.9 | 100 | -31.0 | **pass** | +0.7 | +8.4 | 90 |
| momentum_12_1 | nifty500 | 500,000 | 38.7 | +27.4 | 34.4 | +30.1 | +37.8 | 100 | -32.1 | **pass** | -2.4 | +5.3 | 76 |
| momentum_12_1 | nifty500 | 2,500,000 | 33.0 | +21.6 | 25.1 | +20.7 | +28.4 | 100 | -27.9 | **pass** | +1.0 | +8.7 | 92 |
| momentum_12_1 | top200 | 10,000 | 35.3 | +23.9 | 25.8 | +21.5 | +29.2 | 96 | -36.6 | **pass** | -7.7 | -0.1 | 36 |
| momentum_12_1 | top200 | 100,000 | 37.1 | +25.7 | 29.8 | +25.5 | +33.2 | 100 | -29.3 | **pass** | +2.1 | +9.8 | 66 |
| momentum_12_1 | top200 | 500,000 | 28.6 | +17.2 | 15.3 | +11.0 | +18.6 | 96 | -25.1 | **pass** | -1.5 | +6.2 | 32 |
| momentum_12_1 | top200 | 2,500,000 | 27.7 | +16.4 | 8.4 | +4.1 | +11.7 | 84 | -23.9 | **pass** | -0.3 | +7.4 | 50 |
| momentum_12_1_filter | nifty500 | 10,000 | 23.3 | +12.0 | 15.0 | +10.7 | +18.3 | 94 | -19.2 | **pass** | -6.6 | +1.0 | 64 |
| momentum_12_1_filter | nifty500 | 100,000 | 30.4 | +19.0 | 10.3 | +5.9 | +13.6 | 95 | -22.8 | **pass** | -9.2 | -1.5 | 23 |
| momentum_12_1_filter | nifty500 | 500,000 | 29.0 | +17.6 | 6.2 | +1.9 | +9.6 | 90 | -24.1 | **pass** | -8.6 | -0.9 | 19 |
| momentum_12_1_filter | nifty500 | 2,500,000 | 25.2 | +13.8 | 1.2 | -3.1 | +4.6 | 43 | -22.8 | fail | -9.4 | -1.7 | 10 |
| momentum_12_1_filter | top200 | 10,000 | 23.5 | +12.2 | -3.0 | -7.4 | +0.3 | 44 | -29.6 | fail | -6.3 | +1.4 | 44 |
| momentum_12_1_filter | top200 | 100,000 | 22.4 | +11.0 | 2.0 | -2.3 | +5.4 | 61 | -23.1 | fail | -9.0 | -1.3 | 8 |
| momentum_12_1_filter | top200 | 500,000 | 20.1 | +8.7 | -2.6 | -6.9 | +0.8 | 11 | -20.2 | fail | -8.1 | -0.4 | 6 |
| momentum_12_1_filter | top200 | 2,500,000 | 19.3 | +8.0 | -2.4 | -6.7 | +1.0 | 8 | -18.3 | fail | -9.5 | -1.8 | 0 |
| momentum_lowvol_combo | nifty500 | 2,500,000 | 22.0 | +10.6 | 1.5 | -2.8 | +4.9 | 22 | -15.7 | fail | -3.1 | +4.6 | 57 |
| momentum_lowvol_combo | top200 | 500,000 | 20.6 | +9.3 | 2.9 | -1.4 | +6.3 | 40 | -14.6 | fail | -0.6 | +7.1 | 48 |
| momentum_lowvol_combo | top200 | 2,500,000 | 21.1 | +9.7 | 1.1 | -3.3 | +4.4 | 18 | -15.5 | fail | -2.7 | +5.0 | 21 |
| momentum_lowvol_combo_filter | nifty500 | 2,500,000 | 15.8 | +4.4 | -6.7 | -11.0 | -3.3 | 0 | -14.5 | fail | -11.2 | -3.5 | 2 |
| momentum_lowvol_combo_filter | top200 | 500,000 | 14.8 | +3.4 | -4.6 | -8.9 | -1.2 | 1 | -12.3 | fail | -9.9 | -2.2 | 1 |
| momentum_lowvol_combo_filter | top200 | 2,500,000 | 14.3 | +2.9 | -5.9 | -10.2 | -2.5 | 0 | -13.9 | fail | -10.8 | -3.1 | 0 |

Post-hoc survivors (the no-buffer variants, marked *, added for the walk-forward). Shown
for completeness; they do not count for the verdict.

| strategy | universe | capital Rs | IS CAGR | IS excess | HO CAGR | HO excess vs NIFTY 500 | HO excess vs Mom 30 | HO random pct | HO max DD | gate (e) | dated: HO excess vs NIFTY 500 | dated: vs Mom 30 | dated: random pct |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| momentum_12_1_filter_nobuffer * | nifty500 | 10,000 | 26.9 | +15.6 | 11.4 | +7.1 | +14.7 | 95 | -23.6 | **pass** | -9.8 | -2.1 | 52 |
| momentum_12_1_filter_nobuffer * | nifty500 | 100,000 | 30.1 | +18.7 | 8.5 | +4.2 | +11.9 | 96 | -22.8 | **pass** | -13.0 | -5.4 | 14 |
| momentum_12_1_filter_nobuffer * | nifty500 | 500,000 | 29.5 | +18.1 | 1.5 | -2.9 | +4.8 | 58 | -24.1 | fail | -9.9 | -2.2 | 14 |
| momentum_12_1_filter_nobuffer * | nifty500 | 2,500,000 | 25.0 | +13.7 | 0.2 | -4.1 | +3.5 | 44 | -22.8 | fail | -9.5 | -1.8 | 11 |
| momentum_12_1_filter_nobuffer * | top200 | 10,000 | 26.7 | +15.3 | -7.8 | -12.1 | -4.4 | 30 | -33.6 | fail | -10.0 | -2.3 | 33 |
| momentum_12_1_filter_nobuffer * | top200 | 100,000 | 24.9 | +13.5 | -1.4 | -5.7 | +1.9 | 33 | -23.1 | fail | -8.9 | -1.3 | 12 |
| momentum_12_1_filter_nobuffer * | top200 | 500,000 | 22.0 | +10.6 | -1.8 | -6.2 | +1.5 | 22 | -19.7 | fail | -8.7 | -1.0 | 5 |
| momentum_12_1_filter_nobuffer * | top200 | 2,500,000 | 20.4 | +9.0 | -3.1 | -7.4 | +0.2 | 3 | -19.3 | fail | -8.8 | -1.1 | 4 |
| momentum_12_1_nobuffer * | nifty500 | 10,000 | 39.5 | +28.1 | 86.3 | +81.9 | +89.6 | 100 | -24.8 | **pass** | -18.9 | -11.2 | 22 |
| momentum_12_1_nobuffer * | nifty500 | 100,000 | 41.7 | +30.3 | 51.7 | +47.4 | +55.0 | 100 | -31.2 | **pass** | -5.1 | +2.6 | 66 |
| momentum_12_1_nobuffer * | nifty500 | 500,000 | 38.3 | +26.9 | 30.4 | +26.1 | +33.7 | 100 | -31.6 | **pass** | -0.4 | +7.2 | 92 |
| momentum_12_1_nobuffer * | nifty500 | 2,500,000 | 32.2 | +20.8 | 23.6 | +19.3 | +26.9 | 100 | -28.7 | **pass** | +2.3 | +10.0 | 98 |
| momentum_12_1_nobuffer * | top200 | 10,000 | 41.2 | +29.8 | 31.3 | +27.0 | +34.6 | 100 | -34.9 | **pass** | -3.6 | +4.1 | 52 |
| momentum_12_1_nobuffer * | top200 | 100,000 | 36.5 | +25.1 | 26.2 | +21.8 | +29.5 | 100 | -28.6 | **pass** | -1.9 | +5.8 | 49 |
| momentum_12_1_nobuffer * | top200 | 500,000 | 28.7 | +17.3 | 14.1 | +9.8 | +17.5 | 98 | -25.0 | **pass** | +1.4 | +9.1 | 70 |
| momentum_12_1_nobuffer * | top200 | 2,500,000 | 27.8 | +16.5 | 11.7 | +7.3 | +15.0 | 98 | -24.2 | **pass** | +1.3 | +9.0 | 70 |
| momentum_lowvol_combo_filter_nobuffer * | nifty500 | 500,000 | 15.8 | +4.5 | -6.2 | -10.6 | -2.9 | 3 | -14.1 | fail | -8.5 | -0.8 | 22 |
| momentum_lowvol_combo_filter_nobuffer * | nifty500 | 2,500,000 | 15.1 | +3.7 | -5.9 | -10.2 | -2.6 | 1 | -13.2 | fail | -10.0 | -2.3 | 6 |
| momentum_lowvol_combo_filter_nobuffer * | top200 | 500,000 | 13.5 | +2.1 | -4.6 | -8.9 | -1.2 | 6 | -11.5 | fail | -8.9 | -1.2 | 4 |
| momentum_lowvol_combo_filter_nobuffer * | top200 | 2,500,000 | 13.5 | +2.2 | -2.9 | -7.3 | +0.4 | 6 | -11.5 | fail | -8.2 | -0.5 | 4 |
| momentum_lowvol_combo_nobuffer * | nifty500 | 500,000 | 21.2 | +9.9 | -0.9 | -5.2 | +2.5 | 16 | -15.6 | fail | -2.5 | +5.1 | 74 |
| momentum_lowvol_combo_nobuffer * | nifty500 | 2,500,000 | 20.8 | +9.4 | 2.2 | -2.2 | +5.5 | 37 | -16.1 | fail | -4.0 | +3.7 | 69 |
| momentum_lowvol_combo_nobuffer * | top200 | 500,000 | 19.6 | +8.2 | 1.8 | -2.6 | +5.1 | 36 | -15.2 | fail | -2.9 | +4.8 | 36 |
| momentum_lowvol_combo_nobuffer * | top200 | 2,500,000 | 19.1 | +7.8 | 2.7 | -1.6 | +6.1 | 40 | -15.7 | fail | -1.9 | +5.7 | 39 |

Holdout benchmarks (buy-and-hold, price only, no costs, 2025-01-01 open to 2026-12-08
close):

| index (price only) | holdout CAGR | vol | Sharpe | max DD |
|---|---|---|---|---|
| NIFTY 50 | +4.9 | 13.6 | 0.43 | -15.6 |
| NIFTY 500 | +4.3 | 14.4 | 0.37 | -14.8 |
| NIFTY200 MOMENTUM 30 | -3.3 | 18.8 | -0.09 | -22.4 |
| NIFTY100 LOW VOLATILITY 30 | +4.4 | 12.2 | 0.42 | -14.3 |
| NIFTY ALPHA 50 | -0.4 | 21.7 | 0.09 | -26.3 |
| NIFTY200 QUALITY 30 | -0.6 | 14.0 | 0.02 | -16.0 |

### Charts

Holdout equity of the pre-registered survivors, net of all costs, against NIFTY 500 and
each strategy's median random strategy (dashed):

![Holdout equity, pre-registered universe](battery_results/holdout_equity.png)

The same strategies on the NIFTY 500 as it stood on 2024-12-31 (amendment 3):

![Holdout equity, dated universe](battery_results/holdout_equity_dated.png)

On today's list, the momentum curves take off from April 2026. On the list fixed on
2024-12-31, the same strategies drift around or below the index.

## Classic TA

The verdict on EMA crosses, MACD, RSI, Bollinger, Supertrend, PSAR, Donchian, ADX,
candlesticks, volume spikes and the rest is uniform: **they do not pay for their costs on
NSE stocks, daily or intraday.**

**Layer 1 (signals).** Each rule's events were measured against the cost of a round trip
(charges + slippage at the Rs 1 lakh tier: about 0.9% per daily CNC trade, about 0.34%
per MIS trade).
- Only two daily rule x horizon tests clear costs on average, and neither passes:
  - `high_52w` at 20 days (+1.34% net per event, BH p = 0.008), which fails the "positive
    in >= 60% of years" test;
  - `hammer` at 20 days (+0.52%), which does not beat random entries.
- Several rules do differ from random entries with very small FDR p-values:
  `rsi2_10_90` (daily and intraday), `doji_after_move` intraday, `nr7_breakout` daily.
  The difference is real but far smaller than the costs: they are "less bad than random",
  not profitable.
- Intraday, every rule's best net mean sits at roughly minus its cost hurdle, because the
  gross moves are near zero.

| group | rule | timeframe | best horizon | best net mean / event | cost hurdle | min BH p | horizons passing a/b/c | signal gate |
|---|---|---|---|---|---|---|---|---|
| candlestick | doji_after_move | daily | 1d | -0.924% | 0.913% | 1 | 0/0/0 | no |
| candlestick | doji_after_move | intraday | 15m | -0.331% | 0.331% | 9.8e-151 | 0/4/0 | no |
| candlestick | engulfing | daily | 1d | -0.774% | 0.876% | 0.00095 | 0/1/0 | no |
| candlestick | engulfing | intraday | 15m | -0.353% | 0.342% | 1 | 0/0/0 | no |
| candlestick | hammer | daily | 20d | +0.518% | 0.993% | 1 | 1/0/1 | no |
| candlestick | hammer | intraday | cutoff | -0.347% | 0.366% | 1 | 0/0/0 | no |
| candlestick | inside_bar_breakout | daily | 20d | -0.546% | 0.925% | 0.049 | 0/1/0 | no |
| candlestick | inside_bar_breakout | intraday | cutoff | -0.337% | 0.346% | 1 | 0/0/0 | no |
| candlestick | morning_evening_star | daily | 5d | -0.667% | 0.846% | 0.31 | 0/0/0 | no |
| candlestick | morning_evening_star | intraday | 15m | -0.365% | 0.350% | 1 | 0/0/0 | no |
| candlestick | nr7_breakout | daily | 20d | -0.689% | 0.877% | 5.8e-07 | 0/1/0 | no |
| candlestick | nr7_breakout | intraday | cutoff | -0.329% | 0.336% | 1 | 0/0/0 | no |
| candlestick | shooting_star | daily | 1d | -0.883% | 1.064% | 1 | 0/0/0 | no |
| candlestick | shooting_star | intraday | 15m | -0.373% | 0.364% | 1 | 0/0/0 | no |
| candlestick | three_soldiers_crows | daily | 1d | -0.809% | 0.927% | 1 | 0/0/0 | no |
| candlestick | three_soldiers_crows | intraday | 60m | -0.339% | 0.343% | 1 | 0/0/0 | no |
| mean_reversion | bollinger_reentry | daily | 1d | -0.832% | 0.891% | 0.79 | 0/0/0 | no |
| mean_reversion | bollinger_reentry | intraday | 15m | -0.348% | 0.337% | 0.45 | 0/0/0 | no |
| mean_reversion | cci_reentry | daily | 1d | -0.859% | 0.892% | 1 | 0/0/0 | no |
| mean_reversion | cci_reentry | intraday | 15m | -0.349% | 0.338% | 1 | 0/0/0 | no |
| mean_reversion | rsi14_30_70 | daily | 1d | -0.811% | 0.902% | 1 | 0/0/0 | no |
| mean_reversion | rsi14_30_70 | intraday | 15m | -0.344% | 0.332% | 1 | 0/0/0 | no |
| mean_reversion | rsi2_10_90 | daily | 1d | -0.921% | 0.887% | 1.3e-12 | 0/4/0 | no |
| mean_reversion | rsi2_10_90 | intraday | 15m | -0.328% | 0.334% | 0 | 0/4/0 | no |
| mean_reversion | stochastic_cross | daily | 5d | -0.815% | 0.862% | 0.019 | 0/1/0 | no |
| mean_reversion | stochastic_cross | intraday | 15m | -0.344% | 0.335% | 1 | 0/0/0 | no |
| mean_reversion | williams_r_reentry | daily | 1d | -0.821% | 0.865% | 0.071 | 0/0/0 | no |
| mean_reversion | williams_r_reentry | intraday | 15m | -0.351% | 0.338% | 1 | 0/0/0 | no |
| trend | adx_di_cross | daily | 1d | -1.001% | 0.882% | 1 | 0/0/0 | no |
| trend | adx_di_cross | intraday | cutoff | -0.332% | 0.339% | 1 | 0/0/0 | no |
| trend | close_cross_ema20 | daily | 20d | -0.793% | 0.894% | 1 | 0/0/0 | no |
| trend | close_cross_ema20 | intraday | 60m | -0.348% | 0.342% | 1 | 0/0/0 | no |
| trend | donchian_20 | daily | 20d | -0.420% | 0.852% | 1 | 0/0/0 | no |
| trend | donchian_20 | intraday | cutoff | -0.322% | 0.332% | 1 | 0/0/0 | no |
| trend | donchian_55 | daily | 20d | -0.160% | 0.850% | 0.17 | 0/0/0 | no |
| trend | donchian_55 | intraday | cutoff | -0.317% | 0.330% | 1 | 0/0/0 | no |
| trend | ema_cross_20_50 | daily | 20d | -0.529% | 0.901% | 1 | 0/0/0 | no |
| trend | ema_cross_20_50 | intraday | cutoff | -0.329% | 0.338% | 1 | 0/0/0 | no |
| trend | ema_cross_50_200 | daily | 20d | -0.816% | 0.915% | 1 | 0/0/0 | no |
| trend | ema_cross_50_200 | intraday | cutoff | -0.308% | 0.338% | 1 | 0/0/0 | no |
| trend | ema_cross_9_21 | daily | 20d | -0.552% | 0.890% | 1 | 0/0/0 | no |
| trend | ema_cross_9_21 | intraday | 60m | -0.336% | 0.339% | 1 | 0/0/0 | no |
| trend | high_52w | daily | 20d | +1.337% | 0.786% | 0.008 | 1/1/0 | no |
| trend | macd_signal_cross | daily | 20d | -0.759% | 0.892% | 0.31 | 0/0/0 | no |
| trend | macd_signal_cross | intraday | 60m | -0.340% | 0.339% | 1 | 0/0/0 | no |
| trend | macd_zero_cross | daily | 20d | -0.467% | 0.896% | 1 | 0/0/0 | no |
| trend | macd_zero_cross | intraday | cutoff | -0.334% | 0.339% | 1 | 0/0/0 | no |
| trend | psar_flip | daily | 1d | -0.862% | 0.883% | 1 | 0/0/0 | no |
| trend | psar_flip | intraday | 60m | -0.327% | 0.332% | 1 | 0/0/0 | no |
| trend | supertrend_flip | daily | 20d | -0.749% | 0.854% | 1 | 0/0/0 | no |
| trend | supertrend_flip | intraday | cutoff | -0.327% | 0.336% | 1 | 0/0/0 | no |
| volume | volume_spike | daily | 20d | -0.589% | 0.959% | 1 | 0/0/0 | no |
| volume | volume_spike | intraday | 60m | -0.352% | 0.355% | 1 | 0/0/0 | no |

**Layer 2 (wrapped as strategies, Rs 1 lakh, current NIFTY 500).** Before costs, most
rules make roughly 0 to +6%/yr. After costs, all of them trail NIFTY 500:
- by 11 to 48 points/yr daily (CNC);
- by 70 to 100 points/yr intraday (MIS), where turnover turns small gross edges into ruin.

The intraday "random pct 100" is not a success. The random strategies pick stocks
uniformly, including illiquid ones, so they pay more slippage than the real rules, which
prefer liquid stocks. Gate (c) passes, but (a) and (b) fail by a mile.

| strategy | daily gross CAGR | daily net excess vs NIFTY 500 | daily random pct | intraday gross CAGR | intraday net excess vs NIFTY 50 | intraday random pct |
|---|---|---|---|---|---|---|
| adx_di_cross | +1.3 | -23.1 | 8 | +2.9 | -87.9 | 100 |
| bollinger_reentry | -0.5 | -27.7 | 0 | -3.7 | -87.1 | 100 |
| cci_reentry | -2.7 | -47.4 | 0 | -5.7 | -95.0 | 100 |
| close_cross_ema20 | -2.7 | -48.0 | 0 | -1.3 | -100.6 | 100 |
| doji_after_move | +1.1 | -21.4 | 1 | -1.7 | -85.9 | 100 |
| donchian_20 | -4.2 | -47.6 | 0 | +17.5 | -70.5 | 100 |
| donchian_55 | -0.2 | -22.0 | 0 | +8.5 | -71.2 | 100 |
| ema_cross_20_50 | -1.5 | -29.5 | 0 | +3.8 | -77.1 | 100 |
| ema_cross_50_200 | -0.1 | -21.0 | 0 | +10.4 | -78.6 | 100 |
| ema_cross_9_21 | +4.6 | -14.3 | 80 | +11.8 | -80.7 | 100 |
| engulfing | -0.7 | -43.6 | 0 | -1.6 | -93.7 | 100 |
| hammer | +2.6 | -17.3 | 8 | +0.3 | -81.7 | 100 |
| high_52w | +1.8 | -17.7 | 8 | - | - | - |
| inside_bar_breakout | -1.5 | -31.3 | 0 | +10.7 | -74.2 | 100 |
| macd_signal_cross | -1.9 | -48.1 | 0 | +3.5 | -94.9 | 100 |
| macd_zero_cross | -0.9 | -30.5 | 1 | +5.2 | -80.5 | 100 |
| morning_evening_star | +3.9 | -13.4 | 20 | -0.6 | -83.7 | 100 |
| nr7_breakout | +1.1 | -20.3 | 3 | +7.1 | -80.7 | 100 |
| post_results_drift_proxy | -2.9 | -30.8 | 0 | - | - | - |
| psar_flip | -1.5 | -47.3 | 0 | +8.9 | -90.4 | 100 |
| rsi14_30_70 | +0.1 | -22.5 | 0 | +0.3 | -77.2 | 100 |
| rsi2_10_90 | +2.4 | -47.5 | 2 | -3.8 | -99.5 | 100 |
| shooting_star | +0.0 | -11.4 | - | +3.6 | -73.4 | 100 |
| stochastic_cross | +1.6 | -23.8 | 6 | -6.9 | -94.6 | 100 |
| supertrend_flip | -1.3 | -26.6 | 0 | +5.6 | -80.7 | 100 |
| three_soldiers_crows | +3.2 | -10.7 | 62 | +4.2 | -81.6 | 100 |
| volume_spike | +6.2 | -12.4 | 92 | +6.1 | -84.1 | 100 |
| williams_r_reentry | -0.7 | -47.5 | 0 | -2.8 | -96.9 | 100 |

The **post-results drift proxy** (a >= 4% gap on >= 3x volume) also fails everywhere: its
gross return is about 0 and its net return is -3.5% to -31%/yr depending on tier. It is
only a proxy (there is no earnings calendar), so this does not test true post-earnings
drift.

## Quant strategies

These are monthly rebalanced factor portfolios, each compared with its NSE factor index.
Factor-index figures use CAGR only (Kite's factor-index series contain glitches).

In-sample, 2011-2024, current NIFTY 500 universe, pre-registered variants. Benchmark
CAGRs: NIFTY 500 11.35%, Nifty200 Momentum 30 18.29%, Nifty100 Low Volatility 30 about
12.6%.

| strategy | capital Rs | IS CAGR | excess vs NIFTY 500 | factor index | excess vs factor index | Sharpe | max DD | random pct | WF OOS excess | (a)-(d) |
|---|---|---|---|---|---|---|---|---|---|---|
| high_52w | 10,000 | 5.2 | -6.1 | - | - | 0.34 | -71.6 | 56 | -1.4 | no |
| high_52w | 100,000 | 14.5 | +3.1 | - | - | 0.86 | -42.0 | 80 | +1.7 | no |
| high_52w | 500,000 | 16.2 | +4.8 | - | - | 1.00 | -40.7 | 88 | +2.0 | no |
| high_52w | 2,500,000 | 15.9 | +4.5 | - | - | 1.01 | -38.7 | 96 | +2.9 | yes |
| high_52w_filter | 10,000 | 10.5 | -0.9 | - | - | 0.61 | -50.5 | 88 | -1.4 | no |
| high_52w_filter | 100,000 | 13.2 | +1.9 | - | - | 0.92 | -31.0 | 98 | +1.7 | no |
| high_52w_filter | 500,000 | 12.6 | +1.2 | - | - | 0.95 | -32.7 | 96 | +2.0 | no |
| high_52w_filter | 2,500,000 | 13.0 | +1.6 | - | - | 1.01 | -31.7 | 100 | +2.9 | no |
| low_volatility | 10,000 | 10.2 | -1.1 | NIFTY100 LOW VOLATILITY 30 | -2.3 | 0.76 | -37.7 | 14 | -2.9 | no |
| low_volatility | 100,000 | 15.3 | +3.9 | NIFTY100 LOW VOLATILITY 30 | +2.7 | 1.27 | -27.8 | 22 | +1.2 | no |
| low_volatility | 500,000 | 16.5 | +5.2 | NIFTY100 LOW VOLATILITY 30 | +4.0 | 1.41 | -24.4 | 30 | +1.2 | no |
| low_volatility | 2,500,000 | 16.1 | +4.7 | NIFTY100 LOW VOLATILITY 30 | +3.5 | 1.36 | -25.8 | 40 | +2.0 | no |
| low_volatility_filter | 10,000 | 10.0 | -1.4 | NIFTY100 LOW VOLATILITY 30 | -2.6 | 0.90 | -30.0 | 40 | -2.9 | no |
| low_volatility_filter | 100,000 | 9.8 | -1.6 | NIFTY100 LOW VOLATILITY 30 | -2.8 | 1.09 | -19.2 | 12 | +1.2 | no |
| low_volatility_filter | 500,000 | 12.0 | +0.6 | NIFTY100 LOW VOLATILITY 30 | -0.6 | 1.38 | -17.0 | 22 | +1.2 | no |
| low_volatility_filter | 2,500,000 | 12.1 | +0.7 | NIFTY100 LOW VOLATILITY 30 | -0.5 | 1.39 | -17.0 | 36 | +2.0 | no |
| momentum_12_1 | 10,000 | 36.5 | +25.2 | NIFTY200 MOMENTUM 30 | +18.2 | 1.15 | -62.0 | 100 | +25.9 | yes |
| momentum_12_1 | 100,000 | 43.7 | +32.4 | NIFTY200 MOMENTUM 30 | +25.4 | 1.68 | -39.5 | 100 | +32.5 | yes |
| momentum_12_1 | 500,000 | 38.7 | +27.4 | NIFTY200 MOMENTUM 30 | +20.4 | 1.71 | -40.1 | 100 | +23.7 | yes |
| momentum_12_1 | 2,500,000 | 33.0 | +21.6 | NIFTY200 MOMENTUM 30 | +14.7 | 1.55 | -43.2 | 100 | +17.6 | yes |
| momentum_12_1_filter | 10,000 | 23.3 | +12.0 | NIFTY200 MOMENTUM 30 | +5.0 | 0.95 | -69.8 | 99 | +25.9 | yes |
| momentum_12_1_filter | 100,000 | 30.4 | +19.0 | NIFTY200 MOMENTUM 30 | +12.1 | 1.52 | -45.9 | 100 | +32.5 | yes |
| momentum_12_1_filter | 500,000 | 29.0 | +17.6 | NIFTY200 MOMENTUM 30 | +10.7 | 1.65 | -37.7 | 100 | +23.7 | yes |
| momentum_12_1_filter | 2,500,000 | 25.2 | +13.8 | NIFTY200 MOMENTUM 30 | +6.9 | 1.50 | -35.2 | 100 | +17.6 | yes |
| momentum_lowvol_combo | 10,000 | 20.8 | +9.5 | NIFTY200 MOMENTUM 30, NIFTY100 LOW VOLATILITY 30 | +5.4 | 1.20 | -22.0 | 80 | +3.9 | no |
| momentum_lowvol_combo | 100,000 | 21.5 | +10.1 | NIFTY200 MOMENTUM 30, NIFTY100 LOW VOLATILITY 30 | +6.1 | 1.44 | -26.4 | 86 | +4.6 | no |
| momentum_lowvol_combo | 500,000 | 22.4 | +11.0 | NIFTY200 MOMENTUM 30, NIFTY100 LOW VOLATILITY 30 | +7.0 | 1.55 | -28.2 | 93 | +7.0 | no |
| momentum_lowvol_combo | 2,500,000 | 22.0 | +10.6 | NIFTY200 MOMENTUM 30, NIFTY100 LOW VOLATILITY 30 | +6.6 | 1.54 | -28.3 | 99 | +5.5 | yes |
| momentum_lowvol_combo_filter | 10,000 | 11.1 | -0.3 | NIFTY200 MOMENTUM 30, NIFTY100 LOW VOLATILITY 30 | -4.3 | 0.87 | -18.2 | 53 | +3.9 | no |
| momentum_lowvol_combo_filter | 100,000 | 15.7 | +4.4 | NIFTY200 MOMENTUM 30, NIFTY100 LOW VOLATILITY 30 | +0.3 | 1.35 | -22.8 | 82 | +4.6 | no |
| momentum_lowvol_combo_filter | 500,000 | 16.9 | +5.5 | NIFTY200 MOMENTUM 30, NIFTY100 LOW VOLATILITY 30 | +1.5 | 1.53 | -19.7 | 94 | +7.0 | no |
| momentum_lowvol_combo_filter | 2,500,000 | 15.8 | +4.4 | NIFTY200 MOMENTUM 30, NIFTY100 LOW VOLATILITY 30 | +0.4 | 1.45 | -19.7 | 98 | +5.5 | yes |

- **Momentum 12-1.** This is the standout in-sample result: +21.6 to +32.4 points/yr over
  NIFTY 500 and +14.7 to +25.4 points/yr over the Momentum 30 index, at the 100th random
  percentile, with positive walk-forward OOS years. Drawdowns are large (-40% to -62%).
  - On the holdout with today's list it continued: +4 to +100 points over NIFTY 500.
  - On the 2024-12-31 list it was roughly the index: median excess about -1 point, range
    -15.7 to +2.1.
  - The Rs 10,000 tier (3 stocks) swings hardest: 104.8%/yr on today's list against
    -11.4%/yr on the dated list.
- **Momentum with the 200-day market filter.** In-sample it gave up about 10 points/yr
  for shallower drawdowns. In the holdout, a choppy market made the filter whipsaw, and it
  fails (e) in 5 of 8 rows; on the dated list it fails all 8.
- **Momentum + low-volatility combo and 52-week high.** Both passed (a)-(d) only at the
  larger tiers. Both lose to NIFTY 500 in every holdout row (-0.9 to -11 points), and the
  filtered combo sits at the 0th to 1st random percentile.
- **Low volatility.** Close to its index in-sample (+2.7 to +4.0 points at Rs 1 lakh and
  above). It never beat its random 95th percentile (gate (c)), so it was not run on the holdout. The Nifty100 Low
  Volatility 30 index made +4.4%/yr in the holdout, level with NIFTY 500.
- **Factor indices in the holdout.** Momentum 30 -3.3%, Alpha 50 -0.4%, Quality 30 -0.6%,
  Low Volatility 30 +4.4%, against NIFTY 500 +4.3% and NIFTY 50 +4.9%. Momentum had a bad
  two years, so beating the Momentum 30 index (amendment 3) is easy. That comparison shows
  that the stock-level strategy did better than the index product, but it is not
  evidence of an edge.

## Capital and costs

In-sample, current NIFTY 500 universe. Costs are charges + slippage as a percentage of
average equity per year. "Entries skipped" totals are summed over all strategies in the
group.

| family | timeframe | capital Rs | strategies | median gross CAGR | median net CAGR | median costs %/yr of equity | entries skipped: > 2% of ADV | entries skipped: unaffordable | best net excess |
|---|---|---|---|---|---|---|---|---|---|
| classic | daily | 10,000 | 27 | -1.7 | -31.9 | 34.6 | 16 | 363551 | -11.4 |
| classic | daily | 100,000 | 27 | -0.1 | -12.4 | 17.9 | 121 | 130056 | -10.7 |
| classic | daily | 500,000 | 27 | +0.7 | -7.2 | 13.9 | 960 | 36372 | -11.2 |
| classic | daily | 2,500,000 | 27 | +1.2 | -6.0 | 13.6 | 5198 | 2363 | -11.3 |
| classic | intraday | 10,000 | 26 | +5.1 | -77.9 | 155.8 | 0 | 329462 | -62.3 |
| classic | intraday | 100,000 | 26 | +3.5 | -80.3 | 173.9 | 0 | 271164 | -70.5 |
| classic | intraday | 500,000 | 26 | +1.8 | -84.7 | 205.5 | 0 | 240280 | -79.1 |
| classic | intraday | 2,500,000 | 26 | +1.3 | -89.9 | 257.0 | 0 | 135292 | -86.8 |
| event | daily | 10,000 | 1 | +0.4 | -30.7 | 23.0 | 2 | 1067 | -42.1 |
| event | daily | 100,000 | 1 | -2.9 | -19.4 | 14.9 | 21 | 274 | -30.8 |
| event | daily | 500,000 | 1 | +0.5 | -4.9 | 7.4 | 106 | 9 | -16.3 |
| event | daily | 2,500,000 | 1 | +0.8 | -3.5 | 5.2 | 268 | 0 | -14.8 |
| quant | daily | 10,000 | 16 | +13.6 | +11.5 | 2.9 | 10 | 273 | +28.1 |
| quant | daily | 100,000 | 16 | +16.0 | +14.9 | 2.5 | 135 | 2296 | +32.4 |
| quant | daily | 500,000 | 16 | +17.2 | +16.4 | 2.7 | 489 | 14188 | +27.4 |
| quant | daily | 2,500,000 | 16 | +16.5 | +15.8 | 3.2 | 3619 | 35624 | +21.6 |

- **Higher capital helped the trading strategies.**
  - Classic daily costs fall from about 35%/yr of equity at Rs 10,000 to about 14% at
    Rs 25 lakh. The flat Rs 15.34 DP charge per sell and whole-share rounding weigh hardest
    on Rs 3,333 positions.
  - At Rs 10,000, 363,551 classic entries could not be afforded at all (one share cost
    more than the slot).
  - The event proxy improves from -42 to -15 points/yr of excess for the same reason.

  None of this makes them profitable: a gross return of about 0 stays negative after any
  cost.
- **Capital barely matters for quant.** Costs stay at 2.5% to 3.2%/yr at every tier,
  because monthly rebalancing with a keep-buffer trades little.
- **Market impact hurt the biggest tier.**
  - Momentum's in-sample excess peaks at Rs 1 lakh (+32.4) and falls to +27.4 at
    Rs 5 lakh and +21.6 at Rs 25 lakh.
  - At Rs 25 lakh, 3,619 quant entries were skipped for exceeding 2% of the median daily
    traded value.
  - Impact (0.1 x sqrt(order / ADV)) rises with size.
  - The same pattern appears in the holdout: +56 at Rs 1 lakh against +21 at Rs 25 lakh
    on today's list.
- **Intraday (MIS) is hopeless at every size.** Median costs run 156% to 257% of equity
  per year, and they rise with capital as more slots mean more round trips. Gross edges of
  +1% to +5%/yr cannot carry that.

## Caveats

- **Survivorship bias.**
  - The pre-registered universe is today's NIFTY 500 applied to all history: delisted and
    dropped stocks are missing, and current members appear years before they were index
    sized.
  - The top-200-by-liquidity subset reduces this but does not remove it.
  - The amendment-3 robustness run measures the effect on the holdout, and it is large:
    for momentum it is the difference between "beats the market by 20+ points" and "about
    the market".
  - The in-sample results carry the same bias and are probably inflated by a similar
    mechanism. The dated universe was not run in-sample.
  - 6 Dec-2024 members are gaps with no Kite data (GSPL, GUJGASLTD, ISEC, JBCHEPHARM, PEL,
    RAJESHEXPO). See [data/static/nifty500_2024-12-31.md](../data/static/nifty500_2024-12-31.md).
- **Price-only data.** Kite index series exclude dividends, and so do the strategies.
  Comparisons are like for like, but every absolute CAGR understates total return by the
  dividend yield (about 1-1.5%/yr).
- **Benchmarks are buy-and-hold indices with no costs.** A real index fund pays a small
  expense ratio.
- **Proxy event.** `post_results_drift_proxy` stands in for results days with a gap +
  volume filter. It is not an earnings calendar.
- **Post-hoc items.**
  - The 24 no-buffer quant rows were added after pre-registration (for the walk-forward)
    and are labelled post-hoc. They do not change the verdict:
    `momentum_12_1_nobuffer` behaves like `momentum_12_1`, including its collapse on the
    dated list.
  - Amendment 3 (dated universe + Momentum 30 comparison) was adopted after the in-sample
    Layer 2 results and before the unlock. It is reporting only and changes no gate.
- **Intraday.** The benchmark is NIFTY 50, because NIFTY 500 has no 1-minute data. The
  in-sample covers only about 15 months, so walk-forward gate (d) was not evaluable. Exits
  are at 15:10 (amendment 1).
- **Small holdout.** About two years and one market regime (a flat, choppy NIFTY 500, a
  falling momentum factor). One holdout cannot confirm or kill a factor. Here it mainly
  showed how much the universe choice matters.
- **Concentration.** The Rs 10,000 tier holds 3 stocks. Its holdout numbers (+104.8%/yr
  on today's list, -11.4%/yr on the dated list) rest on about 25 trades and are noise, not
  information.
- **No trade inspection.** I did not inspect individual holdout trades: a second read
  would have needed another unlock. The figures come from the same engine, data cleaning
  and split guard as in-sample.
- **Statistics.**
  - Layer 1 day-clustered t-statistics treat days as independent, and multi-day horizons
    overlap.
  - Gate (b) relies on matched random baselines, which avoid that problem.
  - Random strategies in Layer 2 match trade count, holding periods, product, tier and
    costs, but not stock liquidity.

## Files

In `docs/battery_results/`:
- `holdout.csv`: every selected row on both universes, all holdout metrics.
- `holdout_benchmarks.csv`
- `master_table.csv`
- `layer1_table.csv`
- `holdout_equity.png`, `holdout_equity_dated.png`
- `run.json`: window, inputs, index glitches, gaps.
- `unlock.json`

In-sample reports stay in `journal/battery/` (gitignored).
