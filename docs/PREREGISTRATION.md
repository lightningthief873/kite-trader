# Battery research track: pre-registration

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

## Layer 1: classic rules (textbook parameters, no tuning)
Trend / momentum:
- EMA cross 9/21, 20/50, 50/200 (golden/death cross); close crossing EMA 20
- MACD(12,26,9) signal-line cross; MACD zero-line cross
- Supertrend(10,3) flip; Parabolic SAR flip (0.02, 0.2)
- Donchian breakout 20 and 55; ADX(14) > 25 with +DI/-DI cross
- 52-week high breakout (daily only)
Mean reversion:
- RSI(14) crossing back above 30 / below 70; RSI(2) < 10 / > 90
- Bollinger(20,2) close outside band then back inside
- Stochastic(14,3,3) %K/%D cross from below 20 / above 80
- CCI(20) crossing back from beyond +/-100; Williams %R(14) from beyond -80/-20
Candlestick / price patterns (trend context: close vs 20-period SMA):
- Bullish/bearish engulfing; hammer; shooting star; doji after 3-bar move
- Morning star / evening star; three white soldiers / three black crows
- Inside-bar breakout; NR7 breakout
Volume:
- Volume > 2x 20-period average with close in top/bottom 25% of range

Timeframes: daily bars (CNC) and 5-min bars (MIS, events 09:30-14:30).
Entry: next bar's open. Horizons: daily 1, 5, 10, 20 trading days; intraday 15m, 30m, 60m,
and to the exit cutoff. Cost hurdle: round-trip charges + slippage at the Rs 1,00,000 tier.
Baseline: 200 matched random-entry draws per rule x timeframe.

## Layer 2: strategies
Classic-rule wrappers (EVERY Layer 1 rule):
- Swing (daily, CNC): exit on opposite signal, or 2 x ATR(14) stop, or 20-day time stop
- Intraday (5-min, MIS): exit on opposite signal, or 1.5 x ATR(14, 5-min) stop, or exit cutoff
- Slot ranking when signals exceed free slots: most liquid first
Quant strategies (CNC, monthly rebalance on last trading day, top-N = tier positions):
- momentum_12_1 (12-month return skipping last month, volatility-adjusted)
- low_volatility (lowest 1-year daily volatility)
- high_52w (closest to 52-week high)
- momentum_lowvol_combo (average rank of momentum and low volatility)
- each with and without market filter (NIFTY 500 > 200-day SMA, else cash)
- keep-buffer: hold existing names still in top 2N
Event strategy (CNC): post_results_drift proxy: open gap >= 4% with volume >= 3x 20-day
average, NIFTY 500 |gap| < 1%; enter next day open, long only, hold 20 trading days,
2.5 x ATR stop.
Capital tiers: Rs 10,000 / 1,00,000 / 5,00,000 / 25,00,000 with max positions 3 / 10 / 20 / 30.
Baselines: NIFTY 50, NIFTY 500 buy-and-hold, matching factor index, 200 random strategies
with the same trade count, holding periods, product and tier.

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

## Pre-results amendments

Each amendment is committed after the "pre-registration" commit and before any battery or
tournament result exists, unless its timing disclosure says otherwise. No amendment
changes a gate.

1. **Intraday exit cutoff 15:10 (2026-12-06).** From 2026-08-03 NSE runs a Closing
   Auction Session for F&O stocks: their continuous trading ends at 15:15, while non-F&O
   stocks trade continuously until 15:30. "The exit cutoff" above is **15:10 IST for all
   stocks** (`intraday.exit_cutoff` in `config/battery.yaml`): every intraday exit and the
   "to the exit cutoff" horizon end there. Intraday code reads each day's last continuous
   bar from the data and never assumes the session end; a day whose data ends before 15:10
   (special sessions) exits on its last bar. Every intraday report states this cutoff.

2. **Data cleaning (2026-12-06).** Reason: the data QA report
   (`journal/battery/data_qa.md`) showed broken series that would put impossible returns
   into every test: junk bars years before a listing followed by a jump (e.g. DELHIVERY,
   MEDANTA, STARHEALTH, SBICARD, COHANCE, MAZDOCK, RAINBOW, HOMEFIRST, 360ONE), PRIVISCL's
   repeated alternating +100% / -50% overnight moves, and zero-volume days on which
   nothing can trade. From this amendment on, all battery and tournament code applies:
   - **Last contiguous segment.** Each stock's daily history is trimmed to its last
     contiguous segment: everything before its most recent gap of >= 20 missing trading
     days (against the NIFTY 500 calendar) is dropped (`data.universe.trim_gap_days`).
     The 252-day history rule counts from the trimmed start. Note this also drops
     genuine history before long suspensions (QA lists every trimmed stock).
   - **PRIVISCL excluded** from the universe entirely (`data.universe.exclude`).
   - **Zero-volume bars are not tradable.** No rule may fire on them, no entry or exit
     fills on them, and a forward return whose entry or exit bar has zero volume is
     dropped (for rule events and random-baseline candidates alike).
   - **Sanity guard (Layer 1).** A forward return beyond +/-50% (daily) or +/-20%
     (intraday) that the index does not explain over the same window (|stock - index|
     also beyond the limit, or no index bar; NIFTY 500 daily, NIFTY 50 intraday since
     NIFTY 500 has no 1-minute data) is dropped and counted, from events and the random
     baseline alike, and every dropped event is listed in the report.

   Timing disclosure: this amendment was adopted after a first Layer 1 in-sample run
   had been produced on the uncleaned data (2026-12-06, not committed; no rule passed
   the signal gate). The cleaning rules come from the data QA findings above, not from
   any rule's results, and none of the gates, rules, horizons or costs change. No
   holdout data was used. That run's report is kept in `journal/battery/` for
   comparison; Layer 1 results are reported on the cleaned data from now on.

3. **Pre-unlock: dated-universe robustness run and a second holdout benchmark
   (2026-12-09).** The pre-registered universe is today's NIFTY 500. A list fixed after the
   holdout period has begun favours stocks that went on to do well. This amendment adds
   a robustness run next to the pre-registered one. It does not replace it.
   - **Dated universe.** The robustness universe is the NIFTY 500 as it stood at the
     holdout start, after the changes effective 2024-12-31
     (`data/static/nifty500_2024-12-31.csv`, key `nifty500_2024-12-31` in
     `data.dated_constituents`).
     - It was rebuilt from NSE Indices press releases and two archived official lists
       (2024-02-07 and 2025-06-16).
     - Every change is listed with its effective date and source in
       `data/static/nifty500_2024-12-31.md`.
     - A forward rebuild (Feb 2024 plus changes) and a backward rebuild (Jun 2025 minus
       changes) agree on all 500 companies.
     - The universe rules (exclusions, point-in-time eligibility, liquidity tiers,
       top-200 subset) are unchanged and apply to this list too.
   - **Gaps.** Members missing from today's Kite instrument dump are matched to today's
     symbol only when the same ISIN is in today's official list (an ISIN-confirmed
     rename). The rest are gaps.
     - Gaps have no data. They are left out, never filled in, and every report on this
       universe lists them with name and ISIN.
     - There are 6 gaps as of the 2026-12-06 dump: GSPL, GUJGASLTD, ISEC, JBCHEPHARM,
       PEL, RAJESHEXPO.
   - **Survivors.** Survivors are the Layer 2 rows that pass strategy gates (a)-(d) in
     the in-sample tournament on the pre-registered universe. A holdout run of a
     survivor is not a new search: no survivor is added, dropped or re-parameterised
     after the holdout is unlocked.
   - **Final report.** The final holdout report gives each survivor, on both universes
     (pre-registered and dated):
     - holdout excess return vs NIFTY 500;
     - holdout excess return vs Nifty200 Momentum 30 (price index, Kite's series;
       CAGR only, because of the factor-index glitches).

     The dated universe shows how much of a result comes from the universe choice. The
     momentum index shows whether a survivor beats a cheap investable momentum product.
   - **Gates unchanged.** Gate (e) is still holdout excess vs NIFTY 500 on the
     pre-registered universe. The dated-universe figures and the Nifty200 Momentum 30
     comparison are reported for every survivor but are not gates. A survivor that
     passes (e) but fails either comparison is reported as such, not removed.

   Timing disclosure: this amendment was adopted after the Layer 2 in-sample results
   (`journal/battery/layer2_*`), and committed before any holdout unlock or holdout run.
   The dated list was rebuilt from index announcements only, not from any price data. No
   holdout data was used.

## Disclosure

Before commit, two diagnostics displayed holdout data (RELIANCE's latest daily close;
August 2026 minute timestamps). No analysis used them.
