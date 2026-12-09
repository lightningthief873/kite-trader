# Research log

Four phases, each written as hypothesis, method, result and lesson. The figures come from
the run outputs in `journal/`, which is gitignored (local raw outputs). The run IDs below
name those folders. Phase 3's outputs are committed in [battery_results/](battery_results/).
A figure marked "not retained" was not kept on disk.

| Phase | Question | Verdict |
|---|---|---|
| 1 | Can an intraday MIS bot make Rs 60/day on Rs 10,000? | No: profit factor 0.30 |
| 1b | Do the bot's setups have any raw edge before execution details? | No: best setup -0.076% net of a 0.15% hurdle |
| 2 | Can weekly CNC swing trades make Rs 100/week? | No: best out-of-sample Rs -2.97/week |
| 3 | Does any textbook rule or factor beat costs, random selection and the market under a pre-registered protocol? | No clean edge; momentum's holdout lead was mostly survivorship bias |

---

## Phase 1: intraday MIS trading system

**Hypothesis.** Opening-range breakout (ORB), VWAP reversion and gap setups on NIFTY 100
stocks, traded 09:30 to 10:30 with risk-based sizing, can net Rs 60 a day on Rs 10,000
after Zerodha's intraday charges.

**Method.**
- A complete trading system: manual-2FA login, Kite broker wrapper, a PAPER broker with an
  identical interface, a rate limiter, scanners, OCO stop/target management, a daily max
  loss, a kill switch and a journal.
- An event-driven backtester that replays 1-minute candles through the same scanners and
  risk manager and charges every order. Code: [kite_trader/intraday/](../kite_trader/intraday/).
- A 60-trading-day backtest, 2026-09-04 .. 2026-12-03, on 83-84 eligible symbols a day
  (run `journal/backtests/20261204-145629`).

**Result.**

| Strategy | Trades | Win rate | Profit factor | Net Rs | Charges as % of gross profit |
|---|---|---|---|---|---|
| gap | 100 | 28.0% | 0.25 | -555.30 | 85.1% |
| orb | 64 | 34.4% | 0.29 | -657.48 | 82.2% |
| vwap_reversion | 24 | 54.2% | 0.52 | -112.48 | 54.3% |
| **combined** | **188** | **33.5%** | **0.30** | **-1,325.26** | **77.0%** |

The daily Rs 60 target was hit on 0 of 60 days. Charges alone (Rs 619.25) were 77% of all
gross profit.

**Learned.** Losing even before charges (gross Rs -706) means the setups had no edge, so
better execution would not have helped. Sixty days is also too few to separate an edge from
noise. That led to Phase 1b: measure the setups' raw signal quality over a much longer
window, with no execution details at all.

---

## Phase 1b: intraday event study

**Hypothesis.** At least one intraday setup has a forward return above the cost of a round
trip (0.15% hurdle) at some horizon, measured over two years rather than 60 days.

**Method.**
- Event study on 100 symbols, events 2024-12-02 .. 2026-12-04, entry window 09:30-10:15,
  entry at the signal candle's close (run `journal/event_studies/20261205-215713`).
- Forward returns in the trade direction at +5, +15, +30 and +60 minutes, plus MFE/MAE.
  Each result is split by year, month, NIFTY 50 direction at 09:30 and side.
- 9 setups: the live ORB, VWAP stretch, gap-go and gap-fill; ORB unfiltered and
  NIFTY-aligned; relative-strength VWAP pullback; opening drive; gap-fill longs on
  NIFTY-down days.
- Code: [kite_trader/research/event_study.py](../kite_trader/research/event_study.py).
- An earlier 5-month run (2026-07-01 .. 2026-12-04, `20261205-211250`) gave the same
  picture.

**Result.** No setup cleared the hurdle at any horizon. Best net mean per setup (mean
return minus 0.15%):

| Setup | Events | Days | Best horizon | Mean | Net |
|---|---|---|---|---|---|
| opening_drive | 706 | 320 | +60m | +0.074% | **-0.076%** |
| gap_go | 1,610 | 384 | +60m | +0.073% | -0.077% |
| gap_fill_long_nifty_down | 1,140 | 158 | +60m | +0.062% | -0.088% |
| gap_fill | 2,982 | 455 | +60m | +0.030% | -0.120% |
| orb (live filters) | 1,501 | 443 | +30m | +0.006% | -0.144% |
| orb_unfiltered | 26,307 | 497 | +30m | +0.005% | -0.145% |
| orb_nifty_aligned | 15,802 | 496 | +30m / +60m | -0.000% | -0.150% |
| vwap_stretch | 28,795 | 497 | +5m | -0.002% | -0.152% |
| rs_leader_pullback | 1,985 | 473 | +30m | -0.007% | -0.157% |

The intraday track was closed and tagged `intraday-research-v1`.

**Learned.** The best raw edges are a few hundredths of a percent, against a 0.15% cost of
a round trip, so they are not close. Intraday MIS on a small account is a cost problem
before it is a signal problem. Next question: does a longer holding period, where costs are
a smaller share of each move, change the answer?

---

## Phase 2: weekly CNC track

**Hypothesis.** Delivery (CNC) swing trades held Monday to Friday, always flat by the
weekend, can net Rs 100 a week on Rs 10,000 (target not compounded) and beat buying NIFTY 50
every Monday and selling every Friday.

**Method.**
- Three strategies: weekly momentum, weekly reversal and a midweek pullback. Each position
  has a stop, a target and a Friday 15:15 time exit. Max 3 positions, a Rs 150 weekly max
  loss and full delivery charges, including the flat Rs 15.34 DP charge per scrip per sell
  day.
- 883 weeks (2010-01-04 .. 2026-11-30) on today's NIFTY 200, with slippage 0.1%.
- A robustness study: a parameter neighbourhood grid (108 points for momentum),
  walk-forward (4 years in-sample, then 1 year out-of-sample, OOS years 2014-2026),
  slippage stress at 0.2% and 0.3%, risk-based sizing and target lock off
  (run `journal/weekly_robustness/20261206-005144`). Code: [kite_trader/weekly/](../kite_trader/weekly/).

**Result.** All three lose money after charges. None comes near Rs 100 a week:

| Strategy | Avg weekly net (full) | Walk-forward OOS avg weekly net | Weeks >= Rs 100 | Charges per year | Gross per trade vs needed |
|---|---|---|---|---|---|
| weekly_momentum | Rs -7.23 | Rs -7.93 | 2.4% | Rs 340 | -0.12% vs 4.06% |
| weekly_reversal | Rs -10.31 | Rs -4.36 | 6.0% | Rs 517 | -0.04% vs 3.70% |
| midweek_pullback | Rs -1.23 | Rs -2.97 | 0.6% | Rs 66 | -0.04% vs 4.02% |
| NIFTY 50 Mon-Fri, gross | Rs +12.43 | | 31.9% | | |
| NIFTY 50 Mon-Fri, net of one round trip a week | Rs -25.21 | | 24.9% | | |

- None of the 108 momentum grid points had an average weekly net above 0. The best was
  Rs -1.34.
- In the walk-forward, in-sample winners did not hold up out of sample. For example, in
  2018 the chosen point made Rs +2.36 in-sample and Rs -28.56 out-of-sample.

**Learned.**
- The gross edge per trade is negative, while about 4% per trade would be needed to net
  Rs 100 a week on Rs 10,000. That is not a parameter problem.
- Even the buy-NIFTY-every-week benchmark loses after charges at this size.
- Picking the best grid point is how a backtest lies. Only walk-forward and neighbourhood
  numbers are trustworthy.
- Both small-account tracks had now failed with home-grown setups. The next question was
  broader: do the *textbook* rules and published factors work on Indian stocks at all,
  across account sizes, when tested so that the test cannot be fooled?

---

## Phase 3: pre-registered battery

**Hypothesis.** Among 27 classic technical rules and 4 factor strategies, at least one
beats costs, beats random selection and beats NIFTY 500, both in-sample and on a holdout
that was never looked at.

**Method.** Full detail in [METHODOLOGY.md](METHODOLOGY.md).
- Rules, textbook parameters, horizons, costs and pass gates were committed before any
  result: commit `cb0bfc2` "pre-registration", 2026-12-06 13:56 IST,
  [PREREGISTRATION.md](PREREGISTRATION.md).
- Current NIFTY 500 universe with point-in-time eligibility and a top-200-by-liquidity
  subset. Daily bars from 2010, 5-minute bars over about 2 years. Holdout from 2025-01-01,
  locked in code.
- Layer 1: signal battery, with 200 matched random-entry draws per test and
  Benjamini-Hochberg FDR across all 212 tests.
- Layer 2: tournament of strategies across 4 capital tiers (Rs 10k to 25 lakh), each
  against 200 matched random strategies, plus walk-forward.
- Amendment 3, committed before the unlock, adds a robustness run on the NIFTY 500 as of
  2024-12-31.
- One logged holdout unlock: 2026-12-09 11:46 IST, commit `674969a`.

**Result.**
- **Layer 1:** 1,427,879 daily and 11,060,335 intraday rule events. **0 of 212**
  rule x horizon x timeframe tests pass all three signal gates. Only 2 daily tests had a
  positive net mean.
- **Layer 2:** 456 strategy x tier rows.
  - Every classic and event strategy lags the market by 10 to 90 points a year.
  - Intraday costs are 156% to 257% of equity per year.
  - 25 pre-registered rows pass gates (a)-(d), all momentum or 52-week-high based.
    Best in-sample: momentum_12_1 at +32.4 pts/yr over NIFTY 500 (Rs 1 lakh tier).
- **Holdout** (2025-01-01 .. 2026-12-08, NIFTY 500 +4.3%/yr):
  - On today's list, 11 of 25 rows pass gate (e). Plain 12-1 momentum beats NIFTY 500 by
    +4 to +100 pts/yr.
  - On the 2024-12-31 list, the same strategy scores -15.7 to +2.1 pts/yr, beats the index
    in 3 of 8 rows and never reaches its random 95th percentile.
  - Nifty200 Momentum 30 fell 3.3%/yr.

Details: [BATTERY_RESULTS.md](BATTERY_RESULTS.md).

**Learned.**
- **The universe was the result.** Today's NIFTY 500 contains the stocks that rallied into
  it during 2025-26, and momentum finds exactly those stocks. By the letter of the
  pre-registration `momentum_12_1` passes all five gates. Only the robustness run, chosen
  before the unlock, showed that this was mostly survivorship bias. Without it, the
  project would have reported a +56 pts/yr edge.
- **Costs set the floor.** Classic rules earn about 0% gross, so no cost model can save
  them. Small accounts pay the most, through the flat DP charge and whole-share rounding.
- **Pre-registration paid for itself.** It made the negative result credible and stopped
  the search from quietly continuing until something "worked".
- **What remains.** 12-1 momentum is the only idea worth forward paper trading, with
  expectations near the index. The holdout is spent.
