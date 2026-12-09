# kite-trader: usage guide

Operational reference for every track: setup, the daily login, scanning, paper trading,
backtests and the research scripts. The project overview and results are in the
[README](../README.md). The hard trading rules are in [CLAUDE.md](../CLAUDE.md). Three
tracks share the infrastructure (login, broker, rate limiter, logging, journal, holiday
calendar):

| Track | Product | Code | Config | Status |
|---|---|---|---|---|
| Intraday | MIS, flat by 10:30 | `kite_trader/intraday/` (engine, scanners, strategies) | `config/settings.yaml` | Research finished: **no setup beat costs** over 2 years (tag `intraday-research-v1`) |
| Weekly | CNC delivery, flat every week | `kite_trader/weekly/` | `config/weekly.yaml` | Research done: **no strategy reaches Rs 100/week out-of-sample**; all three lose money after charges |
| Battery | research finished (no orders) | `kite_trader/research/battery/` | `config/battery.yaml` | Done: final results in `docs/BATTERY_RESULTS.md`. No clean edge: momentum 12-1 passes the pre-registered gates on today's NIFTY 500 but not on the Dec-2024 list. Holdout spent (unlocked once, 2026-12-09) |

Nothing here trades real money unless `mode: LIVE` is set in `config/settings.yaml`
**and** `--live` is passed on the command line (and `LIVE` is typed at the prompt). The
weekly track has no live order path at all yet: it is backtest/research only.

**Read [Risks](#risks-read-before-using-real-money) before using real money.**

## Contents

- [One-time setup](#one-time-setup-windows)
- [Daily login](#daily-login-windows)
- Intraday track: [morning scan](#morning-scan-no-orders), [trading](#trading-paper-by-default),
  [backtesting](#backtesting-intraday), [event study](#intraday-event-study),
  [daily paper routine](#daily-paper-routine-task-scheduler), [weekly review](#weekly-review-and-going-live)
- Weekly track: [overview](#weekly-track-cnc-flat-every-week), [download](#1-download-daily-history),
  [backtest](#2-backtest), [robustness](#3-robustness-study), [results so far](#weekly-research-results-2026-12-06)
- Battery track: [data pipeline](#battery-research-track-data-pipeline), [final holdout evaluation](#battery-final-holdout-evaluation)
- [Risks](#risks-read-before-using-real-money)
- [Development](#development)

## One-time setup (Windows)

```powershell
git clone https://github.com/<your-user>/kite-trader.git
cd kite-trader                    # all commands below run from the project folder
py -3.12 -m venv .venv            # or py -3.14 if 3.12 is not installed
.venv\Scripts\python -m pip install -r requirements.txt
copy .env.example .env            # then put your API key and secret in .env
```

In the Kite developer console (https://developers.kite.trade/apps), set your app's
**Redirect URL** to exactly `http://127.0.0.1:5000/callback`.

## Daily login (Windows)

Kite access tokens expire at **06:00 IST every day**, so log in once each trading
morning **after 06:00** and before 09:15:

```powershell
cd path\to\kite-trader
.venv\Scripts\python scripts\login.py
```

1. The script prints the Kite login URL and opens it in your default browser.
2. Type your Zerodha user ID, password and 2FA code **yourself**. The script never sees
   or stores them.
3. Kite redirects to `http://127.0.0.1:5000/callback`. The script captures the one-time
   `request_token`, exchanges it for an access token, and saves it to
   `.tokens\YYYY-MM-DD.json`. The browser tab says "Login received", and you can close it.

Options:

| Flag           | Effect                                                      |
|----------------|-------------------------------------------------------------|
| `--no-browser` | Only print the URL; open it yourself (e.g. another browser) |
| `--force`      | Log in again even if today's token is still valid           |

Troubleshooting:

- **"cannot listen on 127.0.0.1:5000"**: another program is using port 5000. Close it,
  or change the port in both `auth.redirect_url` and the Kite developer console.
- **Windows Firewall prompt**: allowing Python on *private* networks is enough. The
  server binds only to `127.0.0.1`.
- **"no login callback within 300s"**: run the script again; request tokens are single-use
  and short-lived.
- **Token rejected later in the day** (`BrokerAuthError`): you logged in on another device
  or the token was generated before 06:00. Run `scripts\login.py --force`.

Optional: create a Windows Task Scheduler task at 08:30 on weekdays that runs
`<project folder>\.venv\Scripts\python.exe scripts\login.py` with
"Start in" set to the project folder. It only opens the login page for you; you
still type your credentials.

## Morning scan (no orders)

After the daily login, start the scanner **before 09:14**:

```powershell
.venv\Scripts\python scripts\run_scanner.py                    # all enabled strategies
.venv\Scripts\python scripts\run_scanner.py --strategies orb,gap
```

Pre-market, the script downloads the instrument dump and roughly 70 seconds of history
(both cached per day in `data\cache\`) and builds the universe. At 09:14 it subscribes to
live ticks, builds 1-minute candles from 09:15, scans at 09:30, prints the ranked
shortlist and saves it to `journal\scans\YYYY-MM-DD.json`. If you start late, add
`--backfill` to fetch the missed minutes once.

Keep `data\static\nifty100.csv` current. It is the official file from
https://www.niftyindices.com/IndexConstituent/ind_nifty100list.csv (last downloaded
2026-12-04). NSE rebalances the index in March and September; download it again then and
drop it in as-is. Symbols Kite does not know are skipped with a reason at startup.
Add stocks Zerodha does not allow for MIS to `universe.exclude_symbols`.

## Trading (PAPER by default)

After the daily login, start the trader before 09:10:

```powershell
.venv\Scripts\python scripts\run_trader.py                     # PAPER: live data, simulated fills
.venv\Scripts\python scripts\run_trader.py --strategies orb      # only some strategies
```

Timeline: 09:10 token + margin check, 09:14 subscribe, 09:30 scan, 09:30-10:15 entries,
10:25 cancel unfilled entries, 10:30 hard stop (everything exited), then the end-of-day
report is printed and saved to `journal\reports\YYYY-MM-DD.json`. Trades are journalled in
`journal\trades.db`; if the script is restarted mid-session it resumes them.

**Ctrl+C triggers the kill switch:** it cancels all orders and exits all positions before
quitting. Do not close the window instead; that leaves positions unmanaged (Zerodha's
own MIS auto square-off happens much later, around 15:20).

LIVE needs all three: `mode: LIVE` in `config\settings.yaml`, the `--live` flag, and typing
`LIVE` at the startup prompt.

## Backtesting (intraday)

```powershell
.venv\Scripts\python scripts\run_backtest.py                      # last 60 trading days, all enabled
.venv\Scripts\python scripts\run_backtest.py --strategies orb --start 2026-09-01 --end 2026-11-30
.venv\Scripts\python scripts\run_backtest.py --params my_params.yaml   # override params/scanner
.venv\Scripts\python scripts\run_backtest.py --walk-forward config\backtest_grid.example.yaml
.venv\Scripts\python scripts\run_backtest.py --offline            # cached data only, no login
```

The first run downloads 1-minute candles (plus warm-up days) into `data\history\` (needs
today's token; about 3 minutes for 100 symbols, resumable). History is replayed through
the same scanners, strategies, risk manager and paper fill model the live trader uses,
with full charges and slippage. Output goes to `journal\backtests\<timestamp>\`:
`summary.csv`, `trades.csv`, `daily.csv`, `equity_curve.png`.

Read results with the approximations in mind: the intra-minute price path is assumed, a
1-tick spread is assumed, and today's NIFTY 100 list is applied to the past
(survivorship bias). Treat a backtest as a filter, not a forecast.

## Intraday event study

Raw signal quality of each intraday setup (no sizing or stops): forward returns at
+5/15/30/60 minutes, MFE/MAE, net of a 0.15% cost hurdle, split by month, year and NIFTY
direction. Setups are defined in `config/event_study.yaml`.

```powershell
.venv\Scripts\python scripts\login.py                                  # needed for downloads
.venv\Scripts\python scripts\run_event_study.py                        # download 2y + study
.venv\Scripts\python scripts\run_event_study.py --offline              # cached data only
.venv\Scripts\python scripts\run_event_study.py --setups orb,gap_go --start 2025-01-01
.venv\Scripts\python scripts\run_event_study.py --download-only
```

Kite serves at most 60 days of 1-minute data per request (measured; not in the docs), so
the download goes one month per request, resumable. Output:
`journal\event_studies\<timestamp>\` (`events.csv`, `summary.csv`, `report.txt`). Result
(Dec 2026, 2 years, NIFTY 100): no setup cleared the cost hurdle at any horizon.

## Daily paper routine (Task Scheduler)

`scripts\daily_run.ps1` runs one PAPER session. It checks for a trading day (weekends and
`data\static\nse_holidays_*.csv`) and for today's token, opening the login page if needed.
Then it runs the trader and prints the end-of-day report. Run it by hand first:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\daily_run.ps1
```

To run it automatically at 09:05 on weekdays (wakes the PC from sleep, PAPER only):

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\register_task.ps1
```

To **remove** the scheduled task:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\register_task.ps1 -Unregister
# or: Unregister-ScheduledTask -TaskName "kite-trader-daily-paper" -Confirm:$false
```

The task runs only while you are logged on, because it may need to open the Kite login
page. Allow wake timers in Power Options (Sleep → Allow wake timers → Enable). Update the
holiday CSVs when NSE publishes each year's list; the 2027 file is provisional.

## Weekly review and going live

```powershell
.venv\Scripts\python scripts\weekly_review.py            # last 7 days, PAPER
.venv\Scripts\python scripts\weekly_review.py --weeks 4
```

It shows net P&L per strategy, the hit rate of the Rs 20 day target, and flags any
strategy whose last 15 trades have negative net expectancy. Before going live, work
through **[docs/GO_LIVE.md](GO_LIVE.md)**.

## Weekly track (CNC, flat every week)

Rules (full text in `CLAUDE.md`): delivery (CNC), long only, Rs 10,000 notional capital
reset every week (not compounded), at most 2-3 positions. Entries from the week's first
session to Thursday's close, never on the week's last trading day. Every position has a
stop, a target and a time exit on the week's last session at 15:15; nothing is held over a
weekend. Weekly target Rs 100 net (realised; then no new entries), weekly max loss Rs 150
net (exit everything, stop for the week). Benchmark: NIFTY 50 bought at Monday's open
and sold at Friday's close.

Delivery charges are heavy at this size: about Rs 23-38 per round trip, including a flat
Rs 15.34 DP charge per scrip sold. A Rs 3,333 position needs a +1.68% gross move just to
net Rs 33 (its third of Rs 100); a Rs 10,000 one needs +1.38% to net Rs 100. See
`kite_trader/costs/delivery.py` (`required_gross_pct`).

What is in `kite_trader/weekly/`:

| Module | Purpose |
|---|---|
| `config.py` | Typed `config/weekly.yaml` (rules, charges, data, backtest, strategy params) |
| `calendar.py` | Trading weeks from the NSE holiday CSVs or from the dates NIFTY actually traded |
| `rules.py` | `ExitPlan` (stop/target/time exit) and `WeeklyRiskGate` (target lock, max loss, slots) |
| `data.py` | Daily history download and cache, panel loading, corporate-action gap flags, 1-minute reader |
| `strategies/` | `weekly_momentum`, `weekly_reversal`, `midweek_pullback` and their registry |
| `backtest.py` | Weekly-cycle backtester (no look-ahead, daily bars, full delivery charges) |
| `report.py` | Weekly and trade statistics, per-year table, benchmark, CSVs, charts |
| `robustness.py` | Parameter neighbourhood grid and walk-forward selection |

All parameters live in `config/weekly.yaml` (`strategies:` section). Unknown names are
rejected. `--params` overrides them for one run.

### 1. Download daily history

Needs today's token (`scripts\login.py` first). Downloads daily candles for the current
NIFTY 200 (`data\static\nifty200.csv`) and the NIFTY 50 index from 2010, 2,000 days per
request (Kite's limit, measured), into `data\history\daily\`. It resumes where it
stopped; later runs fetch only new days. If Kite has re-adjusted a stock's history since
the last download (after a split or bonus), that stock is refetched whole.

```powershell
.venv\Scripts\python scripts\login.py
.venv\Scripts\python scripts\run_weekly_backtest.py --download-only
```

The first download is ~200 symbols x 3 requests (a few minutes).

### 2. Backtest

```powershell
# each strategy on its own (how to judge a strategy)
.venv\Scripts\python scripts\run_weekly_backtest.py --offline --strategy weekly_momentum
.venv\Scripts\python scripts\run_weekly_backtest.py --offline --strategy weekly_reversal
.venv\Scripts\python scripts\run_weekly_backtest.py --offline --strategy midweek_pullback

# a date range
.venv\Scripts\python scripts\run_weekly_backtest.py --offline --strategy weekly_reversal --start 2019-01-01 --end 2025-12-31

# override parameters for one run (JSON or YAML, inline or a file)
.venv\Scripts\python scripts\run_weekly_backtest.py --offline --strategy weekly_reversal --params "{\"top_n\": 1, \"stop_atr\": 1.5}"
.venv\Scripts\python scripts\run_weekly_backtest.py --offline --strategy weekly_momentum,weekly_reversal --params my_params.yaml

# all three as ONE portfolio (they share the 3 slots and the weekly gate)
.venv\Scripts\python scripts\run_weekly_backtest.py --offline

# without --offline it first refreshes the download (needs today's token)
.venv\Scripts\python scripts\run_weekly_backtest.py --strategy weekly_momentum
```

Other flags: `--no-minute` (ignore the 1-minute cache), `--weekly-config <file>`,
`--out <folder>`, `-v`. For a params file with several strategies, key it by name:
`{"weekly_reversal": {"top_n": 1}, "weekly_momentum": {"stop_atr": 2}}`.

Output in `journal\weekly_backtests\<timestamp>\`:

| File | Contents |
|---|---|
| `report.txt` | All statistics below plus a per-year table |
| `summary.csv` | Weekly stats (average/median weekly net in Rs and % of 10k, % weeks >= Rs 100, % losing weeks, worst week, longest losing streak, max drawdown, charges per year), trade stats (count, win rate, average win/loss, profit factor, holding days, exit reasons), cost hurdle (required vs actual gross per trade, flagged), and the NIFTY benchmark gross and net of charges |
| `yearly.csv` | The same per calendar year, with the benchmark |
| `trades.csv` | Every trade: decision day, entry/stop/target/exit prices, quantity, exit reason, how a same-day stop+target was decided, charges, net |
| `weeks.csv` | Every week: trades, net, charges, lock/halt day, skipped signals by reason, benchmark |
| `excluded.csv` | Stock-weeks excluded for an unexplained overnight move |
| `weekly_pnl.png`, `cumulative.png` | Weekly net bars; cumulative simple-sum P&L against the NIFTY Monday-to-Friday benchmark |

How the backtester fills and exits (see the `backtest.py` docstring for all of it):

- Decisions are made at a day's close and filled at the next session's open. Monday
  entries are decided at the previous Friday's close. A look-ahead check fails the run if
  a strategy ever saw a bar dated on or after its fill day.
- Entry = open + slippage (0.1%), rounded up to the tick. Stop and target come from the
  strategy's rules applied to that fill.
- A gap through the stop or target fills at the open. Otherwise a stop fills at the stop
  price minus slippage, and a target at its price.
- If the stop and target are both touched on the same day, the 1-minute cache decides
  which came first (last ~2 years, NIFTY 100 only); without it, the stop is assumed.
- The weekly max loss is checked at each close (marked to market, after exit charges). The
  time exit is at the last day's close minus slippage. A position that survives its week
  fails the run.
- Sizing: equal slots of capital / max_positions in whole shares (default), or
  `backtest.sizing: risk` (risk_per_trade / stop distance, capped by the slot).

### 3. Robustness study

Offline, 336 backtests in parallel (about 2.5 minutes on 6 workers, after a ~10 s data load per worker):

```powershell
.venv\Scripts\python scripts\run_weekly_robustness.py
.venv\Scripts\python scripts\run_weekly_robustness.py --strategy weekly_reversal --workers 4
.venv\Scripts\python scripts\run_weekly_robustness.py --is-years 4 --oos-years 1 --no-minute
```

Per strategy, each run alone with the parameters in `weekly.yaml`:

1. A base run over the full history (full report in `<out>\<strategy>\`).
2. A neighbourhood grid of 108 points: top_n {1,2,3} x stop ATR multiple ±0.5 x lookbacks
   ±30% x target multiple {1.0, 1.5, 2.0, 3.0} (`grid_<strategy>.csv`). A result that
   only works at one exact value is overfit.
3. Walk-forward: 4 years in-sample, then 1 year out-of-sample, stepping a year at a time.
   Each year it picks the grid point with the best in-sample average weekly net
   (`walkforward_<strategy>.csv`). Weeks are independent, so this reuses the grid runs.
4. Stress variants: slippage 0.2% and 0.3%, weekly target lock off, risk-based sizing
   (`stress.csv`).

Output: `journal\weekly_robustness\<timestamp>\summary.txt` (the table below, the
verdict, cost hurdles, stress, grid and walk-forward detail) plus the CSVs.

### Weekly research results (2026-12-06)

883 weeks (2010-01 to 2026-11), today's NIFTY 200 (200 symbols), parameters as in
`weekly.yaml`, each strategy alone, slippage 0.1%, all delivery charges. Rupees:

| | Avg weekly net | Weeks >= Rs 100 | Losing weeks | Worst week | Max drawdown | Charges/yr | Walk-forward in-sample | Walk-forward out-of-sample (2014-26) |
|---|---|---|---|---|---|---|---|---|
| weekly_momentum | -7.23 | 2.4% | 17.3% | -252 | 6,659 | 340 | +0.03 | **-7.93** |
| weekly_reversal | -10.31 | 6.0% | 24.6% | -231 | 9,149 | 517 | -0.10 | **-4.36** |
| midweek_pullback | -1.23 | 0.6% | 3.4% | -181 | 1,356 | 66 | +2.67 | **-2.97** |
| NIFTY Mon-Fri, gross | +12.43 | 31.9% | 46.9% | -879 | 3,146 | - | - | +15.19 |
| NIFTY Mon-Fri, after charges | -25.21 | 24.9% | 55.2% | -915 | 23,201 | - | - | -22.45 |

- **No strategy averages anywhere near Rs 100/week net out-of-sample; all three lose
  money.** The best of the 324 grid points made about Rs 1/week over the full history.
- The trades themselves have no edge before costs. The average gross return per trade is
  -0.04% to -0.12%, while netting a share of Rs 100 needs +3.7% to +4.1% per trade. All
  three strategies are flagged for this.
- The rules block most signals. The Rs 150 weekly-loss check refused 753 momentum signals
  (267 traded) and 583 reversal signals (401 traded): on a Rs 3,333 slot, a stop of 1-1.5
  x ATR can lose almost Rs 150 by itself. Risk-based sizing triples the trade count but
  does worse, because the flat DP charge weighs more on small positions.
  midweek_pullback's rule that the target be at least 1.2 x the stop distance away
  rejected 4,710 signals (52 traded).
- Turning the target lock off changes nothing for the Monday-only strategies (they never
  enter after Monday).
- Even weekly NIFTY buy-and-sell loses money once delivery charges are paid every week.

## Battery research track: data pipeline

Research only: no order code. The track will compare classic technical rules, quant
factor strategies, NIFTY and random entries under one cost model. The rules and pass
gates are pre-registered in `docs/PREREGISTRATION.md` (commit "pre-registration"),
before any results. Later additions are labelled post-hoc.

**Holdout.** Daily data from 2025-01-01, and the last 9 months of 1-minute data, are
locked. Research code reads data only through `kite_trader/research/battery/data.py`
(`BatteryData`), which raises `HoldoutLockedError` for holdout dates. Only the final
evaluation script may unlock it, and each unlock is logged to `logs/holdout_unlocks.log`.

**Universe.** Today's NIFTY 500 from `data/static/nifty500.csv`, the official
niftyindices `ind_nifty500list.csv`. Refresh it from niftyindices.com when the index
rebalances. Series EQ and BE are kept; a BE stock may trade on Kite as `SYMBOL-BE`, and
its file is still named `SYMBOL`. The 3 REITs (series RR) are excluded. A stock is
eligible on a date, using data up to that date only, if it has:
- at least 252 trading days of history,
- a close of at least Rs 20,
- no split-detector flag in the last 252 days,
- a liquidity tier from its 60-day median traded value.

**Data cleaning** (amendment 2 in `docs/PREREGISTRATION.md`):
- Every daily read keeps only the stock's last contiguous segment. Bars before its most
  recent gap of at least 20 missing NIFTY 500 trading days are dropped. This removes
  pre-listing junk, such as the bars that DELHIVERY, MEDANTA and SBICARD have years
  before their listings. It also drops history before long suspensions, which costs
  GALLANTT, JWL and FORCEMOT years of data. QA lists every trimmed stock.
- PRIVISCL is excluded (`data.universe.exclude`).
- Zero-volume bars are not tradable: no rule fires on them and nothing fills on them.
- Layer 1 drops, and lists, any forward return beyond +/-50% (daily) or +/-20%
  (intraday) that the index does not explain.

A second, less-biased universe is the top 200 eligible stocks by liquidity, chosen
date by date.

**Benchmarks.** NIFTY 50, NIFTY 500, and whichever of these factor indices the Kite
INDICES dump has: Nifty200 Momentum 30, Nifty100 Low Volatility 30, Nifty Alpha 50,
Nifty200 Quality 30. Matching patterns are in `battery.yaml` (`data.indices`); set
`instrument_token` to pin one. Kite index data is price-only, with no dividends.

### 1. Download (needs today's login: `scripts/login.py`)

```powershell
# What will be fetched: requests, MB, ETA (fetches only the instrument lists)
.venv\Scripts\python scripts\run_battery_data.py download --plan-only

# Everything: daily from 2010 + 1-minute for the last 24 months
.venv\Scripts\python scripts\run_battery_data.py download

# One part only, or a different minute depth
.venv\Scripts\python scripts\run_battery_data.py download --daily-only
.venv\Scripts\python scripts\run_battery_data.py download --minute-only --minute-months 24
```

- **Daily** candles go to `data/history/daily/<SYMBOL>.parquet`, shared with the weekly
  track. Symbols already up to date are skipped, so the 200 NIFTY 200 symbols cost
  nothing. A new symbol takes 4 requests (2000 days each).
- **1-minute** candles go to `data/history/minute/<SYMBOL>/<YYYY-MM>.parquet`, one
  request per symbol-month (Kite's limit is 60 days per minute request), through the
  3 req/s limiter. A month written after it ended is final and skipped. The current
  month, and any month cached while it was still running, is fetched again.
- **First full run (estimate):** about 300 new symbols x 4 daily requests, plus about
  400 symbols x 25 months of minute data, comes to roughly 11,000 requests. At 3 req/s
  that is at least 1 hour, and about 1.5-2 GB on disk. `--plan-only` prints the exact
  numbers.
- Resumable: Ctrl+C is safe, because files are written atomically. Rerun to continue.
  Failed symbols are listed; rerun to retry them.

### 2. Data QA (offline)

```powershell
.venv\Scripts\python scripts\run_battery_data.py qa
.venv\Scripts\python scripts\run_battery_data.py qa --workers 1   # no multiprocessing
```

This writes `journal/battery/data_qa.md`, plus `data_qa_daily.csv`,
`data_qa_minute.csv` and `eligibility_by_year.csv`. The report covers:
- coverage per symbol (first and last date, bars, missing days),
- benchmark coverage,
- thin special-session days,
- the 1-minute session length over time,
- zero-volume days, split flags, and eligible stocks per year by liquidity tier.

Coverage uses dates only. Every figure derived from prices covers the in-sample period
only. The run takes about 30 s, using polars and one process per symbol.

### What the data looks like (QA on the cache, 2026-12-06)

- **Special sessions.** Saturday budget days and Diwali Muhurat sessions show up in
  Kite's NIFTY history, but only 2-4% of stocks have a bar on those days. They are
  listed as thin days and not counted as missing; research code should skip them.
- **The 1-minute session length changed.** The minute data has 375 bars a day
  (09:15-15:29) up to 2026-07-31. From 2026-08-03, most symbols have 360 (09:15-15:14).
  This is NSE's Closing Auction Session for F&O stocks: from 2026-08-03 their
  continuous trading ends at 15:15, while non-F&O stocks trade until 15:30. Every
  intraday exit and forward-return horizon therefore ends at **15:10 for all stocks**
  (`intraday.exit_cutoff` in `battery.yaml`, a pre-results amendment). Intraday code
  reads each day's last continuous bar from the data (`fastio.exit_bars`).
- **Split flags.** Before cleaning there were 45 in-sample flags, and most were not
  splits. They were jumps after gaps in Kite's pre-listing history (e.g. 360ONE,
  DELHIVERY) and PRIVISCL's broken series. After trimming and the PRIVISCL exclusion,
  12 remain: unadjusted corporate actions and demergers (e.g. TATACHEM, NMDC, ABREL).
  Flagged stocks are ineligible for 252 days.

### Modules (`kite_trader/research/battery/`)

| Module | Purpose |
|---|---|
| `config.py` | Typed `config/battery.yaml`: periods, capital tiers, slippage, gates, `data:` |
| `holdout.py` | `HoldoutGuard`: blocks holdout dates; audited unlock for the final script only |
| `data.py` | `BatteryData`, the only data access: guarded daily/intraday reads, universe |
| `universe.py` | NIFTY 500 CSV, instrument resolution, point-in-time eligibility, top-N subset |
| `fastio.py` | polars readers, 1-min to 5/15-min resampler, 1-min stop/target ordering, multiprocessing |
| `download.py` | Index lookup, download plan (size/ETA), resumable 1-minute downloader |
| `qa.py` | Data QA report |
| `indicators.py` | Causal indicators: EMA, MACD, RSI, ATR, Bollinger, Stochastic, CCI, %R, ADX, Supertrend, PSAR |
| `rules.py` | Layer 1 rule library: 27 pre-registered rules, one function each, `RULES` registry |
| `stats.py` | Day-clustered SE, Benjamini-Hochberg / Bonferroni, matched random-entry baseline |
| `layer1.py` | Signal battery: per-symbol forward returns, cost hurdle, eligibility, test rows, gate |
| `layer1_report.py` | `events.parquet`, `results.csv`, heatmaps, `report.md` |
| `portfolio.py` | Layer 2 engine: candidate trades -> capital-tier slots, fills, costs, equity, metrics |
| `strategies.py` | Swing / intraday rule wrappers, event proxy, quant ranking and monthly simulator |
| `baselines.py` | Matched random strategies, index buy-and-hold, walk-forward |
| `tournament.py` | Layer 2 data assembly, parallel strategy jobs with ETA, leaderboard and gates |
| `tournament_report.py` | `leaderboard.csv`, equity small multiples, cost-wall chart, `report.md` |

## Battery Layer 1: classic-rule signal battery

```powershell
.venv\Scripts\python scripts\run_battery_layer1.py --offline                 # everything
.venv\Scripts\python scripts\run_battery_layer1.py --timeframe daily --offline
.venv\Scripts\python scripts\run_battery_layer1.py --rules rsi14_30_70,engulfing --offline  # partial
```

The run is in-sample only, with the holdout locked; this script has no unlock flag.
Each rule event at bar t is entered at the open of bar t+1. The forward return is
measured in the trade direction:
- **Daily (CNC):** 2010-2024, horizons of 1, 5, 10 and 20 days.
- **Intraday (MIS):** 5-minute bars, signals closing between 09:30 and 14:30, horizons
  of 15, 30 and 60 minutes and to the 15:10 cutoff.

**Net return** is the forward return minus a cost hurdle. The hurdle is round-trip
charges plus 2 x slippage, for a Rs 10,000 position (the Rs 1,00,000 tier).

**Random baseline.** Each test is compared with 200 random draws. A draw picks the same
number of random eligible stocks on the same dates (and, intraday, in the same 30-minute
bucket), with the same long/short mix.

**Statistics:**
- day-clustered standard errors,
- Benjamini-Hochberg and Bonferroni corrections across every rule x timeframe x horizon
  test,
- net mean per year (daily) or month (intraday),
- splits by liquidity tier, NIFTY regime, side and the top-200 subset.

The pre-registered signal gate decides each verdict. The run takes about 15 minutes on
8 cores. Outputs go to `journal/battery/layer1_<timestamp>/`:
- `report.md`,
- `results.csv` (one row per test),
- `verdicts.csv`,
- `events.parquet`,
- `heatmap_daily.png` and `heatmap_intraday.png`.

**Intraday data limits.** The daily cache after 2024 is the daily holdout, so intraday
eligibility and liquidity use:
- the daily cache up to 2024-12-31,
- then daily bars built from the 1-minute data.

The regime and split reference use NIFTY 50, because NIFTY 500 has no 1-minute data.

## Battery Layer 2: strategy tournament

```powershell
.venv\Scripts\python scripts\run_battery_tournament.py --offline                    # everything (~70 min, 8 cores)
.venv\Scripts\python scripts\run_battery_tournament.py --families quant --offline
.venv\Scripts\python scripts\run_battery_tournament.py --tiers 100000 --draws 20 --offline   # quick look
```

Every pre-registered strategy at every capital tier, net of charges and slippage:
- the 53 classic-rule wrappers (27 daily swing CNC, 26 intraday 5-minute MIS),
- 4 quant factors x market filter x keep-buffer,
- the post_results_drift proxy.

Each is compared with NIFTY 50 / NIFTY 500 / factor-index buy-and-hold and with 200 random
strategies matched on trade count, holding periods, product and tier. Daily strategies run
on the full universe and on the point-in-time top 200 by liquidity. Holdout locked: gate
(e) is never evaluated. Outputs in `journal/battery/layer2_<timestamp>/`: `leaderboard.csv`,
`report.md`, `equity_daily.png`, `equity_intraday.png`, `cost_wall.png`,
`equity_curves.parquet`.

First in-sample run (2026-12-09, `layer2_20261209_001206`):
- **Classic wrappers and the event proxy fail everywhere.** Gross returns are about zero,
  and costs make them strongly negative (daily -6% to -32%/yr, intraday -60% to -98%/yr).
- **Quant: 49 of 128 rows pass gates (a)-(d).** All are momentum_12_1 variants,
  momentum_lowvol_combo (mostly at the larger tiers) or high_52w (at the larger tiers).
  momentum_12_1 nets 33-44% CAGR vs NIFTY 500's 11.4%, also on the top-200 subset (28-37%).
- **These rows are not a pass.** They are in-sample, survivorship-biased (today's NIFTY 500
  is full of past momentum winners), and gate (e) is still pending.

## Battery final holdout evaluation

```powershell
.venv\Scripts\python scripts\run_battery_holdout.py --dry-run-in-sample   # code check, holdout locked
.venv\Scripts\python scripts\run_battery_holdout.py --unlock-holdout      # DONE 2026-12-09, do not rerun
```

What the script does:
- Reads the survivors from the newest Layer 1 (`passes`) and Layer 2 (`pass_a_to_d`)
  results files.
- Runs each survivor once on 2025-01-01 .. latest with the unchanged tournament code,
  together with its 200 random strategies and every benchmark index.
- Repeats the run on the NIFTY 500 as it stood on 2024-12-31 (amendment 3).
- Writes `docs/battery_results/` and the unlock record.

The full write-up is in **[docs/BATTERY_RESULTS.md](BATTERY_RESULTS.md)**.

**Verdict:** nothing has a clean edge.
- Classic TA and the event proxy lose after costs.
- 12-1 momentum passes all five pre-registered gates on today's NIFTY 500.
- On the list fixed at the holdout start, 12-1 momentum is roughly the index (holdout
  excess -15.7 to +2.1 points/yr), so most of the holdout win is survivorship.

**The holdout is spent.** Any further idea or tuning needs fresh data, which means forward
paper trading.

## Risks (read before using real money)

**Trading risk**

- **You can lose money.** Both research tracks found no edge after costs: nothing in this
  repository has shown it can make money net of charges. Backtests that do look good are
  more likely luck or overfitting than an edge.
- **Losses can exceed the configured limits.** The daily and weekly max loss are checked
  by this software, not guaranteed by the exchange. Gaps (overnight, or on news),
  circuit limits, halts, or an order that fails to fill can take a loss far past Rs 45
  (intraday) or Rs 150 (weekly). The weekly backtest already shows weeks of -Rs 250 to
  -Rs 290 with a Rs 150 limit.
- **Overnight and weekend gap risk (weekly track).** CNC positions are held overnight
  Monday to Friday. A stock can open far through its stop. Nothing is held over a
  weekend, but holiday-shortened weeks still carry overnight gaps.
- **Leverage (intraday track).** MIS allows up to 5x. Sizing is by risk, never by margin,
  but a software bug or a gap with leverage can lose more than the Rs 10,000 allocated.
- **Liquidity and execution.** Real fills can be worse than the backtests' 0.1% slippage
  and 1-tick spread, especially at the open, in fast markets, or in smaller NIFTY 200
  names. Market orders through the API need market protection; LIMIT orders can miss.
- **Charges eat small accounts.** At Rs 10,000, delivery charges plus a flat Rs 15.34 DP
  charge per scrip per sell day cost about 0.4-0.7% per round trip. Charge rates change:
  check zerodha.com/charges and update the yaml files.

**Backtest and data risk**

- **Survivorship bias.** All tracks apply today's index list (NIFTY 100 / 200 / 500) to
  the past. Companies that were dropped, merged or delisted, mostly losers, are missing,
  and today's members appear for years before they were big enough to join the index.
  Results are optimistic. The battery also reports the top-200-by-liquidity subset,
  which is less biased but not free of the bias.
- **Price-only benchmarks.** Kite's index history has no dividends, and the strategies
  are price-only too. The comparison is like for like, but both understate total return
  by the dividend yield (about 1-1.5% a year for NIFTY).
- **Intraday data quirks.** 1-minute history covers about 2 years. The session length
  changed in August 2026 (see the battery QA), BE-series stocks cannot be traded MIS, and
  sparse pre-listing bars create false jumps (caught by the split detector).
- **Corporate actions.** Kite does not document whether historical data is adjusted.
  Splits and bonuses appear adjusted; demergers do not (e.g. SIEMENS -34.7% on
  2025-04-07, VEDL -28.5% on 2026-04-30). Overnight moves more than 35 points away from
  NIFTY's exclude that stock-week, but those two demergers are under the threshold.
  Dividends may or may not be adjusted.
- **Model approximations.** Daily bars cannot show the order of intraday moves. A
  same-day stop and target is resolved with the 1-minute cache when available (last ~2
  years, NIFTY 100), else the stop is assumed first. The weekly time exit uses the last
  close, not the 15:15 price, and the weekly max loss is only checked at closes.
- **Overfitting.** Trying many parameters and keeping the best is how a backtest lies.
  Use the neighbourhood grid and the walk-forward out-of-sample numbers, never the best
  in-sample point.
- **Data errors.** Bad prints or missing days in Kite's history can create false trades.
  `excluded.csv` lists what was flagged.

**Operational and regulatory risk**

- **Software bugs.** This is personal, unaudited software. Tests cover the logic, not
  every market situation or Kite API behaviour. Run in PAPER mode for weeks before LIVE.
  Watch every LIVE session.
- **Daily manual login.** The Kite token expires at 06:00 IST daily, and the 2FA login is
  deliberately manual (never automate password or TOTP entry, never store them). No login
  means no trading; a stale token mid-session means unmanaged orders.
- **Connectivity and power.** If the PC sleeps, loses internet or the script is closed,
  open positions are not managed. MIS positions are auto-squared-off by Zerodha only
  around 15:20. Use Ctrl+C (kill switch), never close the window.
- **No broker-side protection for MIS.** GTT is not available for MIS. Stops are
  separate SL orders managed as OCO by this software; if it stops running, the other leg
  is not cancelled.
- **SEBI algo rules.** API orders must come from a whitelisted static IP. The software
  caps orders at 3/second (far below the 10/second limit). Rules can change; check
  Zerodha's notices.
- **Secrets.** `.env` (API key/secret) and `.tokens\` must never be committed or shared.
  They are gitignored.
- **Not advice.** This is a personal tool for my own money, not investment advice, and
  comes with no warranty.

## Development

```powershell
.venv\Scripts\ruff check .
.venv\Scripts\ruff format --check .
.venv\Scripts\mypy kite_trader scripts tests
.venv\Scripts\python -m pytest
```

Tests never touch the network (the broker is mocked). Every money calculation uses
`Decimal` or explicit tick rounding; all times are timezone-aware Asia/Kolkata.
