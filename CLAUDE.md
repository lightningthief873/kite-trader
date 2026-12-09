
# Project: kite-trader

Personal equity trading system for Zerodha (Kite Connect), my own money only.
OS: Windows 11. Language: Python 3.12+ (developed on 3.14). Package manager: pip + venv (`python -m venv .venv`).

Three tracks share the infrastructure (auth, broker, rate limiter, logging, journal,
holidays, costs). Each track's hard rules apply only to that track.

- Intraday track (MIS): research finished, no setup beat costs over 2 years
  (event study, tag `intraday-research-v1`, results in `journal/event_studies/`).
- Weekly track (CNC): research finished, no strategy reaches Rs 100/week net
  out-of-sample (results in `journal/weekly_robustness/`). See "Weekly track" below.
- Battery research track: research finished, holdout SPENT (unlocked once, 2026-12-09):
  no clean edge (results in `docs/BATTERY_RESULTS.md`). See "Battery research track" below.

Layout: shared core in `kite_trader/` (auth, broker, costs, config, data, utils); intraday
code in `kite_trader/intraday/`; weekly in `kite_trader/weekly/`; research (event study,
battery) in `kite_trader/research/`. Tasks: `Makefile` / `make.ps1` (`make demo` runs the
battery offline on synthetic data from `scripts/make_demo_data.py`, configs
`config/*.demo.yaml`). Tool config lives in `pyproject.toml`; pinned deps in
`requirements*.txt`. Overview docs: `README.md`, `docs/RESEARCH_LOG.md`,
`docs/METHODOLOGY.md`, `docs/USAGE.md`.

## Trading constraints: intraday track (hard rules)

- Capital: Rs 10,000. Segment: NSE equity cash, product MIS (intraday) only. No F&O, no CNC
  (CNC belongs to the weekly track only).
- Session: scanner runs 09:15 to 09:30 IST, entries 09:30 to 10:15, ALL positions flat by 10:30 IST.
- Daily goal: Rs 60 NET profit after every charge. Once reached, stop new entries and trail open ones.
- Daily max loss: configurable, default Rs 45. On breach: cancel all open orders, exit all positions, stop.
- Max concurrent positions: 6 (configurable). Max 3 to 4 symbols per strategy per day.
- Leverage: MIS gives up to 5x, but position size is decided by RISK, never by available margin.

## Weekly track (hard rules)

Code: `kite_trader/weekly/`. Config: `config/weekly.yaml` (its own pydantic model, separate
from `settings.yaml`). Charges: `kite_trader/costs/delivery.py`.

- Product: CNC (delivery). Long-only. No F&O, no MIS, no short selling.
- The trading week = the NSE trading days Monday to Friday. If Monday is a holiday, the week
  starts on the first trading day; if Friday is a holiday, the week ends on the last trading day.
- Entries: allowed from the week's first session up to Thursday close (configurable).
  No new entries on the last trading day of the week.
- EVERY position has three defined exits from the moment it is opened:
  a) stop-loss price, b) target price, c) time exit = last trading day of the week at
  15:15 IST. Nothing is ever held over a weekend.
- Weekly target: Rs 100 NET after all charges, not compounded (capital resets to Rs 10,000
  notionally every week for sizing). Once realised weekly net >= target: no new entries for
  the rest of the week; open positions keep their exits.
- Weekly max loss: Rs 150 net (configurable). On breach: exit everything, no entries until
  next week.
- Max 2 to 3 concurrent positions (the per-scrip DP charge makes small positions costly).
- Benchmark: NIFTY 50 bought at Monday open and sold at Friday close, every week (the "do
  nothing clever" weekly return). A weekly strategy must beat it after its own charges.

## Zerodha equity delivery charges (weekly track; verify at zerodha.com/charges; in weekly.yaml)

- Brokerage: 0
- STT: 0.1% on buy AND sell
- NSE transaction: 0.00322% each side
- SEBI: Rs 10 per crore
- GST: 18% on (brokerage + SEBI + transaction)
- Stamp duty: 0.015% on buy side
- DP charge: Rs 15.34 per scrip per sell day (flat, regardless of quantity)

## Battery research track (research only, hard rules)

Compares classic technical rules, quant factor strategies, NIFTY and random entries under
one cost model. Code: `kite_trader/research/battery/`. Config: `config/battery.yaml` (own
pydantic model). Pre-registration: `docs/PREREGISTRATION.md`. The old
`kite_trader/research/event_study.py` stays working; generalise shared code, do not duplicate it.

- Periods: daily in-sample 2010-01-01 .. 2024-12-31, HOLDOUT 2025-01-01 .. latest.
  Intraday in-sample = all but the last 9 months of minute data, HOLDOUT = last 9 months.
- Holdout is enforced in code: battery/tournament code reads data ONLY through
  `research/battery/data.py` (`BatteryData`), whose `HoldoutGuard` raises
  `HoldoutLockedError` for any holdout date. `--unlock-holdout` works only for a script
  listed in `holdout.unlock_scripts` (only `scripts/run_battery_holdout.py`, the final
  holdout evaluation, Prompt 4) and appends a JSON line (timestamp, git commit, script) to
  `logs/holdout_unlocks.log`. Never add other scripts to that list, never bypass the layer.
- Data reads of prices/volumes (and anything derived: returns, indicators, eligibility,
  split flags) go through `BatteryData` only. The sole unguarded accessors are
  `daily_dates` / `minute_day_counts`: date/count METADATA for the data QA coverage tables.
  Never print or inspect holdout prices, not even in ad-hoc diagnostics.
- Universe: current NIFTY 500 (`data/static/nifty500.csv`, official niftyindices CSV),
  series EQ + BE (REITs excluded). Point-in-time eligibility on each date (data through
  that date): >= 252 trading days of history, close >= Rs 20, no split-detector flag in
  the last 252 days, a liquidity tier (60-day median traded value). Survivorship bias is
  stated in every report; results are also reported for the top-200-by-liquidity subset.
  Kite index data is price-only (no dividends): say so in every report.
- Data cleaning (pre-registration amendment 2, applied in `BatteryData` / Layer 1): each
  daily history is trimmed to its last contiguous segment (drop everything before the
  latest gap of >= 20 missing NIFTY 500 days); PRIVISCL excluded (`data.universe.exclude`);
  zero-volume bars are not tradable (no signal, no fill; returns entering or exiting on
  one are dropped); Layer 1 drops and lists forward returns beyond +/-50% daily / +/-20%
  intraday that the index does not explain.
- Intraday battery runs on 5-minute bars (resampled from 1-minute, anchored at 09:15);
  1-minute data is used only to order a stop and target hit inside one 5-minute bar.
  Every intraday exit and forward-return horizon ends at 15:10 IST for ALL stocks
  (`intraday.exit_cutoff`; NSE closing auction for F&O stocks from 2026-08-03 ends their
  continuous trading at 15:15). Read each day's last continuous bar from the data
  (`fastio.exit_bars`), never assume the session end.
  Data pipeline + QA: `scripts/run_battery_data.py` (`download`, `qa`).
- Layer 1 signal battery: `scripts/run_battery_layer1.py` (rules in `battery/rules.py`,
  one function per pre-registered rule, causal indicators only; engine `battery/layer1.py`).
  Intraday eligibility/liquidity use daily bars built from 1-minute data after 2024 (the
  daily cache from 2025 is daily holdout); intraday regime/split reference = NIFTY 50.
  A `--rules` subset is a partial run: its FDR correction is not the pre-registered one.
- Layer 2 tournament: `scripts/run_battery_tournament.py` (`--families classic|quant|event|all`,
  `--tiers`, `--universe nifty500|top200|both`). Engine `battery/portfolio.py` (candidate
  trades -> equal-weight slots, whole shares, tick-rounded fills, float charges mirroring
  `round_trip` and tested against it), strategies `battery/strategies.py`, random strategies
  and walk-forward `battery/baselines.py`, orchestration `battery/tournament.py`. Daily
  backtests trade 2011-01-03 .. 2024-12-31; intraday benchmark = NIFTY 50 (no NIFTY 500
  1-minute data); intraday exits at 15:10 (amendment 1); gate (e) is never evaluated here.
  The no-buffer quant variants are post-hoc. Kite's factor-index series have glitches
  (reported automatically): use their CAGR only, not their volatility or drawdown.
- Dated-universe robustness run (pre-unlock amendment 3): NIFTY 500 as of 2024-12-31
  (`data/static/nifty500_2024-12-31.csv`, reconstruction log next to it), selected with
  `--constituents nifty500_2024-12-31` on the download and tournament scripts. It runs
  ALONGSIDE the pre-registered universe, never instead. Members missing from today's Kite
  dump are ISIN-matched renames or listed gaps. The final holdout report shows, per
  survivor, excess vs NIFTY 500 AND vs Nifty200 Momentum 30; neither comparison is a gate.
- Final evaluation: `scripts/run_battery_holdout.py` (survivors read from the results
  files, run once). It ran on 2026-12-09 and the holdout is now SPENT: never rerun it, never
  tune on 2025+ data. Any new idea or parameter change needs fresh data (forward paper trading).
- Pre-registration is committed BEFORE any results: rule list, strategy list (textbook
  parameters, no tuning in Layer 1) and the pass gates below. Anything added after that
  commit is labelled "post-hoc".
- Signal pass gate: (a) mean forward return net of the cost hurdle > 0 at >= 1 pre-listed
  horizon, (b) beats the random-entry baseline at Benjamini-Hochberg FDR-adjusted p < 0.05
  across ALL rule x horizon x timeframe tests, (c) positive net mean in >= 60% of
  calendar years (daily) or months (intraday).
- Strategy pass gate: (a) excess CAGR vs NIFTY 500 >= 2%/yr after all costs, (b) Sharpe
  above NIFTY 500's, (c) beats the 95th percentile of 200 random strategies with the same
  trade count and holding periods, (d) walk-forward OOS excess > 0, (e) holdout excess > 0.
- Capital tiers: Rs 10,000 / 1,00,000 / 5,00,000 / 25,00,000 with max positions
  3 / 10 / 20 / 30 (configurable): shows how fixed costs (Rs 20 MIS brokerage cap, Rs 15.34
  CNC DP charge) and market impact scale with size.
- Costs: `kite_trader/costs/products.py` `round_trip(product, buy, sell)` for MIS and CNC
  (MIS brokerage capped at Rs 20 per executed order). Slippage per order
  (`costs/slippage.py`) = half-spread by liquidity tier (60-day median traded value;
  default 0.02% / 0.05% / 0.10% / 0.20%) + impact k * sqrt(order value / median daily
  traded value) (k = 0.1, as a fraction of price). Orders above 2% of the median daily
  traded value are skipped and counted.

## Zerodha / regulatory facts to respect

- Official SDK: `kiteconnect` (pykiteconnect). Verify every method signature against https://kite.trade/docs/connect/v3/ before using it.
- No sandbox exists. Therefore a PAPER mode with an identical interface is mandatory.
- GTT is NOT supported for MIS. Intraday protection = separate SL (stop-loss limit) order + target LIMIT order, managed as OCO in our code.
- Market orders via API need market protection; prefer LIMIT orders with a small buffer.
- SEBI framework: orders only from a whitelisted static IP; stay far below 10 orders/sec (we cap at 3/sec).
- Login requires a manual daily 2FA login. NEVER automate password/TOTP entry or store them.
- Kite API rate limits (verify in docs): quote ~1 req/s, historical ~3 req/s, orders ~10 req/s.
- Historical + live WebSocket data require the paid Connect plan.

## Zerodha equity intraday charges (verify at zerodha.com/charges; keep in config, not hardcoded)

- Brokerage: lower of 0.03% or Rs 20 per executed order
- STT: 0.025% on sell side
- NSE transaction: 0.00322% of turnover
- SEBI: Rs 10 per crore
- GST: 18% on (brokerage + SEBI + transaction)
- Stamp duty: 0.003% on buy side

## Engineering rules

- Typed Python (type hints everywhere), dataclasses / pydantic for models, `ruff` + `mypy` clean.
- All times are timezone-aware `Asia/Kolkata` via `zoneinfo` (add `tzdata` dependency, Windows needs it).
- All config in `config/settings.yaml` (+ `config/weekly.yaml` for the weekly track,
  `config/battery.yaml` for the battery track) + `.env`
  (API key/secret). `.env`, tokens, logs, journal are gitignored.
- Every money calculation uses `Decimal` or is rounded to tick size (0.05) explicitly.
- Structured logging (JSON lines) to `logs/YYYY-MM-DD.log` and console.
- `pytest` tests for every module that has logic. No network calls in tests (mock the broker).
- Never place a LIVE order unless `mode: LIVE` in config AND the CLI flag `--live` is passed.
