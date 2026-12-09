# kite-trader

**A pre-registered test of 27 classic technical rules and 4 factor strategies on NSE stocks,
with Zerodha's real charges, slippage and market impact. Verdict: no edge after costs.
The one strategy that passed every gate, 12-1 momentum, owed most of its holdout result to
survivorship bias.**

This project started as an intraday trading bot for Zerodha Kite Connect. When the bot lost
money in backtests, it became a research question: does *any* textbook rule beat costs on
Indian equities? Four phases answered it, each stricter than the one before. The last phase
fixed its rules, parameters and pass gates in a timestamped commit before any result existed.
It kept a two-year holdout locked in code until a single, logged unlock. All results are
reported, including the uncomfortable ones.

## Headline results

| Question | Test | Result |
|---|---|---|
| Do classic signals predict returns after costs? | 27 rules, daily (CNC) + 5-minute (MIS) bars, NIFTY 500, ~12.5M events (1,427,879 daily, 11,060,335 intraday), Benjamini-Hochberg FDR over **212** rule x horizon x timeframe tests | **0 of 212 pass** |
| Do they work as full strategies? | 456 strategy x capital-tier rows, 2011-2024, each against 200 matched random strategies | Every classic and event strategy lags NIFTY 500 by **10 to 90 pts/yr** |
| Can intraday (MIS) beat costs at any size? | Rs 10k to Rs 25 lakh capital tiers | Costs are **156% to 257% of equity per year** |
| Do factor strategies pass in-sample? | Gates (a)-(d): excess >= 2%/yr, Sharpe, random 95th pct, walk-forward | **25** pre-registered rows pass, all momentum / 52-week-high |
| Do they pass on the holdout (2025-01-01 .. 2026-12-08)? | Gate (e): excess vs NIFTY 500 (+4.3%/yr) > 0 | **11 of 25** pass; plain 12-1 momentum at **+4 to +100 pts/yr** |
| ...on the NIFTY 500 as it stood on 2024-12-31? | Same strategy, no look-ahead in the stock list | **-15.7 to +2.1 pts/yr**, beats the index in 3 of 8 rows, never beats its random 95th percentile |
| Earlier phases | Intraday bot (60-day backtest), intraday event study (9 setups, 2 years), weekly CNC (3 strategies, 16 years) | Profit factor **0.30**; best setup **-0.076%** net of a 0.15% hurdle; best weekly OOS **Rs -2.97/week** against a Rs 100 target |

Full write-up: [docs/BATTERY_RESULTS.md](docs/BATTERY_RESULTS.md). Every phase is in
[docs/RESEARCH_LOG.md](docs/RESEARCH_LOG.md), and the method is in
[docs/METHODOLOGY.md](docs/METHODOLOGY.md).

## How it was kept honest

- **Pre-registration before results.** Commit
  [`cb0bfc2`](../../commit/cb0bfc2770daeda6b874935e9a03d9b8eaef833d) ("pre-registration",
  2026-12-06 13:56 IST) fixes the rule list, textbook parameters, horizons, costs and all
  pass gates. See [docs/PREREGISTRATION.md](docs/PREREGISTRATION.md). Three later
  amendments are committed with a timing disclosure each, and none changes a gate.
  Anything added afterwards is labelled post-hoc in every table.
- **A holdout enforced in code.** All research code reads prices through one data layer
  (`BatteryData`). Its `HoldoutGuard` raises `HoldoutLockedError` for any date from
  2025-01-01. Only `scripts/run_battery_holdout.py` may unlock, and each unlock appends
  the timestamp and git commit to an audit log. The holdout was unlocked **once**, at
  2026-12-09 11:46 IST from commit `674969a` with a clean tree
  ([unlock record](docs/battery_results/unlock.json)). The script itself had been committed
  before the run.
- **Random baselines, not just benchmarks.** Every rule and strategy is compared with 200
  random ones that have the same trade count, holding periods, product, capital tier and
  costs.
- **Multiple-testing control.** Benjamini-Hochberg FDR across all 212 signal tests at once.
- **Costs from the broker's schedule.** Brokerage, STT, exchange, SEBI, GST, stamp duty,
  the Rs 15.34 DP charge, tick-rounded fills, whole shares, a half-spread by liquidity tier
  and square-root market impact. The vectorised cost function is unit-tested against the
  exact `Decimal` charge calculator.
- **A robustness universe chosen before the unlock.** The NIFTY 500 as of 2024-12-31,
  rebuilt from index press releases (amendment 3), was added *before* the holdout was
  read. It is the reason the momentum result can be called survivorship bias, not skill.

## Pipeline

```mermaid
flowchart LR
    A[Kite Connect API<br/>daily + 1-minute candles] --> B[Data pipeline<br/>Parquet cache, cleaning,<br/>point-in-time universe]
    B --> G{{HoldoutGuard<br/>locks 2025-01-01 ..}}
    G --> C[Cost model<br/>Zerodha charges +<br/>spread + impact]
    C --> D[Layer 1 event study<br/>27 rules x horizons]
    C --> E[Layer 2 backtester<br/>slots, whole shares,<br/>4 capital tiers]
    D --> R[Random baselines<br/>200 matched draws]
    E --> R
    R --> F[Pre-registered gates<br/>FDR, excess, Sharpe,<br/>random p95, walk-forward]
    F --> H[Holdout<br/>one logged unlock]
    H --> P[Report<br/>BATTERY_RESULTS.md]
```

## Charts

**The cost wall.** Median CAGR before and after costs by capital tier. Classic rules
earn about 0% gross. Costs turn that into -6% to -90% a year, and intraday is worst.

![Cost wall](docs/img/cost_wall.png)

**Layer 1, daily.** Net mean forward return per rule and horizon after the cost hurdle.
Only two cells are positive (52-week high and hammer, both at 20 days). Neither passes
all three signal gates.

![Layer 1 daily heatmap](docs/img/layer1_heatmap_daily.png)

**Holdout: same strategies, two stock lists.** Left: today's NIFTY 500, as
pre-registered. Right: the NIFTY 500 as it stood on 2024-12-31. The momentum lead mostly
disappears once the stock list holds no information about 2025-26.

| Today's NIFTY 500 (pre-registered) | NIFTY 500 as of 2024-12-31 (robustness) |
|---|---|
| ![Holdout equity, today's list](docs/img/holdout_equity_today.png) | ![Holdout equity, dated list](docs/img/holdout_equity_dated.png) |

## Quickstart: offline demo (no Kite account)

```bash
make setup     # Python 3.12+ venv, pinned dependencies
make demo      # synthetic data -> Layer 1 -> Layer 2 tournament, about 1 minute
make report    # print the committed real results (read-only)
```

On Windows without `make`, use `.\make.ps1 setup`, `.\make.ps1 demo` and so on. The demo
generates 30 fake stocks and two fake indices from a random walk with no planted edge
(`scripts/make_demo_data.py`). It then runs the real battery code on them with
`config/battery.demo.yaml`. Its reports go to `journal/demo/`, and the numbers mean
nothing. It checks that the pipeline runs end to end, nothing more.

Other targets: `make lint` (ruff + mypy) and `make test` (pytest, no network).

## Full reproduction (needs a paid Kite Connect plan)

Historical data requires the Kite Connect plan with historical data enabled.

1. `make setup`, then `copy .env.example .env` and fill in your API key and secret.
   Set the app's redirect URL to `http://127.0.0.1:5000/callback`.
2. `make login`: the daily login. You do 2FA by hand in the browser; the token lasts until
   06:00 IST the next day. Password and TOTP entry are never automated.
3. `make download-data`: NIFTY 500 daily candles from 2010 plus 24 months of 1-minute data,
   resumable. Run `python scripts/run_battery_data.py download --plan-only` first to see
   the size and ETA. Add `--constituents nifty500_2024-12-31` for the dated universe.
4. `python scripts/run_battery_data.py qa`: data coverage and cleaning report.
5. `make battery-layer1`, then `make battery-tournament`: in-sample only. The holdout guard
   refuses 2025+ data.
6. The holdout evaluation (`scripts/run_battery_holdout.py`) has already run once. **The
   holdout is spent**, so rerunning it would not be a test of anything. A new idea needs
   fresh data: forward paper trading.

Results depend on the data on the day you download it: Kite's history and today's
constituent list both change. The intraday and weekly tracks are in
[docs/USAGE.md](docs/USAGE.md).

## Repository map

```
kite_trader/            core: auth, broker (Kite + paper), rate limiter, costs, config, data, logging
  intraday/             Phase 1: MIS engine, scanners, strategies, risk, execution, backtester
  weekly/               Phase 2: CNC weekly backtester, strategies, robustness study
  research/
    event_study.py      Phase 1b: intraday event study
    battery/            Phase 3: data layer + HoldoutGuard, rules, Layer 1, portfolio engine,
                        strategies, random baselines, tournament, holdout evaluation
scripts/                CLI entry points (login, downloads, Layer 1, tournament, holdout, demo)
config/                 settings.yaml, weekly.yaml, battery.yaml (+ demo configs)
data/static/            index constituents (current + dated 2024-12-31), NSE holidays
docs/                   results, pre-registration, research log, methodology, usage
tests/                  pytest suite: offline, broker mocked
```

## Limitations

- **Survivorship bias in-sample.** The pre-registered universe is today's NIFTY 500
  applied to 2010-2024. The dated-universe check covers the holdout only, so the
  in-sample momentum numbers are probably inflated too.
- **Price-only data.** Kite's index history has no dividends. Strategies are price-only
  too, so comparisons are like for like, but absolute CAGRs understate total return by
  about 1-1.5% a year.
- **Short intraday history.** About 2 years of 1-minute data, so the intraday walk-forward
  gate could not be evaluated.
- **One holdout regime.** Two years of a flat NIFTY 500 and a falling momentum factor.
  One holdout cannot confirm or kill a factor.
- **The event strategy is a proxy.** It uses a gap + volume filter, not an earnings
  calendar.
- **Six gaps in the dated list.** Six 2024 members have no Kite data and are listed, not
  filled in.

## Next steps

1. **Point-in-time data.** Rebuild the price history from NSE bhavcopies and the historical
   index constituents, so that delisted and dropped stocks are included.
2. **Point-in-time in-sample rerun.** Rerun Layer 2 in-sample on that universe, to measure
   how much of momentum's +20-30 pts/yr backtest is survivorship.
3. **Forward paper trading of 12-1 momentum.** This is the only idea left standing. It
   needs fresh data that no part of this study has seen, and realistic expectations are
   near the index, not the backtest.

## Disclaimer

This is a research project, published for transparency and education. **It is not
investment advice** and not a recommendation to buy or sell any security. It comes with
no guarantee of any kind: the code may contain bugs, and the data may contain errors.
**Past results, simulated or real, do not predict future returns.** Trading equities can
lose money, including more than the configured limits. If you use any part of it with real
money, the decision and the risk are yours. See also the risk section in
[docs/USAGE.md](docs/USAGE.md#risks-read-before-using-real-money).

Not affiliated with Zerodha or NSE. "Kite Connect" is a Zerodha product.

## License

[MIT](LICENSE)
