# kite-trader

Personal intraday (MIS) equity trading system for Zerodha Kite Connect. See `CLAUDE.md`
for the trading rules. Runs in **PAPER** mode unless `mode: LIVE` is set in
`config/settings.yaml` **and** `--live` is passed on the command line.

## One-time setup (Windows)

```powershell
git clone https://github.com/lightningthief873/kite-trader.git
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

## Backtesting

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
through **[docs/GO_LIVE.md](docs/GO_LIVE.md)**.

## Development

```powershell
.venv\Scripts\ruff check .
.venv\Scripts\mypy kite_trader scripts tests
.venv\Scripts\python -m pytest
```
