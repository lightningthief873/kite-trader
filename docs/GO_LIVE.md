# Go-live checklist

Do not pass `--live` until every box below is ticked. Each item has a way to verify it.
If anything fails, go back to PAPER; there is no deadline.

## 1. Infrastructure

- [ ] **Static IP added in the Kite developer console**, and orders are confirmed to come
      from it. The SEBI framework only accepts API orders from your whitelisted static IP.
  - Find your public IP: `curl https://api.ipify.org` (from the machine that will trade).
  - Add it at <https://developers.kite.trade/apps> → your app → static IP.
  - Confirm: after the first LIVE order, check the order's details in Kite (or the order
    response) and compare the IP with the one you registered. If your ISP gives you a
    dynamic IP, buy a static IP or use a VPS with one first.
- [ ] Windows time zone is India Standard Time and the clock is synced
      (`w32tm /query /status`).
- [ ] `data/static/nse_holidays_<year>.csv` matches NSE's official list for the current
      year (the 2027 file is provisional until NSE publishes it).
- [ ] Charge rates in `config/settings.yaml` match <https://zerodha.com/charges> today.
- [ ] Wake timers are allowed and the PC does not sleep or reboot for updates between
      09:00 and 10:45 (Windows Update → active hours).

## 2. Evidence from PAPER

- [ ] **At least 15 paper sessions completed** (`journal/reports/` has ≥ 15 PAPER reports).
- [ ] **Combined net expectancy positive after charges** over those sessions:
      `.venv\Scripts\python scripts\weekly_review.py --weeks 4` shows positive net, and no
      strategy you plan to run is flagged "DISABLE?".
- [ ] The backtest of the same strategies with the same parameters is also positive net,
      and walk-forward shows no OVERFITTING warning for them
      (`scripts\run_backtest.py --walk-forward config\backtest_grid.example.yaml`).
- [ ] Paper results are in line with the backtest. A large gap means one of them is
      wrong: investigate before going further.

## 3. Safety drills (in PAPER)

- [ ] **Kill switch tested manually**: with a paper position open, press Ctrl+C in the
      trader window. Check that the console says KILL SWITCH, the position closes, and
      the end-of-day report shows `open_positions: 0`.
- [ ] Restart drill: with a paper position open, close the window, start
      `run_trader.py --paper` again, and confirm it resumes the trade (log line "trades
      restored") and still manages its stop and target.
- [ ] Token drill: run without logging in and confirm it refuses to start with a clear
      message.
- [ ] You have read today's `logs\YYYY-MM-DD.log` at least once end to end and
      understand every WARNING.

## 4. First LIVE week: reduced size

Edit `config/settings.yaml` for the first week:

```yaml
mode: LIVE
risk_per_trade_rupees: 7.5   # HALF of the normal 15
max_positions: 2
```

- [ ] `risk_per_trade_rupees` halved and `max_positions: 2`.
- [ ] Run manually (not from the scheduled task, which is PAPER-only):
      `.venv\Scripts\python scripts\run_trader.py --live` and type `LIVE` at the prompt.
- [ ] Watch the Kite app for the whole session the first few days. Every entry must get
      a stop-loss order immediately after it fills.
- [ ] After each day: compare the end-of-day report with Zerodha's contract note
      (charges and P&L should agree within a few paise per trade).
- [ ] After the week: if net is positive and nothing unexpected happened, return to normal
      size **one setting at a time** (risk first, then positions), a week apart.

## Stop going LIVE immediately if

- any position is ever left without a stop-loss order,
- the daily loss limit is hit twice in one week,
- live results diverge clearly from paper for the same days,
- you see an order you cannot explain from the logs.

Switch back with `mode: PAPER` and investigate.
