
# Project: kite-trader

Personal equity trading system for Zerodha (Kite Connect), my own money only.
OS: Windows 11. Language: Python 3.14. Package manager: pip + venv (`python -m venv .venv`).

Two separate tracks share the infrastructure (auth, broker, rate limiter, logging, journal,
holidays). Each track's hard rules apply only to that track.

- Intraday track (MIS): research finished, no setup beat costs over 2 years
  (event study, tag `intraday-research-v1`, results in `journal/event_studies/`).
- Weekly track (CNC): see "Weekly track" below.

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
- All config in `config/settings.yaml` (+ `config/weekly.yaml` for the weekly track) + `.env`
  (API key/secret). `.env`, tokens, logs, journal are gitignored.
- Every money calculation uses `Decimal` or is rounded to tick size (0.05) explicitly.
- Structured logging (JSON lines) to `logs/YYYY-MM-DD.log` and console.
- `pytest` tests for every module that has logic. No network calls in tests (mock the broker).
- Never place a LIVE order unless `mode: LIVE` in config AND the CLI flag `--live` is passed.
