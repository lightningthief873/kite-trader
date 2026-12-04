
# Project: kite-trader

Personal intraday equity trading system for Zerodha (Kite Connect), my own money only.
OS: Windows 11. Language: Python 3.14. Package manager: pip + venv (`python -m venv .venv`).

## Trading constraints (hard rules)

- Capital: Rs 10,000. Segment: NSE equity cash, product MIS (intraday) only. No F&O, no CNC.
- Session: scanner runs 09:15 to 09:30 IST, entries 09:30 to 10:15, ALL positions flat by 10:30 IST.
- Daily goal: Rs 60 NET profit after every charge. Once reached, stop new entries and trail open ones.
- Daily max loss: configurable, default Rs 45. On breach: cancel all open orders, exit all positions, stop.
- Max concurrent positions: 6 (configurable). Max 3 to 4 symbols per strategy per day.
- Leverage: MIS gives up to 5x, but position size is decided by RISK, never by available margin.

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
- All config in `config/settings.yaml` + `.env` (API key/secret). `.env`, tokens, logs, journal are gitignored.
- Every money calculation uses `Decimal` or is rounded to tick size (0.05) explicitly.
- Structured logging (JSON lines) to `logs/YYYY-MM-DD.log` and console.
- `pytest` tests for every module that has logic. No network calls in tests (mock the broker).
- Never place a LIVE order unless `mode: LIVE` in config AND the CLI flag `--live` is passed.
