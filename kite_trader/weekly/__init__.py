"""Weekly-cycle track: CNC delivery, long-only, flat by the week's last day 15:15.

Hard rules: CLAUDE.md "Weekly track". Settings: ``config/weekly.yaml``
(``weekly.config.load_weekly_settings``). Delivery charges: ``costs.delivery``.

Reuses the intraday infrastructure rather than copying it:
* broker / data: ``broker.kite_broker.KiteBroker`` (historical, quotes, orders) built from
  ``settings.yaml`` (rate limits, timeouts, retries) and the daily token;
* auth: ``auth.login_server`` + ``auth.token_store`` (manual daily 2FA login);
* logging: ``utils.logging_setup`` (JSON lines);
* journal: same SQLite pattern as ``execution.journal``, at ``weekly.journal_db``;
* holidays: the same ``data/static/nse_holidays_*.csv`` files;
* history: ``backtest.data_loader.HistoryStore`` (daily + minute Parquet cache).

Note: ``models.Product.CNC`` is marked read-only for the intraday track; order code for
this track must deliberately allow CNC, and only here.
"""
