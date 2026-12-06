"""Battery research track: classic technical rules, quant factor strategies, NIFTY and
random entries compared under one cost model, with a pre-registered pass gate
(docs/PREREGISTRATION.md) and an enforced holdout (``holdout.HoldoutGuard``).

Layout:
    config.py   typed config/battery.yaml (periods, capital tiers, slippage, gates)
    holdout.py  holdout periods, the guard, audited unlock
    data.py     the only data-access layer for battery/tournament code

Costs come from ``kite_trader.costs`` (``products.round_trip`` for MIS/CNC charges,
``slippage.SlippageModel`` for half-spread + impact).
"""
