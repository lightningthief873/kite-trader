"""Build the right broker for the configured mode.

LIVE orders require BOTH ``mode: LIVE`` in settings.yaml AND ``live_flag=True``
(the ``--live`` CLI flag). Anything else gets a paper broker or an error.
"""

from __future__ import annotations

import logging

from kite_trader.broker.base import Broker
from kite_trader.broker.kite_broker import KiteBroker
from kite_trader.broker.paper_broker import PaperBroker
from kite_trader.config import ConfigError, Mode, Settings

log = logging.getLogger(__name__)


def create_broker(settings: Settings, access_token: str, *, live_flag: bool = False) -> Broker:
    if settings.mode is Mode.LIVE:
        if not live_flag:
            raise ConfigError("settings.yaml says LIVE but --live was not passed; refusing")
        log.warning("LIVE broker: real orders will be placed")
        return KiteBroker(settings, access_token, enable_live_orders=True)

    if live_flag:
        log.warning("--live passed but settings.yaml mode is PAPER; running PAPER")
    data = KiteBroker(settings, access_token, enable_live_orders=False)
    return PaperBroker(settings, data)
