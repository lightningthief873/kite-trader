"""Stores the day's Kite access token in ``.tokens/YYYY-MM-DD.json``.

Kite access tokens expire at 06:00 IST the morning after they are issued, so a token is
accepted only if it was created today (IST) and that 06:00 cutoff has not passed. A
token generated before 06:00 therefore dies the same morning, so log in after 06:00.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from pathlib import Path

from kite_trader.utils.clock import now_ist, to_ist

TOKEN_EXPIRY = time(6, 0)


class TokenError(Exception):
    """Base class for token problems."""


class TokenNotFoundError(TokenError):
    """No token saved for today."""


class StaleTokenError(TokenError):
    """A token exists but is from another day or past its expiry."""


@dataclass(frozen=True, slots=True)
class StoredToken:
    access_token: str
    user_id: str
    created_at: datetime

    @property
    def expires_at(self) -> datetime:
        cutoff = self.created_at.replace(
            hour=TOKEN_EXPIRY.hour, minute=TOKEN_EXPIRY.minute, second=0, microsecond=0
        )
        return cutoff if cutoff > self.created_at else cutoff + timedelta(days=1)


class TokenStore:
    def __init__(self, directory: Path, *, clock: Callable[[], datetime] = now_ist) -> None:
        self.directory = directory
        self._clock = clock

    def path_for(self, day: date) -> Path:
        return self.directory / f"{day.isoformat()}.json"

    def save(self, access_token: str, user_id: str = "") -> Path:
        if not access_token:
            raise ValueError("access_token is empty")
        now = self._clock()
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self.path_for(now.date())
        tmp = path.with_suffix(".tmp")
        payload = {
            "access_token": access_token,
            "user_id": user_id,
            "created_at": now.isoformat(),
        }
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp, path)  # atomic on Windows and POSIX
        return path

    def load_today(self) -> StoredToken:
        now = self._clock()
        path = self.path_for(now.date())
        if not path.exists():
            raise TokenNotFoundError(f"no token for {now.date()} - run: python scripts/login.py")
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            token = StoredToken(
                access_token=str(data["access_token"]),
                user_id=str(data.get("user_id", "")),
                created_at=to_ist(datetime.fromisoformat(data["created_at"])),
            )
        except (KeyError, ValueError, TypeError) as exc:
            raise StaleTokenError(f"unreadable token file {path}") from exc

        if not token.access_token:
            raise StaleTokenError(f"empty access token in {path}")
        if token.created_at.date() != now.date():
            raise StaleTokenError(f"token in {path} was created {token.created_at.date()}")
        if now >= token.expires_at:
            raise StaleTokenError(
                f"token expired at {token.expires_at:%Y-%m-%d %H:%M} IST - log in again"
            )
        return token

    def get_access_token(self) -> str:
        return self.load_today().access_token
