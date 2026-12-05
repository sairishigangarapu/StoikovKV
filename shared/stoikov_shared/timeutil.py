"""Time helpers. Internally nanoseconds since epoch, exchange timezone Asia/Kolkata."""

from __future__ import annotations

import time
from datetime import datetime, timezone, timedelta
from typing import Optional

IST = timezone(timedelta(hours=5, minutes=30))


def now_ns() -> int:
    return time.time_ns()


def ms_to_ns(ms: float) -> int:
    return int(ms * 1_000_000)


def ns_to_ms(ns: int) -> float:
    return ns / 1_000_000


def ns_to_ist(ns: int) -> datetime:
    return datetime.fromtimestamp(ns / 1e9, tz=IST)


def ist_to_ns(dt: datetime) -> int:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=IST)
    return int(dt.timestamp() * 1e9)


def to_ns(dt: datetime) -> int:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return int(dt.timestamp() * 1e9)


def parse_iso_ns(value: str) -> Optional[int]:
    if not value:
        return None
    txt = value.strip().replace("Z", "+00:00")
    try:
        return to_ns(datetime.fromisoformat(txt))
    except ValueError:
        pass
    for fmt in ("%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S", "%d-%b-%Y", "%Y-%m-%d", "%d/%m/%Y"):
        try:
            return to_ns(datetime.strptime(txt, fmt))
        except ValueError:
            continue
    return None
