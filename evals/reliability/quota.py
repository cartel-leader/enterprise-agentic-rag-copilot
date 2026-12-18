"""Persistent conservative rolling limits. Reserve before dispatch, even on a crash."""

import time
from dataclasses import dataclass
from email.utils import parsedate_to_datetime


class Pause(RuntimeError):
    pass


@dataclass(frozen=True)
class Limits:
    rpm: int = 10
    rpd: int = 100
    tpm: int = 8000
    tpd: int = 200000

    def __post_init__(self):
        if not (
            1 <= self.rpm <= 10
            and 1 <= self.rpd <= 100
            and 1 <= self.tpm <= 8000
            and 1 <= self.tpd <= 200000
        ):
            raise ValueError("Supply account limits within public free ceilings")


def delay(value, now):
    try:
        return max(0, float(value))
    except (ValueError, TypeError):
        try:
            return max(0, parsedate_to_datetime(value).timestamp() - now)
        except (ValueError, TypeError, OverflowError):
            return 60


class Ledger:
    def __init__(self, db, limits, clock=time.time, sleep=time.sleep):
        self.db, self.limits, self.clock, self.sleep = db, limits, clock, sleep
        db.executescript("""
        CREATE TABLE IF NOT EXISTS requests (at REAL, tokens INTEGER, status TEXT);
        CREATE TABLE IF NOT EXISTS cooldown (until REAL);
        CREATE TABLE IF NOT EXISTS headroom (until REAL, remaining INTEGER);
        """)

    def reserve(self, tokens, retry=False):
        cap = self.limits
        if tokens > cap.tpm:
            raise Pause("Request exceeds token ceiling")
        while True:
            now = self.clock()
            with self.db:
                self.db.execute("BEGIN IMMEDIATE")
                until = self.db.execute("SELECT max(until) FROM cooldown").fetchone()[0] or 0
                n, used = self.db.execute(
                    "SELECT count(*),coalesce(sum(tokens),0) FROM requests WHERE at>?",
                    (now - 86400,),
                ).fetchone()
                if n + 1 > cap.rpd - (
                    0 if retry else min(6, cap.rpd // 10)
                ) or used + tokens > cap.tpd * (1 if retry else 0.95):
                    raise Pause("Daily budget reached. Resume after capacity returns.")
                headroom = self.db.execute(
                    "SELECT remaining FROM headroom WHERE until>? ORDER BY rowid DESC LIMIT 1",
                    (now,),
                ).fetchone()
                if headroom and headroom[0] <= (0 if retry else min(6, cap.rpd // 10)):
                    raise Pause("Account request headroom exhausted")
                minute, spent, first = self.db.execute(
                    "SELECT count(*),coalesce(sum(tokens),0),min(at) FROM requests WHERE at>?",
                    (now - 60,),
                ).fetchone()
                if minute >= cap.rpm or spent + tokens > cap.tpm:
                    until = max(until, first + 60.1)
                if until <= now:
                    self.db.execute("UPDATE headroom SET remaining=remaining-1")
                    return self.db.execute(
                        "INSERT INTO requests VALUES (?,?,?)", (now, tokens, "pending")
                    ).lastrowid
            if until - now > 65:
                raise Pause("Quota cooldown saved")
            self.sleep(until - now)

    def finish(self, rid, status, headers, actual=None):
        wait = 0
        if status == 429:
            wait = delay(headers.get("retry-after"), self.clock())
        if headers.get("x-ratelimit-remaining-requests") == "0":
            wait = max(wait, 86400)
        remaining = headers.get("x-ratelimit-remaining-tokens", "")
        if remaining.isdigit() and int(remaining) < self.limits.tpm:
            # Respect lower headroom reported by the service, including other clients.
            with self.db:
                used = self.db.execute(
                    "SELECT coalesce(sum(tokens),0) FROM requests WHERE at>?", (self.clock() - 60,)
                ).fetchone()[0]
            if int(remaining) < self.limits.tpm - used:
                wait = max(wait, 60)
        with self.db:
            self.db.execute(
                "UPDATE requests SET tokens=coalesce(?,tokens),status=? WHERE rowid=?",
                (actual, str(status), rid),
            )
            left = headers.get("x-ratelimit-remaining-requests", "")
            if left.isdigit():
                self.db.execute(
                    "INSERT INTO headroom VALUES (?,?)", (self.clock() + 86400, int(left))
                )
            if wait:
                self.db.execute("INSERT INTO cooldown VALUES (?)", (self.clock() + wait,))
