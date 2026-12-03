"""Hard spending caps for the paid escalation path.

Every escalation first *reserves* its worst-case cost inside one SQLite write transaction
(BEGIN IMMEDIATE), so concurrent requests cannot jointly overshoot a cap; the reservation is
then settled with the actual cost (or released on failure). Caps fail closed."""

import sqlite3
import threading
import time
from dataclasses import dataclass


@dataclass
class Caps:
    daily_usd: float = 1.0
    total_usd: float = 5.0
    daily_requests: int = 500


class Budget:
    def __init__(self, path: str, caps: Caps):
        self.caps = caps
        self.lock = threading.Lock()
        self.db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("""CREATE TABLE IF NOT EXISTS ledger (
            id INTEGER PRIMARY KEY AUTOINCREMENT, day TEXT NOT NULL, created REAL NOT NULL,
            reserved_usd REAL NOT NULL, actual_usd REAL, status TEXT NOT NULL,
            input_tokens INTEGER DEFAULT 0, cached_tokens INTEGER DEFAULT 0, output_tokens INTEGER DEFAULT 0,
            trigger TEXT)""")

    @staticmethod
    def _today() -> str:
        return time.strftime("%Y-%m-%d", time.gmtime())

    def _spent(self, where: str, args: tuple) -> tuple[float, int]:
        # pending rows count at their reservation, settled rows at their actual cost
        row = self.db.execute(
            f"SELECT COALESCE(SUM(CASE WHEN status='pending' THEN reserved_usd ELSE actual_usd END), 0), COUNT(*) "
            f"FROM ledger WHERE status != 'released' {where}", args).fetchone()
        return row[0], row[1]

    def reserve(self, worst_case_usd: float, trigger: str) -> tuple[int | None, str]:
        """Returns (reservation id, "ok") or (None, reason)."""
        day = self._today()
        with self.lock:
            self.db.execute("BEGIN IMMEDIATE")
            try:
                day_usd, day_n = self._spent("AND day = ?", (day,))
                total_usd, _ = self._spent("", ())
                if day_n + 1 > self.caps.daily_requests:
                    reason = "daily_requests_cap"
                elif day_usd + worst_case_usd > self.caps.daily_usd:
                    reason = "daily_usd_cap"
                elif total_usd + worst_case_usd > self.caps.total_usd:
                    reason = "total_usd_cap"
                else:
                    cur = self.db.execute(
                        "INSERT INTO ledger (day, created, reserved_usd, status, trigger) VALUES (?, ?, ?, 'pending', ?)",
                        (day, time.time(), worst_case_usd, trigger))
                    self.db.execute("COMMIT")
                    return cur.lastrowid, "ok"
                self.db.execute("COMMIT")
                return None, reason
            except Exception:
                self.db.execute("ROLLBACK")
                raise

    def settle(self, rid: int, actual_usd: float, input_tokens=0, cached_tokens=0, output_tokens=0) -> None:
        with self.lock:
            self.db.execute("UPDATE ledger SET status='settled', actual_usd=?, input_tokens=?, cached_tokens=?, "
                            "output_tokens=? WHERE id=?", (actual_usd, input_tokens, cached_tokens, output_tokens, rid))

    def release(self, rid: int) -> None:
        with self.lock:
            self.db.execute("UPDATE ledger SET status='released', actual_usd=0 WHERE id=?", (rid,))

    def status(self) -> dict:
        with self.lock:
            day_usd, day_n = self._spent("AND day = ?", (self._today(),))
            total_usd, total_n = self._spent("", ())
        return {"day_usd": round(day_usd, 6), "day_requests": day_n, "total_usd": round(total_usd, 6),
                "total_requests": total_n, "caps": vars(self.caps)}
