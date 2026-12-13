"""SQLite persistence for conversation history and cumulative usage stats.

Provides :class:`PersistenceStore`, a thin stdlib-``sqlite3`` wrapper that
survives bot restarts by saving each committed user/assistant exchange and
lifetime token statistics per user, with configurable retention pruning.

Design rules
------------
* Persistence is strictly best-effort: every public method catches and logs
  its own exceptions and returns a neutral value (``None`` / ``False`` /
  ``[]``) so a broken database can never crash the bot or corrupt
  in-memory history.
* The database file is validated with ``PRAGMA integrity_check`` on open; a
  corrupt file is renamed to ``<db>.corrupt-<timestamp>`` and a fresh
  database is created in its place.
* All writes go through short-lived connections (safe under asyncio's
  single-threaded event loop and simple manual threading).
"""

from __future__ import annotations

import logging
import os
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class UserRecord:
    """Lifetime cumulative statistics for a single user."""

    user_id: int
    last_message_at: float | None
    prompt_tokens: int
    completion_tokens: int
    total_turns: int
    total_searches: int
    summary: str


class PersistenceStore:
    """Best-effort SQLite persistence for conversations and usage stats.

    Parameters
    ----------
    db_path:
        Filesystem path of the SQLite database file.  Parent directories
        are created on first use.
    """

    def __init__(self, db_path: str | os.PathLike[str]) -> None:
        self._db_path = Path(db_path)
        self._disabled = False
        self._ensure_parent()
        self._initialize()

    # ── Internal helpers ─────────────────────────────────────────────

    def _ensure_parent(self) -> None:
        parent = self._db_path.parent
        if str(parent) and not parent.exists():
            parent.mkdir(parents=True, exist_ok=True)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self._db_path, timeout=5.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _initialize(self) -> None:
        """Create schema; recover from a corrupt database file."""
        conn: sqlite3.Connection | None = None
        try:
            conn = self._connect()
            integrity = conn.execute("PRAGMA integrity_check").fetchone()
            if integrity is not None and integrity[0] != "ok":
                raise sqlite3.DatabaseError(
                    f"integrity_check failed: {integrity[0]!r}"
                )
            self._create_schema(conn)
        except (sqlite3.Error, OSError) as exc:
            logger.warning(
                "Persistence DB %s is unusable (%s); backing up and recreating",
                self._db_path,
                exc,
            )
            if conn is not None:
                try:
                    conn.close()
                except sqlite3.Error:
                    pass
            self._backup_corrupt()
            try:
                conn = self._connect()
                self._create_schema(conn)
            except (sqlite3.Error, OSError) as exc2:
                logger.error(
                    "Could not recreate persistence DB %s: %s — persistence "
                    "disabled for this run",
                    self._db_path,
                    exc2,
                )
                self._disabled = True
                return
        finally:
            if conn is not None:
                try:
                    conn.close()
                except sqlite3.Error:
                    pass
    def _backup_corrupt(self) -> None:
        """Rename the corrupt DB (and WAL/SHM sidecars) out of the way."""
        stamp = int(time.time())
        for suffix in ("", "-wal", "-shm"):
            candidate = Path(str(self._db_path) + suffix)
            if candidate.exists():
                try:
                    candidate.rename(
                        Path(f"{self._db_path}.corrupt-{stamp}{suffix}")
                    )
                except OSError as exc:
                    logger.warning("Could not back up %s: %s", candidate, exc)

    def _create_schema(self, conn: sqlite3.Connection) -> None:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS messages (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id     INTEGER NOT NULL,
                turn_index  INTEGER NOT NULL,
                role        TEXT    NOT NULL,
                content     TEXT    NOT NULL,
                created_at  REAL    NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_messages_user
                ON messages (user_id, turn_index);

            CREATE TABLE IF NOT EXISTS users (
                user_id           INTEGER PRIMARY KEY,
                last_message_at   REAL,
                prompt_tokens     INTEGER NOT NULL DEFAULT 0,
                completion_tokens INTEGER NOT NULL DEFAULT 0,
                total_turns       INTEGER NOT NULL DEFAULT 0,
                total_searches    INTEGER NOT NULL DEFAULT 0,
                summary           TEXT    NOT NULL DEFAULT ''
            );
            """
        )
        conn.commit()

    # ── Public API ───────────────────────────────────────────────────

    @property
    def enabled(self) -> bool:
        """``False`` when the database could not be opened at all."""
        return not self._disabled

    def save_exchange(
        self,
        user_id: int,
        user_content: str,
        assistant_content: str,
        *,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        searches: int = 0,
    ) -> bool:
        """Persist one committed user/assistant exchange and update stats.

        Returns ``True`` on success, ``False`` on any failure (logged).
        """
        if not self.enabled:
            return False
        now = time.time()
        try:
            conn = self._connect()
            try:
                with conn:
                    last_turn = conn.execute(
                        "SELECT COALESCE(MAX(turn_index), -1) "
                        "FROM messages WHERE user_id = ?",
                        (user_id,),
                    ).fetchone()[0]
                    turn = int(last_turn) + 1
                    conn.execute(
                        "INSERT INTO messages "
                        "(user_id, turn_index, role, content, created_at) "
                        "VALUES (?, ?, 'user', ?, ?)",
                        (user_id, turn, user_content, now),
                    )
                    conn.execute(
                        "INSERT INTO messages "
                        "(user_id, turn_index, role, content, created_at) "
                        "VALUES (?, ?, 'assistant', ?, ?)",
                        (user_id, turn, assistant_content, now),
                    )
                    conn.execute(
                        """
                        INSERT INTO users
                            (user_id, last_message_at, prompt_tokens,
                             completion_tokens, total_turns, total_searches)
                        VALUES (?, ?, ?, ?, 1, ?)
                        ON CONFLICT(user_id) DO UPDATE SET
                            last_message_at   = excluded.last_message_at,
                            prompt_tokens     = prompt_tokens
                                              + excluded.prompt_tokens,
                            completion_tokens = completion_tokens
                                              + excluded.completion_tokens,
                            total_turns       = total_turns + 1,
                            total_searches    = total_searches
                                              + excluded.total_searches
                        """,
                        (
                            user_id,
                            now,
                            int(prompt_tokens),
                            int(completion_tokens),
                            int(searches),
                        ),
                    )
                return True
            finally:
                conn.close()
        except (sqlite3.Error, OSError) as exc:
            logger.warning("save_exchange failed for user %d: %s", user_id, exc)
            return False

    def load_history(self, user_id: int) -> list[dict[str, str]]:
        """Return the user's stored messages as ``{"role", "content"}`` dicts.

        Oldest first.  Returns an empty list on failure or when no data.
        """
        if not self.enabled:
            return []
        try:
            conn = self._connect()
            try:
                rows = conn.execute(
                    "SELECT role, content FROM messages "
                    "WHERE user_id = ? ORDER BY turn_index ASC, id ASC",
                    (user_id,),
                ).fetchall()
            finally:
                conn.close()
            return [
                {"role": row["role"], "content": row["content"]}
                for row in rows
            ]
        except (sqlite3.Error, OSError) as exc:
            logger.warning("load_history failed for user %d: %s", user_id, exc)
            return []

    def get_user_record(self, user_id: int) -> UserRecord | None:
        """Return the cumulative :class:`UserRecord`, or ``None``."""
        if not self.enabled:
            return None
        try:
            conn = self._connect()
            try:
                row = conn.execute(
                    "SELECT * FROM users WHERE user_id = ?", (user_id,)
                ).fetchone()
            finally:
                conn.close()
            if row is None:
                return None
            return UserRecord(
                user_id=int(row["user_id"]),
                last_message_at=row["last_message_at"],
                prompt_tokens=int(row["prompt_tokens"]),
                completion_tokens=int(row["completion_tokens"]),
                total_turns=int(row["total_turns"]),
                total_searches=int(row["total_searches"]),
                summary=str(row["summary"]),
            )
        except (sqlite3.Error, OSError) as exc:
            logger.warning(
                "get_user_record failed for user %d: %s", user_id, exc
            )
            return None

    def set_user_summary(self, user_id: int, summary: str) -> bool:
        """Store the rolling summary text for *user_id* (Phase 2 use)."""
        if not self.enabled:
            return False
        try:
            conn = self._connect()
            try:
                with conn:
                    conn.execute(
                        """
                        INSERT INTO users (user_id, summary)
                        VALUES (?, ?)
                        ON CONFLICT(user_id) DO UPDATE SET
                            summary = excluded.summary
                        """,
                        (user_id, summary),
                    )
                return True
            finally:
                conn.close()
        except (sqlite3.Error, OSError) as exc:
            logger.warning(
                "set_user_summary failed for user %d: %s", user_id, exc
            )
            return False

    def record_search(self, user_id: int) -> bool:
        """Increment the user's lifetime search counter by one."""
        if not self.enabled:
            return False
        try:
            conn = self._connect()
            try:
                with conn:
                    conn.execute(
                        """
                        INSERT INTO users (user_id, total_searches)
                        VALUES (?, 1)
                        ON CONFLICT(user_id) DO UPDATE SET
                            total_searches = total_searches + 1
                        """,
                        (user_id,),
                    )
                return True
            finally:
                conn.close()
        except (sqlite3.Error, OSError) as exc:
            logger.warning("record_search failed for user %d: %s", user_id, exc)
            return False

    def clear_user(self, user_id: int) -> bool:
        """Delete all persisted messages and stats for *user_id*."""
        if not self.enabled:
            return False
        try:
            conn = self._connect()
            try:
                with conn:
                    conn.execute(
                        "DELETE FROM messages WHERE user_id = ?", (user_id,)
                    )
                    conn.execute(
                        "DELETE FROM users WHERE user_id = ?", (user_id,)
                    )
                return True
            finally:
                conn.close()
        except (sqlite3.Error, OSError) as exc:
            logger.warning("clear_user failed for user %d: %s", user_id, exc)
            return False

    def prune_expired(self, retention_days: int) -> int:
        """Delete data for users idle longer than *retention_days*.

        A *retention_days* of ``0`` (or less) means "keep everything" and
        is a no-op.  Returns the number of users pruned.
        """
        if not self.enabled or retention_days <= 0:
            return 0
        cutoff = time.time() - retention_days * 86400
        try:
            conn = self._connect()
            try:
                with conn:
                    expired = [
                        int(row[0])
                        for row in conn.execute(
                            "SELECT user_id FROM users "
                            "WHERE last_message_at IS NOT NULL "
                            "AND last_message_at < ?",
                            (cutoff,),
                        ).fetchall()
                    ]
                    for uid in expired:
                        conn.execute(
                            "DELETE FROM messages WHERE user_id = ?", (uid,)
                        )
                    conn.execute(
                        "DELETE FROM users WHERE last_message_at IS NOT NULL "
                        "AND last_message_at < ?",
                        (cutoff,),
                    )
                return len(expired)
            finally:
                conn.close()
        except (sqlite3.Error, OSError) as exc:
            logger.warning("prune_expired failed: %s", exc)
            return 0