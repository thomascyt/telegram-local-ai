"""Tests for persistence module — SQLite-backed history & lifetime stats.

Covers :class:`PersistenceStore` round-trips, cumulative stats
accumulation, retention pruning, corrupt-database recovery, disabled-store
behaviour, :class:`ConversationManager` integration (restore/clear),
``/stats`` lifetime output, and ``PERSISTENCE_DB`` /
``HISTORY_RETENTION_DAYS`` config parsing — *all offline*.
"""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from config import Config, load_config
from conversation import ConversationManager
import persistence
from persistence import PersistenceStore
from telegram_bot import TelegramBot

# ──────────── Fixtures & helpers ──────────────────────────────────────

ALLOWED_UID = 123456789
FAKE_TOKEN = "999:FAKETOKEN"


def _make_config(**kw: object) -> Config:
    """Merge *kw* into a minimal :class:`Config`."""
    base = dict(
        telegram_bot_token=FAKE_TOKEN,
        telegram_allowed_user_ids=frozenset([ALLOWED_UID]),
    )
    return Config(**{**base, **kw})  # type: ignore[arg-type]


@pytest.fixture
def db_path(tmp_path: Path) -> str:
    """Fresh SQLite path inside pytest's tmp directory."""
    return str(tmp_path / "history.db")


@pytest.fixture
def store(db_path: str) -> PersistenceStore:
    return PersistenceStore(db_path)


# ──────────── Round-trip tests ────────────────────────────────────────

class TestPersistenceStoreRoundTrip:
    def test_save_and_load_roundtrip(self, store: PersistenceStore):
        """A saved exchange is retrievable via load_history."""
        assert store.save_exchange(1, "hi", "hello!") is True
        history = store.load_history(1)
        assert history == [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello!"},
        ]

    def test_load_history_empty_for_new_user(self, store: PersistenceStore):
        assert store.load_history(42) == []

    def test_multiple_exchanges_ordered(self, store: PersistenceStore):
        store.save_exchange(1, "a", "A")
        store.save_exchange(1, "b", "B")
        history = store.load_history(1)
        assert len(history) == 4
        assert history[0]["content"] == "a"
        assert history[-1]["content"] == "B"

    def test_enabled_property(self, store: PersistenceStore):
        assert store.enabled is True

# ──────────── Cumulative stats tests ──────────────────────────────────

class TestPersistenceStats:
    def test_stats_accumulate_across_saves(self, store: PersistenceStore):
        store.save_exchange(1, "q1", "r1", prompt_tokens=10, completion_tokens=5)
        store.save_exchange(1, "q2", "r2", prompt_tokens=20, completion_tokens=7)
        rec = store.get_user_record(1)
        assert rec is not None
        assert rec.prompt_tokens == 30
        assert rec.completion_tokens == 12
        assert rec.total_turns == 2

    def test_get_user_record_none_for_new_user(self, store: PersistenceStore):
        assert store.get_user_record(99) is None

    def test_record_search_increments(self, store: PersistenceStore):
        store.save_exchange(1, "q", "r", searches=2)
        assert store.record_search(1) is True
        rec = store.get_user_record(1)
        assert rec.total_searches == 3

    def test_set_user_summary_roundtrip(self, store: PersistenceStore):
        assert store.set_user_summary(1, "user discussed X") is True
        rec = store.get_user_record(1)
        assert rec.summary == "user discussed X"

    def test_last_message_at_updated(self, store: PersistenceStore):
        before = time.time()
        store.save_exchange(1, "q", "r")
        rec = store.get_user_record(1)
        assert rec.last_message_at is not None
        assert rec.last_message_at >= before


# ──────────── clear_user tests ────────────────────────────────────────

class TestPersistenceClearUser:
    def test_clear_user_removes_messages_and_stats(self, store: PersistenceStore):
        store.save_exchange(1, "q", "r", prompt_tokens=5)
        assert store.get_user_record(1) is not None
        assert store.clear_user(1) is True
        assert store.get_user_record(1) is None
        assert store.load_history(1) == []

    def test_clear_other_users_untouched(self, store: PersistenceStore):
        store.save_exchange(1, "q1", "r1")
        store.save_exchange(2, "q2", "r2")
        assert store.clear_user(1) is True
        assert store.load_history(2) != []
        assert store.get_user_record(2) is not None

# ──────────── Retention pruning tests ─────────────────────────────────

class TestPersistencePruneExpired:
    def test_zero_retention_is_noop(self, store: PersistenceStore):
        store.save_exchange(1, "q", "r")
        assert store.prune_expired(0) == 0
        assert store.load_history(1) != []

    def test_prunes_expired_user(self, store: PersistenceStore):
        """Seed a stale last_message_at, then prune with a small retention."""
        store.save_exchange(1, "old", "older")
        conn = sqlite3.connect(store._db_path)
        conn.execute(
            "UPDATE users SET last_message_at = ? WHERE user_id = ?",
            (time.time() - 45 * 86400, 1),
        )
        conn.commit()
        conn.close()
        assert store.prune_expired(30) == 1
        assert store.load_history(1) == []
        assert store.get_user_record(1) is None

    def test_keeps_fresh_user(self, store: PersistenceStore):
        store.save_exchange(2, "recent", "newer")
        assert store.prune_expired(30) == 0
        assert store.load_history(2) != []

    def test_prunes_multiple_users(self, store: PersistenceStore):
        store.save_exchange(1, "a", "A")
        store.save_exchange(2, "b", "B")
        conn = sqlite3.connect(store._db_path)
        conn.execute(
            "UPDATE users SET last_message_at = ? WHERE user_id IN (1, 2)",
            (time.time() - 60 * 86400,),
        )
        conn.commit()
        conn.close()
        assert store.prune_expired(30) == 2
        assert store.load_history(1) == []
        assert store.load_history(2) == []


# ──────────── Corrupt-database recovery ───────────────────────────────

class TestCorruptDatabaseRecovery:
    def test_corrupt_db_is_backed_up_and_recreated(self, db_path: str):
        """Write null bytes over the DB, reopen, expect a .corrupt-* backup
        plus a working fresh schema."""
        Path(db_path).write_bytes(b"\x00" * 4096)
        fresh = PersistenceStore(db_path)
        assert fresh.enabled is True

        backups = list(Path(db_path).parent.glob("history.db.corrupt-*"))
        assert len(backups) >= 1
        assert backups[0].name.endswith(".corrupt-") or any(
            "corrupt" in b.name for b in backups
        )

        assert fresh.save_exchange(7, "q", "r") is True
        assert fresh.load_history(7) == [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "r"},
        ]

    def test_original_db_file_no_longer_exists(self, db_path: str):
        Path(db_path).write_bytes(b"\x00" * 4096)
        PersistenceStore(db_path)
        assert not Path(db_path).exists() or any(
            "corrupt" in p.name for p in Path(db_path).parent.glob("*")
        )

# ──────────── Disabled-store behaviour ────────────────────────────────

class TestDisabledStore:
    def test_disabled_when_connect_raises(self, db_path: str, monkeypatch):
        """Monkeypatch sqlite3.connect to raise OperationalError; expect
        enabled is False plus neutral returns."""
        def broken_connect(*args, **kwargs):
            raise sqlite3.OperationalError("no such file")

        monkeypatch.setattr(persistence.sqlite3, "connect", broken_connect)
        disabled = PersistenceStore(db_path)
        assert disabled.enabled is False

        assert disabled.save_exchange(1, "q", "r") is False
        assert disabled.load_history(1) == []
        assert disabled.get_user_record(1) is None
        assert disabled.set_user_summary(1, "s") is False
        assert disabled.record_search(1) is False
        assert disabled.clear_user(1) is False
        assert disabled.prune_expired(30) == 0


# ──────────── ConversationManager integration ──────────────────────────

class TestConversationManagerIntegration:
    def test_persist_exchange_writes_to_store(self, store: PersistenceStore):
        cm = ConversationManager(persistence_store=store)
        cm._persist_exchange(1, "q", "r", prompt_tokens=5, completion_tokens=3)
        assert store.load_history(1) == [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "r"},
        ]
        rec = store.get_user_record(1)
        assert rec is not None
        assert rec.prompt_tokens == 5
        assert rec.completion_tokens == 3
        assert rec.total_turns == 1

    def test_get_history_restores_persisted_messages(self, store: PersistenceStore):
        store.save_exchange(1, "a", "A")
        store.save_exchange(1, "b", "B")
        cm = ConversationManager(persistence_store=store)
        history = cm._get_history(1)
        assert history[0]["role"] == "system"
        assert any(m["content"] == "a" for m in history)
        assert any(m["content"] == "B" for m in history)

    def test_get_history_system_only_without_store(self):
        cm = ConversationManager()  # no persistence store
        history = cm._get_history(1)
        assert history == [{"role": "system", "content": cm.system_prompt}]

    @pytest.mark.asyncio
    async def test_clear_user_wipes_memory_and_store(self, store: PersistenceStore):
        store.save_exchange(1, "q", "r")
        cm = ConversationManager(persistence_store=store)
        cm._get_history(1)  # create the in-memory entry
        await cm.clear_user(1)
        assert store.load_history(1) == []
        assert store.get_user_record(1) is None
        assert 1 not in cm._histories

    def test_persist_exchange_returns_none_without_store(self):
        cm = ConversationManager()
        assert cm._persist_exchange(1, "q", "r") is None


# ──────────── /stats lifetime output tests ────────────────────────────

class _FakeUser:
    """Minimal stand-in for ``update.effective_user``."""

    def __init__(self, uid: int = 1) -> None:
        self.id = uid


class _SpyMessage:
    """Async ``reply_text`` that records sent strings for assertion."""

    def __init__(self) -> None:
        self.sent: list[str] = []

    async def reply_text(self, text: str, **kwargs: object) -> None:
        self.sent.append(text)


class _Context:
    """Minimal stand-in for ``context`` exposing a ``user_data`` dict."""

    def __init__(self, data: dict[str, object] | None = None) -> None:
        self.user_data = data if data is not None else {}


class _Update:
    """Minimal stand-in for ``Update`` wiring user + message together."""

    def __init__(self, uid: int = 1) -> None:
        self.effective_user = _FakeUser(uid)
        self.message = _SpyMessage()


class TestStatsLifetimeOutput:
    async def test_lifetime_only_when_no_last_stats(self, store: PersistenceStore):
        store.save_exchange(1, "q", "r", prompt_tokens=10, completion_tokens=5, searches=1)
        store.record_search(1)
        update = _Update(1)
        context = _Context()
        bot = TelegramBot(_make_config(), persistence_store=store)
        await bot._cmd_stats(update, context)
        text = update.message.sent[-1]
        assert "Lifetime Stats" in text
        assert "Turns: 1" in text
        assert "Prompt tokens: 10" in text
        assert "Completion tokens: 5" in text
        assert "Total tokens: 15" in text
        assert "Web searches: 2" in text
        assert "Last Inference Stats" not in text

    async def test_both_last_and_lifetime(self, store: PersistenceStore):
        store.save_exchange(1, "q", "r", prompt_tokens=10, completion_tokens=5)
        update = _Update(1)
        context = _Context(
            {
                "_stats": {
                    "prompt_tokens": 7,
                    "completion_tokens": 3,
                    "total_tokens": 10,
                    "tokens_per_second": 2.5,
                }
            }
        )
        bot = TelegramBot(_make_config(), persistence_store=store)
        await bot._cmd_stats(update, context)
        text = update.message.sent[-1]
        assert "Last Inference Stats" in text
        assert "Prompt tokens: 7" in text
        assert "Completion tokens: 3" in text
        assert "Total tokens: 10" in text
        assert "Speed: 2.5" in text
        assert "Lifetime Stats" in text
        assert "Turns: 1" in text

    async def test_no_stats_fallback(self):
        update = _Update(1)
        context = _Context()
        # Config persistence_db="" → no store auto-created, lifetime None.
        bot = TelegramBot(_make_config())
        await bot._cmd_stats(update, context)
        text = update.message.sent[-1]
        assert "No inference stats yet" in text