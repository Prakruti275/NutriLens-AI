"""The durable scan dispatcher must survive a dropped PostgreSQL connection."""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, Mock

import psycopg
import pytest

from backend.scan_jobs import ScanJobDispatcher


def test_claim_recovers_without_restarting_or_logging_connection_details(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    async def exercise() -> None:
        dispatcher = ScanJobDispatcher()
        job = {"job_id": "recovered"}
        claim = Mock(side_effect=[psycopg.OperationalError("private-host"), [job]])
        processed = asyncio.Event()
        process = AsyncMock(side_effect=lambda _: processed.set())
        monkeypatch.setattr(dispatcher, "_claim", claim)
        monkeypatch.setattr(dispatcher, "_process", process)
        await dispatcher.start()
        try:
            await asyncio.wait_for(processed.wait(), timeout=5)
        finally:
            await dispatcher.stop()
        assert claim.call_count == 2
        process.assert_awaited_once_with(job)

    asyncio.run(exercise())
    assert "Scan queue unavailable" in caplog.text
    assert "private-host" not in caplog.text


def test_outage_backoff_ignores_wakeups_but_stops_immediately(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def exercise() -> None:
        dispatcher = ScanJobDispatcher()
        claim = Mock(side_effect=psycopg.OperationalError())
        monkeypatch.setattr(dispatcher, "_claim", claim)
        waiting = asyncio.Event()
        stop_wait = dispatcher._stop.wait

        async def observe_wait() -> bool:
            waiting.set()
            return await stop_wait()

        monkeypatch.setattr(dispatcher._stop, "wait", observe_wait)
        await dispatcher.start()
        try:
            await asyncio.wait_for(waiting.wait(), timeout=2)
            dispatcher._wake.set()
            await asyncio.sleep(0.05)
        finally:
            await asyncio.wait_for(dispatcher.stop(), timeout=0.5)
        assert claim.call_count == 1

    asyncio.run(exercise())


def test_claim_programming_errors_are_not_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    async def exercise() -> None:
        dispatcher = ScanJobDispatcher()
        claim = Mock(side_effect=psycopg.ProgrammingError())
        monkeypatch.setattr(dispatcher, "_claim", claim)
        try:
            with pytest.raises(psycopg.ProgrammingError):
                await asyncio.wait_for(dispatcher._run(), timeout=2)
        finally:
            await dispatcher.stop()
        assert claim.call_count == 1

    asyncio.run(exercise())
