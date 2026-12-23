"""platform_metrics: best-effort recording of per-call agent performance/quality signals."""

import asyncio

import pytest

from pydantic_agents.core import platform_metrics
from pydantic_agents.core.settings import settings
from tests.unit.db_stub import stub_database


class _Conn:
    def __init__(self, db):
        self.db = db

    async def execute(self, sql, *args):
        if "INSERT INTO platform_metrics" in sql:
            row_id, agent, run_id, duration, success, input_tokens, output_tokens, cost_usd, verdict, cached = args
            self.db[row_id] = {
                "id": row_id,
                "agent": agent,
                "run_id": run_id,
                "duration": duration,
                "success": success,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "cost_usd": cost_usd,
                "verdict": verdict,
                "cached_input_tokens": cached,
                "created_at": None,
            }

    async def fetch(self, sql, *args):
        rows = sorted(self.db.values(), key=lambda r: r["id"], reverse=True)
        if "WHERE agent" in sql:
            agent, limit = args
            rows = [r for r in rows if r["agent"] == agent]
        else:
            (limit,) = args
        return rows[:limit]


@pytest.fixture
def pool(monkeypatch):
    return stub_database(monkeypatch, platform_metrics, _Conn)


async def test_record_call_persists_a_row(pool):
    await platform_metrics.record_call("review", duration=1.5, success=True, verdict="passed")
    rows = await platform_metrics.recent_calls()
    assert len(rows) == 1
    assert rows[0]["agent"] == "review"
    assert rows[0]["success"] is True
    assert rows[0]["verdict"] == "passed"


async def test_recent_calls_filters_by_agent(pool):
    await platform_metrics.record_call("review")
    await platform_metrics.record_call("security")
    rows = await platform_metrics.recent_calls(agent="security")
    assert len(rows) == 1
    assert rows[0]["agent"] == "security"


async def test_disabled_without_a_database(monkeypatch):
    monkeypatch.setattr(settings, "database_url", None)
    await platform_metrics.record_call("review")  # no-op, must not raise
    assert await platform_metrics.recent_calls() == []


async def test_unreachable_database_is_best_effort(monkeypatch):
    monkeypatch.setattr(settings, "database_url", "postgresql://stub/db")

    async def boom():
        raise ConnectionError("db down")

    monkeypatch.setattr(platform_metrics.vector_db, "_get_pool", boom)
    await platform_metrics.record_call("review")  # must not raise
    assert await platform_metrics.recent_calls() == []


async def test_queries_run_on_the_loop_that_owns_the_pool(pool, monkeypatch):
    """The cached pool is bound to vector_db's background loop (vector searches create it there), so the helper
    must acquire it on that loop, not on the caller's: from the MCP server's loop asyncpg would refuse it."""
    from pydantic_agents.core import vector_db

    loops = []

    async def get_pool():
        loops.append(asyncio.get_running_loop())
        return pool

    monkeypatch.setattr(vector_db, "_get_pool", get_pool)
    await platform_metrics.record_call("review", duration=1.0)

    assert loops == [vector_db._bg_loop]
    assert loops[0] is not asyncio.get_running_loop()


def test_cached_input_is_priced_at_the_cached_rate(monkeypatch):
    from pydantic_agents.core.settings import settings

    monkeypatch.setattr(settings, "cost_default_input_per_1m_usd", 1.0)
    monkeypatch.setattr(settings, "cost_default_cached_input_per_1m_usd", 0.1)
    monkeypatch.setattr(settings, "cost_default_output_per_1m_usd", 2.0)
    # 1M input of which 600k cached: 400k * $1 + 600k * $0.1 = $0.46; 0 output.
    assert platform_metrics.estimate_cost_usd("cto", 1_000_000, 0, cached_input_tokens=600_000) == pytest.approx(0.46)
    # More cached than input is clamped to the input.
    assert platform_metrics.estimate_cost_usd("cto", 100, 0, cached_input_tokens=500) == pytest.approx(0.00001)


async def test_record_call_stores_cached_input_tokens(pool):
    await platform_metrics.record_call("review", input_tokens=1_000, output_tokens=10, cached_input_tokens=900)
    (row,) = await platform_metrics.recent_calls()
    assert row["cached_input_tokens"] == 900


async def test_record_call_clamps_cached_input_tokens_to_the_input(pool):
    await platform_metrics.record_call("review", input_tokens=100, output_tokens=1, cached_input_tokens=500)
    (row,) = await platform_metrics.recent_calls()
    assert row["cached_input_tokens"] == 100


@pytest.mark.parametrize(
    ("cached", "expected"),
    [(700, "(cached in=700)"), (0, "(cached in=0)"), (None, None)],
)
def test_format_usage_shows_cached_input_only_when_known(cached, expected):
    row = {
        "agent": "review",
        "runs": 1,
        "successes": 1,
        "p50_seconds": 1.0,
        "p95_seconds": 1.0,
        "runs_with_tokens": 1,
        "input_tokens": 1_000,
        "output_tokens": 10,
        "cached_input_tokens": cached,
        "cost_usd": None,
        "verdict_passed": 0,
        "verdict_failed": 0,
        "last_failure": None,
    }
    text = platform_metrics.format_usage([row], 7)
    if expected is None:
        assert "cached in=" not in text
    else:
        assert expected in text
