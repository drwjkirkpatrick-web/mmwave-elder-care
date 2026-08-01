"""
tests/conftest.py — Shared Test Fixtures
════════════════════════════════════════════════════════════════
"""

import asyncio
import os
import pytest

# Use in-memory SQLite for tests
os.environ["DB_PATH"] = ":memory:"
os.environ["APP_ENV"] = "development"


@pytest.fixture(autouse=True, scope="session")
def event_loop():
    """Provide a session-scoped event loop."""
    loop = asyncio.get_event_loop_policy().new_event_loop()
    yield loop
    loop.close()


@pytest.fixture(autouse=True, scope="session")
async def _init_db(event_loop):
    """Initialize SQLite tables before running tests."""
    from mmwave_elder_care.models.database import init_db, close_db
    await init_db()
    yield
    await close_db()
