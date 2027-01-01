import pytest

from rick_and_morty_agent_loop.client import PROVIDERS


@pytest.fixture(autouse=True)
def no_keys(monkeypatch):
    """Start every test with no API keys, whatever .env or the shell holds."""
    for _, _, key in PROVIDERS.values():
        monkeypatch.delenv(key, raising=False)
