import pytest

from rick_and_morty_agent_loop import client

KEYS = {
    "openrouter": "OPENROUTER_API_KEY",
    "openai": "OPENAI_API_KEY",
    "claude": "ANTHROPIC_API_KEY",
}


def test_detect_no_keys_exits():
    with pytest.raises(SystemExit, match="no API key set"):
        client.detect()


def test_detect_blank_keys_do_not_count(monkeypatch):
    for key in KEYS.values():
        monkeypatch.setenv(key, "")
    with pytest.raises(SystemExit):
        client.detect()


@pytest.mark.parametrize("name", list(KEYS))
def test_detect_single_key(monkeypatch, name):
    monkeypatch.setenv(KEYS[name], "x")
    assert client.detect() == name


def test_detect_skips_blank_for_set(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "")
    monkeypatch.setenv("OPENAI_API_KEY", "x")
    assert client.detect() == "openai"


def test_detect_ties_break_in_providers_order(monkeypatch):
    for key in KEYS.values():
        monkeypatch.setenv(key, "x")
    assert client.detect() == next(iter(client.PROVIDERS))
    monkeypatch.delenv("OPENROUTER_API_KEY")
    assert client.detect() == "openai"


@pytest.fixture
def captured(monkeypatch):
    seen = []
    monkeypatch.setattr(client, "infer_model", lambda s: seen.append(s) or s)
    return seen


def test_resolve_unknown_provider():
    with pytest.raises(SystemExit, match="unknown provider 'nope'"):
        client.resolve("nope")


def test_resolve_named_provider_missing_key():
    with pytest.raises(SystemExit, match="OPENAI_API_KEY"):
        client.resolve("openai")


def test_resolve_default_model(monkeypatch, captured):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")
    client.resolve("claude")
    prefix, default, _ = client.PROVIDERS["claude"]
    assert captured == [f"{prefix}:{default}"]


def test_resolve_detects_provider_when_blank(monkeypatch, captured):
    monkeypatch.setenv("OPENAI_API_KEY", "x")
    client.resolve()
    assert captured == [f"openai:{client.PROVIDERS['openai'][1]}"]


def test_resolve_model_override(monkeypatch, captured):
    monkeypatch.setenv("OPENAI_API_KEY", "x")
    client.resolve("openai", "custom-model")
    assert captured == ["openai:custom-model"]
