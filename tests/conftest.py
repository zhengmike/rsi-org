from __future__ import annotations

import pytest

_AMBIENT_LLM_ENV_VARS = (
    "RSI_ORG_PROVIDER",
    "RSI_ORG_MODEL_CMD",
    "RSI_ORG_MODEL",
    "OPENAI_API_KEY",
    "OPENAI_BASE_URL",
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_BASE_URL",
    "GEMINI_API_KEY",
    "RSI_ORG_VERTEX_PROJECT",
    "VERTEX_PROJECT",
    "RSI_ORG_VERTEX_LOCATION",
)


@pytest.fixture(autouse=True)
def _isolate_ambient_llm_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent developer shell API keys from triggering live network calls during unit tests."""
    for var in _AMBIENT_LLM_ENV_VARS:
        monkeypatch.delenv(var, raising=False)
