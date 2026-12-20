import pytest
from pydantic import ValidationError

from src.settings import Settings


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (
        "OPENAI_API_KEY",
        "BASE_URL",
        "DEFAULT_MODEL",
        "MAX_TOKENS",
        "LOG_LEVEL",
        "DEBUG",
    ):
        monkeypatch.delenv(var, raising=False)


def test_valid_config() -> None:
    settings = Settings(
        _env_file=None,
        openai_api_key="test-key",
        base_url="https://openrouter.ai/api/v1",
        default_model="gpt-4o-mini",
        max_tokens=2000,
        log_level="debug",
        debug=True,
    )

    assert settings.openai_api_key == "test-key"
    assert settings.base_url == "https://openrouter.ai/api/v1"
    assert settings.default_model == "gpt-4o-mini"
    assert settings.max_tokens == 2000
    assert settings.log_level == "DEBUG"
    assert settings.debug is True


def test_missing_api_key() -> None:
    with pytest.raises(ValidationError):
        Settings(
            _env_file=None,
            base_url="https://openrouter.ai/api/v1",
        )


def test_missing_base_url() -> None:
    with pytest.raises(ValidationError):
        Settings(
            _env_file=None,
            openai_api_key="test-key",
        )


def test_invalid_max_tokens() -> None:
    with pytest.raises(ValidationError):
        Settings(
            _env_file=None,
            openai_api_key="test-key",
            base_url="https://openrouter.ai/api/v1",
            max_tokens=0,
        )


def test_defaults() -> None:
    settings = Settings(
        _env_file=None,
        openai_api_key="test-key",
        base_url="https://openrouter.ai/api/v1",
    )

    assert settings.default_model == "openrouter/free"
    assert settings.max_tokens == 1000
    assert settings.log_level == "INFO"
    assert settings.debug is False
