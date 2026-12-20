from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        hide_input_in_errors=True,
        extra="ignore",
    )

    TOKEN: str
    BASE_URL: str
    DEFAULT_MODEL: str = "openrouter/free"
    MAX_TOKENS: int = 1000
    LOG_LEVEL: str = "INFO"
    DEBUG: bool = False


@lru_cache(maxsize=None)
def get_settings() -> Settings:
    """
    Возвращает закешированный экземпляр настроек приложения.
    """
    return Settings()
