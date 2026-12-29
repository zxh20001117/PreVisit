from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        extra="ignore",
    )

    llm_base_url: str = "http://127.0.0.1:8001/v1"
    llm_api_key: str = ""
    llm_model: str = "judge-model"
    llm_timeout_seconds: float = Field(default=30.0, gt=0)
    llm_retry_total_timeout_seconds: float = Field(default=600.0, gt=0, allow_inf_nan=False)
    llm_retry_max_delay_seconds: float = Field(default=5.0, gt=0, allow_inf_nan=False)
    llm_temperature: float = Field(default=0.8, ge=0, le=2)
    llm_max_tokens: int = Field(default=160, ge=1)


@lru_cache
def get_settings() -> Settings:
    return Settings()
