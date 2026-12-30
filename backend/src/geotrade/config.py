"""Typed application settings. Provider, model, and infrastructure choices stay external."""

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="GEOTRADE_", env_file=".env", extra="ignore")

    database_url: str = "sqlite:///geotrade.db"
    stale_after_seconds: int | None = Field(default=None, ge=0)
