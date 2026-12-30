"""Typed application settings. Later steps add their own settings here."""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="GEOTRADE_", env_file=".env", extra="ignore")

    database_url: str = "sqlite:///geotrade.db"
