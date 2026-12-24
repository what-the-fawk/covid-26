"""Database and application settings."""

from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class DatabaseSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", hide_input_in_errors=True)

    database_url: str = Field(default="sqlite:///./predictions.sqlite3", repr=False)


class Settings(DatabaseSettings):
    admin_username: str = Field(default="admin", min_length=1)
    admin_password: SecretStr = Field(min_length=12)
    jwt_secret: SecretStr = Field(min_length=32)
    token_ttl_minutes: int = Field(default=30, ge=1, le=1440)
    weights_path: Path = Path("models/total_runs/tune_orig_3.pt")
