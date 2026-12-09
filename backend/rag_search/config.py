from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=REPOSITORY_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    openrouter_api_key: SecretStr | None = None
    database_url: SecretStr | None = None
    chat_model: str = "openai/gpt-6-luna"
    rewrite_model: str = "openai/gpt-4o-mini"
    rerank_model: str = "cohere/rerank-v3.5"
    llm_timeout_seconds: float = Field(default=30, gt=0)
    request_timeout_seconds: float = Field(default=60, gt=0)
    max_retries: int = Field(default=2, ge=0)

    def validate_api_requirements(self) -> None:
        missing = [
            name
            for name, value in (
                ("OPENROUTER_API_KEY", self.openrouter_api_key),
                ("DATABASE_URL", self.database_url),
            )
            if value is None or not value.get_secret_value().strip()
        ]
        if missing:
            raise ValueError(f"Missing required settings: {', '.join(missing)}")


def get_settings() -> Settings:
    return Settings()
