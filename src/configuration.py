from enum import StrEnum
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class EnvironmentEnum(StrEnum):
    LOCAL = "local"
    DEVELOPMENT = "development"
    PRODUCTION = "production"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    ROOT_DIR: Path = Path(__file__).resolve().parent.parent
    ENVIRONMENT: EnvironmentEnum = EnvironmentEnum.PRODUCTION
    HOST: str = "0.0.0.0"
    PORT: int = 8080
    DEBUG: bool = False

    # Vocabularies are downloaded by `just fetch-tokenizers`, not vendored.
    TOKENIZER_DIR: Path = Path(__file__).resolve().parent.parent / ".tokenizers"
    TIKTOKEN_CACHE_DIR: Path = (
        Path(__file__).resolve().parent.parent / ".tokenizers" / "tiktoken"
    )

    # Published price sheets, versioned by effective_from.
    PRICE_DIR: Path = Path(__file__).resolve().parent.parent / "data" / "prices"

    # Local Ollama, used to check counts against a real model's own numbers.
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    OLLAMA_MODEL: str = "llama3.2:3b"

    POSTGRESQL_HOST: str = "localhost"
    # 5433, so this can run alongside the first project in the series, which
    # already binds 5432.
    POSTGRESQL_PORT: int = 5433
    POSTGRESQL_USERNAME: str = "postgres"
    POSTGRESQL_PASSWORD: str = "postgres"
    POSTGRESQL_DB: str = "postgres"
    POSTGRESQL_SCHEMA: str = "public"
    POSTGRESQL_ECHO: bool = False

    @property
    def POSTGRESQL_URI(self) -> str:
        return (
            f"postgresql+asyncpg://{self.POSTGRESQL_USERNAME}:{self.POSTGRESQL_PASSWORD}"
            f"@{self.POSTGRESQL_HOST}:{self.POSTGRESQL_PORT}/{self.POSTGRESQL_DB}"
        )
