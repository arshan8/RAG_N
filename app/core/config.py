from pydantic_settings import BaseSettings, SettingsConfigDict
from typing import Optional


class Settings(BaseSettings):
    QDRANT_HOST: str = "localhost"
    QDRANT_PORT: int = 6333
    QDRANT_COLLECTION: str = "documents"
    EMBEDDING_PROVIDER: str = "openai"  # or 'ollama'
    OPENAI_API_KEY: Optional[str] = None
    OPENROUTER_API_KEY: Optional[str] = None
    OPENROUTER_URL: Optional[str] = "https://api.openrouter.ai"
    CHUNK_SIZE: int = 1000
    CHUNK_OVERLAP: int = 200
    # Local embedding model (sentence-transformers) configuration
    EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"
    EMBEDDING_DIM: int = 384
    MODEL_CHAT: str = "gpt-4o-mini"
    # Force utf-8 encoding to prevent Windows from corrupting keys with special characters
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")


settings = Settings()
