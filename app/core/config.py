from __future__ import annotations

import os
from pathlib import Path


class Settings:
    def __init__(self) -> None:
        self.app_name = os.getenv("APP_NAME", "Legal Assistant RAG")
        self.data_dir = Path(os.getenv("DATA_DIR", "./data")).resolve()
        self.database_url = os.getenv("DATABASE_URL", f"sqlite:///{self.data_dir / 'legal.db'}")
        self.index_dir = Path(os.getenv("INDEX_DIR", str(self.data_dir / "indexes"))).resolve()
        # каталог или ZIP с документами, которые загружаются при старте (пусто — не загружать)
        self.kb_path = os.getenv("KB_PATH", "")
        self.max_upload_bytes = int(os.getenv("MAX_UPLOAD_BYTES", str(20 * 1024 * 1024)))
        self.api_key = os.getenv("API_KEY", "")
        self.embedding_dim = int(os.getenv("EMBEDDING_DIM", "256"))
        self.llm_base_url = os.getenv("LLM_BASE_URL", "")
        self.llm_model = os.getenv("LLM_MODEL", "")
        self.llm_api_key = os.getenv("LLM_API_KEY", "")
        self.llm_timeout = float(os.getenv("LLM_TIMEOUT", "30"))
        self.llm_temperature = float(os.getenv("LLM_TEMPERATURE", "0"))
        # с запасом на рассуждения модели: обрезанный JSON не разобрать
        self.llm_max_tokens = int(os.getenv("LLM_MAX_TOKENS", "4096"))

    def prepare_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.index_dir.mkdir(parents=True, exist_ok=True)


settings = Settings()
