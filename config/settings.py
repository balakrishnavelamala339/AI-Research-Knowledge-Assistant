from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # LLM
    gemini_api_key: str = "your_key_here"
    llm_model: str = "gemini-1.5-flash"

    # Storage
    raw_docs_dir: str = "./data/raw_documents"
    vector_db_dir: str = "./data/vector_db"
    dataset_dir: str = "./data/dataset"
    model_path: str = "./models/tf_classifier.h5"
    tokenizer_path: str = "./models/tokenizer.pickle"

    # Database
    database_url: str = "sqlite:///./data/app.db"

    # Chunking
    chunk_size: int = 1000
    chunk_overlap: int = 150

    # Retrieval
    top_k: int = 4
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    model_config = SettingsConfigDict(env_file=".env", extra="ignore", protected_namespaces=())


settings = Settings()
