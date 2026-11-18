from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="DATALENS_", extra="ignore")

    max_upload_mb: int = 25
    originals_dir: Path = BACKEND_DIR / "storage" / "originals"
    allowed_extensions: tuple[str, ...] = (".csv", ".xlsx")

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024


settings = Settings()