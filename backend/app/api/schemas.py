from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict


class DatasetOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    original_filename: str
    file_type: str
    size_bytes: int
    n_rows: int
    n_columns: int
    uploaded_at: datetime


class DatasetDetail(DatasetOut):
    preview: dict[str, Any]


class OverrideIn(BaseModel):
    column: str
    semantic_type: str