from datetime import datetime
from typing import Any, Literal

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


class FeedbackIn(BaseModel):
    dataset_id: str
    column: str
    kind: Literal["anomaly", "duplicate", "imputation", "correction"]
    decision: Literal["accepted", "rejected"]


class ActionIn(BaseModel):
    kind: Literal["impute", "correct", "drop_duplicates"]
    params: dict[str, Any] = {}