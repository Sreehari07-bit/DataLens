import uuid

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, UploadFile
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.schemas import DatasetDetail, DatasetOut
from app.core.config import settings
from app.data_engine import loader, profiler
from app.database.models import Dataset
from app.database.session import get_db

router = APIRouter(prefix="/api/datasets", tags=["datasets"])


def _get_or_404(db: Session, dataset_id: str) -> Dataset:
    ds = db.get(Dataset, dataset_id)
    if ds is None:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    return ds


def _load_original(ds: Dataset) -> pd.DataFrame:
    path = settings.originals_dir / ds.stored_filename
    if not path.is_file():
        raise HTTPException(status_code=410, detail="Original file is no longer available.")
    return loader.load_dataframe(path.read_bytes(), "." + ds.file_type)


@router.post("/upload", response_model=DatasetOut, status_code=201)
async def upload_dataset(file: UploadFile, db: Session = Depends(get_db)) -> Dataset:
    try:
        safe_name = loader.sanitize_filename(file.filename or "")
        ext = loader.validate_extension(safe_name, settings.allowed_extensions)
        data = await file.read(settings.max_upload_bytes + 1)
        loader.validate_content(data, ext, settings.max_upload_bytes)
        df = loader.load_dataframe(data, ext)
    except loader.DatasetLoadError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    dataset_id = uuid.uuid4().hex
    stored = f"{dataset_id}{ext}"
    settings.originals_dir.mkdir(parents=True, exist_ok=True)
    (settings.originals_dir / stored).write_bytes(data)

    ds = Dataset(
        id=dataset_id,
        original_filename=safe_name,
        stored_filename=stored,
        file_type=ext.lstrip("."),
        size_bytes=len(data),
        n_rows=df.shape[0],
        n_columns=df.shape[1],
    )
    db.add(ds)
    db.commit()
    return ds


@router.get("", response_model=list[DatasetOut])
def list_datasets(db: Session = Depends(get_db)) -> list[Dataset]:
    return list(db.scalars(select(Dataset).order_by(Dataset.uploaded_at.desc())))


@router.get("/{dataset_id}", response_model=DatasetDetail)
def get_dataset(dataset_id: str, db: Session = Depends(get_db)) -> dict:
    ds = _get_or_404(db, dataset_id)
    df = _load_original(ds)
    return {**DatasetOut.model_validate(ds).model_dump(), "preview": profiler.preview_dataframe(df)}


@router.get("/{dataset_id}/profile")
def get_profile(dataset_id: str, db: Session = Depends(get_db)) -> dict:
    ds = _get_or_404(db, dataset_id)
    return profiler.profile_dataframe(_load_original(ds))