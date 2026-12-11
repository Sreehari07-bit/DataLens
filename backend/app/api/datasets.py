import uuid

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, UploadFile
from sqlalchemy import select
from sqlalchemy.orm import Session
from app.api.feedback import load_summary
from app.api.schemas import DatasetDetail, DatasetOut, OverrideIn
from app.core.config import settings
from app.data_engine import corrections, duplicates, imputation, loader, profiler, semantic
from app.database.models import ColumnOverride, Dataset
from app.database.session import get_db
from app.feedback import ranking

router = APIRouter(prefix="/api/datasets", tags=["datasets"])

NEAR_DUPLICATE_TYPES = {"person_name", "geographic", "category"}

CORRECTION_TYPES = {"geographic", "category"}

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


def _find_override(db: Session, dataset_id: str, column: str) -> ColumnOverride | None:
    return db.scalar(
        select(ColumnOverride).where(
            ColumnOverride.dataset_id == dataset_id,
            ColumnOverride.column_name == column,
        )
    )


def _understand(db: Session, ds: Dataset, df: pd.DataFrame) -> list[dict]:
    results = semantic.infer_dataframe(df)
    overrides = {
        o.column_name: o.semantic_type
        for o in db.scalars(select(ColumnOverride).where(ColumnOverride.dataset_id == ds.id))
    }
    for r in results:
        chosen = overrides.get(r["column"])
        if chosen:
            r["auto_guess"] = {"semantic_type": r["semantic_type"], "confidence": r["confidence"]}
            r.update(
                semantic_type=chosen,
                confidence=1.0,
                reasons=["set by user"],
                suggested_constraints=semantic.CONSTRAINTS.get(chosen, []),
                needs_review=False,
                overridden=True,
            )
        else:
            r["overridden"] = False
    return results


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


@router.get("/{dataset_id}/understanding")
def get_understanding(dataset_id: str, db: Session = Depends(get_db)) -> list[dict]:
    ds = _get_or_404(db, dataset_id)
    return _understand(db, ds, _load_original(ds))


@router.get("/{dataset_id}/duplicates")
def get_duplicates(dataset_id: str, db: Session = Depends(get_db)) -> dict:
    ds = _get_or_404(db, dataset_id)
    df = _load_original(ds)
    types = {r["column"]: r["semantic_type"] for r in _understand(db, ds, df)}

    compare_columns = [c for c in df.columns if types.get(str(c)) != "identifier"]
    text_columns = [c for c in df.columns if types.get(str(c)) in NEAR_DUPLICATE_TYPES]

    return {
        "exact": duplicates.exact_duplicates(df, columns=compare_columns),
        "near": {
            str(c): duplicates.near_duplicates(df[c].drop_duplicates())
            for c in text_columns
        },
    }

@router.get("/{dataset_id}/cleaning-suggestions")
def get_cleaning_suggestions(dataset_id: str, db: Session = Depends(get_db)) -> list[dict]:
    ds = _get_or_404(db, dataset_id)
    df = _load_original(ds)
    understood = _understand(db, ds, df)

    results = []
    for column, info in zip(df.columns, understood):
        series = df[column]
        kind = info["semantic_type"]
        results.append({
            "column": info["column"],
            "semantic_type": kind,
            "imputation": imputation.suggest_imputation(series, kind),
            "corrections": (
                corrections.suggest_corrections(series) if kind in CORRECTION_TYPES else []
            ),
                })

    summary = load_summary(db)
    for item in results:
        item["priority"] = ranking.priority(item, summary)
    results.sort(key=lambda item: item["priority"], reverse=True)
    return results

@router.put("/{dataset_id}/understanding")
def set_override(dataset_id: str, body: OverrideIn, db: Session = Depends(get_db)) -> dict:
    ds = _get_or_404(db, dataset_id)
    df = _load_original(ds)
    if body.column not in df.columns:
        raise HTTPException(status_code=404, detail="Column not found.")
    if body.semantic_type not in semantic.CONSTRAINTS:
        allowed = ", ".join(sorted(semantic.CONSTRAINTS))
        raise HTTPException(status_code=422, detail=f"Unknown type. Allowed: {allowed}")
    row = _find_override(db, ds.id, body.column)
    if row:
        row.semantic_type = body.semantic_type
    else:
        db.add(ColumnOverride(
            dataset_id=ds.id, column_name=body.column, semantic_type=body.semantic_type
        ))
    db.commit()
    return next(r for r in _understand(db, ds, df) if r["column"] == body.column)


@router.delete("/{dataset_id}/understanding", status_code=204)
def clear_override(dataset_id: str, column: str, db: Session = Depends(get_db)) -> None:
    ds = _get_or_404(db, dataset_id)
    row = _find_override(db, ds.id, column)
    if row is None:
        raise HTTPException(status_code=404, detail="No override for that column.")
    db.delete(row)
    db.commit()