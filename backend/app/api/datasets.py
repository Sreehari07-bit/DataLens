import uuid

from fastapi import APIRouter, HTTPException, UploadFile

from backend.app.core.config import settings
from app.data_engine import loader, profiler

router = APIRouter(prefix="/api/datasets", tags=["datasets"])


@router.post("/upload", status_code=201)
async def upload_dataset(file: UploadFile) -> dict:
    try:
        safe_name = loader.sanitize_filename(file.filename or "")
        ext = loader.validate_extension(safe_name, settings.allowed_extensions)
        data = await file.read(settings.max_upload_bytes + 1)
        loader.validate_content(data, ext, settings.max_upload_bytes)
        df = loader.load_dataframe(data, ext)
    except loader.DatasetLoadError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    dataset_id = uuid.uuid4().hex
    settings.originals_dir.mkdir(parents=True, exist_ok=True)
    (settings.originals_dir / f"{dataset_id}{ext}").write_bytes(data)

    return {"id": dataset_id, "filename": safe_name, "profile": profiler.profile_dataframe(df)}