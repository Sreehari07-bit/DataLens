from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.datasets import _get_or_404, _load_original
from app.api.schemas import ActionIn
from app.cleaning import actions as cleaning
from app.data_engine import profiler
from app.database.models import CleaningAction
from app.database.session import get_db

router = APIRouter(prefix="/api/datasets/{dataset_id}", tags=["history"])


def _actions(db: Session, dataset_id: str) -> list[CleaningAction]:
    return list(
        db.scalars(
            select(CleaningAction)
            .where(CleaningAction.dataset_id == dataset_id)
            .order_by(CleaningAction.step)
        )
    )


def _pairs(actions: list[CleaningAction]) -> list[tuple[str, dict]]:
    return [(a.kind, a.params) for a in actions]


@router.post("/actions", status_code=201)
def add_action(dataset_id: str, body: ActionIn, db: Session = Depends(get_db)) -> dict:
    ds = _get_or_404(db, dataset_id)
    df = _load_original(ds)
    existing = _actions(db, ds.id)
    current = cleaning.apply_history(df, _pairs(existing))
    try:
        cleaning.apply_action(current, body.kind, body.params)
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(status_code=422, detail=f"Missing parameter: {exc.args[0]}") from exc
    step = existing[-1].step + 1 if existing else 1
    db.add(CleaningAction(dataset_id=ds.id, step=step, kind=body.kind, params=body.params))
    db.commit()
    return {"step": step}


@router.get("/history")
def get_history(dataset_id: str, db: Session = Depends(get_db)) -> list[dict]:
    ds = _get_or_404(db, dataset_id)
    return [
        {"step": a.step, "kind": a.kind, "params": a.params, "created_at": a.created_at}
        for a in _actions(db, ds.id)
    ]


@router.delete("/actions/last", status_code=204)
def undo_last(dataset_id: str, db: Session = Depends(get_db)) -> None:
    ds = _get_or_404(db, dataset_id)
    existing = _actions(db, ds.id)
    if not existing:
        raise HTTPException(status_code=404, detail="Nothing to undo.")
    db.delete(existing[-1])
    db.commit()


@router.get("/versions/{version}")
def get_version(dataset_id: str, version: int, db: Session = Depends(get_db)) -> dict:
    ds = _get_or_404(db, dataset_id)
    existing = _actions(db, ds.id)
    if version < 0 or version > len(existing):
        raise HTTPException(status_code=404, detail="Version not found.")
    df = cleaning.apply_history(_load_original(ds), _pairs(existing[:version]))
    return {
        "version": version,
        "n_rows": int(len(df)),
        "missing_values": int(df.isna().sum().sum()),
        "preview": profiler.preview_dataframe(df),
    }