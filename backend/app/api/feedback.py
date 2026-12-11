from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.schemas import FeedbackIn
from app.database.models import Dataset, Feedback
from app.database.session import get_db
from app.feedback.ranking import rank_kinds, summarise_feedback

router = APIRouter(prefix="/api/feedback", tags=["feedback"])


def load_summary(db: Session) -> dict:
    rows = db.execute(select(Feedback.kind, Feedback.decision)).all()
    return summarise_feedback([(kind, decision) for kind, decision in rows])


@router.post("", status_code=201)
def record_feedback(body: FeedbackIn, db: Session = Depends(get_db)) -> dict:
    if db.get(Dataset, body.dataset_id) is None:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    db.add(Feedback(
        dataset_id=body.dataset_id,
        column_name=body.column,
        kind=body.kind,
        decision=body.decision,
    ))
    db.commit()
    return {"recorded": True}


@router.get("/summary")
def get_summary(db: Session = Depends(get_db)) -> dict:
    summary = load_summary(db)
    return {"kinds": summary, "ranking": rank_kinds(summary)}