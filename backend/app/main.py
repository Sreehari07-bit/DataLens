from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api import datasets, feedback, history
from app.database.session import init_db


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    yield


app = FastAPI(title="DataLens", version="0.1.0", lifespan=lifespan)
app.include_router(datasets.router)
app.include_router(feedback.router)
app.include_router(history.router)


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}

