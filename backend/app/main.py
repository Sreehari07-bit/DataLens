from fastapi import FastAPI

from app.api import datasets

app = FastAPI(title="DataLens", version="0.1.0")
app.include_router(datasets.router)


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}
