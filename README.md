# DataLens

Data quality and ML readiness platform (work in progress).

## Setup (Windows PowerShell)

    py -3.12 -m venv .venv
    .venv\Scripts\Activate.ps1
    pip install -r backend\requirements.txt
    cd backend
    copy .env.example .env
    python -m uvicorn app.main:app --reload

API docs: http://localhost:8000/docs

## Tests

    cd backend
    python -m pytest -q
    ruff check .

## Status

Done: file upload and validation, dataset profiling, dataset list/detail/profile API.