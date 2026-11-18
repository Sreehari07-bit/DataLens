import re
from pathlib import Path
import io
import pandas as pd


class DatasetLoadError(ValueError):
    """Raised when an uploaded file is unsafe or unreadable."""


def sanitize_filename(name: str) -> str:
    base = Path(name.replace("\\", "/")).name
    base = re.sub(r"[^A-Za-z0-9._-]", "_", base).lstrip(".")
    if not base:
        raise DatasetLoadError("Invalid filename.")
    return base[:100]
_XLSX_MAGIC = b"PK\x03\x04"  # .xlsx files are zip archives


def validate_extension(filename: str, allowed: tuple[str, ...]) -> str:
    ext = Path(filename).suffix.lower()
    if ext not in allowed:
        raise DatasetLoadError(f"Unsupported file type '{ext}'. Allowed: {', '.join(allowed)}")
    return ext


def validate_content(data: bytes, ext: str, max_bytes: int) -> None:
    if not data:
        raise DatasetLoadError("File is empty.")
    if len(data) > max_bytes:
        raise DatasetLoadError(f"File exceeds the {max_bytes // (1024 * 1024)} MB limit.")
    if ext == ".xlsx" and not data.startswith(_XLSX_MAGIC):
        raise DatasetLoadError("File content is not a valid .xlsx workbook.")
    if ext == ".csv" and b"\x00" in data[:8192]:
        raise DatasetLoadError("File content is binary, not CSV text.")
def load_dataframe(data: bytes, ext: str) -> pd.DataFrame:
    try:
        if ext == ".csv":
            try:
                df = pd.read_csv(io.BytesIO(data), encoding="utf-8-sig")
            except UnicodeDecodeError:
                df = pd.read_csv(io.BytesIO(data), encoding="latin-1")
        else:
            df = pd.read_excel(io.BytesIO(data), engine="openpyxl")
    except Exception as exc:
        raise DatasetLoadError(f"Could not parse file: {type(exc).__name__}") from exc

    if df.shape[0] == 0 or df.shape[1] == 0:
        raise DatasetLoadError("Dataset has no rows or no columns.")
    df.columns = [str(c).strip() for c in df.columns]
    return df