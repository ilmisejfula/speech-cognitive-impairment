"""Back up derived outputs to a private Azure Blob Storage container.

Uploads cache/asr/, runs/, results/, cache/features_manual.csv, cache/folds.csv,
cache/test_probs/*.csv, cache/system_b/progress_test_*.json and cache/error_analysis/*.csv
with their repo-relative paths as blob names. Blobs that already exist with the
same size are skipped. Raw data and audio are never uploaded.

Usage (from the repo root):
    python src/backup_azure.py
"""

from __future__ import annotations

import os
from pathlib import Path

from azure.storage.blob import BlobServiceClient, ContainerClient
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONTAINER = "speech-cognitive-impairment"
FOLDERS = [ROOT / "cache" / "asr", ROOT / "runs", ROOT / "results"]
FILES = [ROOT / "cache" / "features_manual.csv", ROOT / "cache" / "folds.csv"]
PATTERNS = [(ROOT / "cache" / "test_probs", "*.csv"), (ROOT / "cache" / "system_b", "progress_test_*.json"),
            (ROOT / "cache" / "error_analysis", "*.csv")]
FORBIDDEN_DIR = ROOT / "data" / "raw"
FORBIDDEN_SUFFIX = ".wav"


def collect_files() -> list[Path]:
    """Every file to back up; asserts none is raw data or audio."""
    files = [p for folder in FOLDERS if folder.is_dir() for p in sorted(folder.rglob("*")) if p.is_file()]
    files += [p for p in FILES if p.is_file()]
    files += [p for folder, pattern in PATTERNS for p in sorted(folder.glob(pattern)) if p.is_file()]
    for path in files:
        assert not path.resolve().is_relative_to(FORBIDDEN_DIR.resolve()), "file under data/raw/ selected"
        assert path.suffix.lower() != FORBIDDEN_SUFFIX, "audio file selected"
    return files


def private_container() -> ContainerClient:
    """The backup container from .env credentials, created private if missing."""
    load_dotenv(ROOT / ".env", override=True)
    connection_string = os.getenv("AZURE_STORAGE_CONNECTION_STRING")
    assert connection_string, "AZURE_STORAGE_CONNECTION_STRING is not set in .env"
    name = os.getenv("AZURE_CONTAINER_NAME") or DEFAULT_CONTAINER
    container = BlobServiceClient.from_connection_string(connection_string).get_container_client(name)
    if not container.exists():
        container.create_container()
    assert container.get_container_properties().public_access is None, f"container {name} is not private"
    return container


def main() -> None:
    files = collect_files()
    container = private_container()
    existing = {blob.name: blob.size for blob in container.list_blobs()}

    uploaded = skipped = 0
    uploaded_bytes = skipped_bytes = 0
    for path in files:
        name = path.relative_to(ROOT).as_posix()
        size = path.stat().st_size
        if existing.get(name) == size:
            skipped += 1
            skipped_bytes += size
            continue
        with path.open("rb") as f:
            container.upload_blob(name, f, overwrite=True)
        uploaded += 1
        uploaded_bytes += size

    print(f"Container: {container.container_name}")
    print(f"Uploaded: {uploaded} files, {uploaded_bytes:,} bytes")
    print(f"Skipped (same size already present): {skipped} files, {skipped_bytes:,} bytes")


if __name__ == "__main__":
    main()
