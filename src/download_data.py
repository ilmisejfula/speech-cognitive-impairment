"""Download the gated CognoSpeak/PROCESS-2 dataset to data/raw/ and verify it.

Usage (from the repo root):
    python src/download_data.py
"""

from __future__ import annotations

import hashlib
import os
import sys
from collections import Counter
from fnmatch import fnmatch
from pathlib import Path

from dotenv import load_dotenv
from huggingface_hub import HfApi, snapshot_download

REPO_ID = "CognoSpeak/PROCESS-2"
REPO_TYPE = "dataset"
ROOT = Path(__file__).resolve().parent.parent
LOCAL_DIR = ROOT / "data" / "raw"
IGNORE_PATTERNS = [".DS_Store", "**/.DS_Store", ".gitattributes"]
CHUNK_SIZE = 8 * 1024 * 1024


def is_ignored(path: str) -> bool:
    return any(fnmatch(path, p) or fnmatch(Path(path).name, p) for p in IGNORE_PATTERNS)


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest()


def lfs_field(lfs, name: str):
    # BlobLfsInfo is a dataclass in recent huggingface_hub versions, a dict in older ones.
    if lfs is None:
        return None
    if isinstance(lfs, dict):
        return lfs.get(name)
    return getattr(lfs, name, None)


def load_token() -> str:
    load_dotenv(ROOT / ".env", override=True)
    token = os.getenv("HF_TOKEN", "").strip()
    if not token:
        sys.exit("HF_TOKEN is not set. Add it to .env (see .env.example).")
    return token


def download(token: str) -> None:
    print(f"Downloading {REPO_ID} to {LOCAL_DIR.relative_to(ROOT)} ...")
    # Files already complete locally are skipped; interrupted downloads resume.
    snapshot_download(
        repo_id=REPO_ID,
        repo_type=REPO_TYPE,
        local_dir=LOCAL_DIR,
        token=token,
        ignore_patterns=IGNORE_PATTERNS,
    )


def verify(token: str) -> bool:
    print("Verifying against repo metadata ...")
    info = HfApi().dataset_info(REPO_ID, files_metadata=True, token=token)
    expected = [s for s in info.siblings if not is_ignored(s.rfilename)]

    missing: list[str] = []
    size_mismatches: list[str] = []
    hash_mismatches: list[str] = []
    found = 0

    for sibling in expected:
        name = sibling.rfilename
        path = LOCAL_DIR / name
        if not path.is_file():
            missing.append(name)
            continue
        found += 1

        expected_size = lfs_field(sibling.lfs, "size") or sibling.size
        if expected_size is not None and path.stat().st_size != expected_size:
            size_mismatches.append(name)
            continue  # A wrong size means the hash will not match either.

        expected_sha = lfs_field(sibling.lfs, "sha256")
        if expected_sha and sha256_of(path) != expected_sha:
            hash_mismatches.append(name)

    # Disk usage and extension counts over local files, excluding the hub's .cache folder.
    local_files = [
        p for p in LOCAL_DIR.rglob("*")
        if p.is_file() and ".cache" not in p.relative_to(LOCAL_DIR).parts
    ]
    total_bytes = sum(p.stat().st_size for p in local_files)
    by_extension = Counter(p.suffix.lower() or "(none)" for p in local_files)

    print()
    print("Summary")
    print(f"  Files expected:   {len(expected)}")
    print(f"  Files found:      {found}")
    print(f"  Missing:          {len(missing)}")
    print(f"  Size mismatches:  {len(size_mismatches)}")
    print(f"  Hash mismatches:  {len(hash_mismatches)}")
    print(f"  Total on disk:    {total_bytes:,} bytes ({total_bytes / 1024**3:.2f} GiB)")
    print("  Files by extension:")
    for ext, count in sorted(by_extension.items(), key=lambda kv: (-kv[1], kv[0])):
        print(f"    {ext:<10} {count}")

    for label, names in (
        ("Missing files", missing),
        ("Size mismatches", size_mismatches),
        ("Hash mismatches", hash_mismatches),
    ):
        if names:
            print(f"\n{label}:")
            for name in sorted(names):
                print(f"  {name}")

    return not (missing or size_mismatches or hash_mismatches)


def main() -> int:
    token = load_token()
    LOCAL_DIR.mkdir(parents=True, exist_ok=True)
    download(token)
    ok = verify(token)
    print("\nVerification passed." if ok else "\nVerification FAILED.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
