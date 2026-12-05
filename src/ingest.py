"""Build the PROCESS-2 ingest table and run integrity checks.

Reads data/raw/meta-info.csv and the per-participant folders in data/raw/,
writes one row per participant and task to cache/ingest.csv, and exits with a
non-zero code if any check fails. File contents are never printed.

Usage (from the repo root):
    python src/ingest.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
META_PATH = RAW_DIR / "meta-info.csv"
OUT_PATH = ROOT / "cache" / "ingest.csv"

TASKS = ("SFT", "PFT", "CTD")
EXTENSIONS = (".wav", ".txt")
EXPECTED_ROWS = 1200
SPLITS = ("train", "test")
LABEL_BINARY = {"hc": 0, "mci": 1, "dementia": 1}
LABEL_3CLASS = {"hc": 0, "mci": 1, "dementia": 2}


def expected_files(pid: str) -> set[str]:
    return {f"{pid}__{task}{ext}" for task in TASKS for ext in EXTENSIONS}


def rel(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def section(title: str) -> None:
    print(f"\n=== {title} ===")


class Checks:
    def __init__(self) -> None:
        self.failed: list[str] = []

    def report(self, name: str, ok: bool, detail: str = "") -> None:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f": {detail}" if detail else ""))
        if not ok:
            self.failed.append(name)


def print_names(label: str, names, limit: int = 50) -> None:
    names = sorted(names)
    if not names:
        return
    print(f"  {label} ({len(names)}):")
    for name in names[:limit]:
        print(f"    {name}")
    if len(names) > limit:
        print(f"    ... and {len(names) - limit} more")


def load_metadata() -> pd.DataFrame:
    if not META_PATH.is_file():
        sys.exit(f"Metadata not found: {rel(META_PATH)}. Run src/download_data.py first.")
    meta = pd.read_csv(META_PATH)
    meta.columns = meta.columns.str.strip()
    required = {"IDs", "diagnosis", "age", "gender", "MMSE", "Split"}
    if missing := required - set(meta.columns):
        sys.exit(f"meta-info.csv is missing columns: {sorted(missing)}")
    meta["IDs"] = meta["IDs"].astype(str).str.strip()
    meta["diagnosis_norm"] = meta["diagnosis"].astype(str).str.strip().str.lower()
    meta["split_norm"] = meta["Split"].astype(str).str.strip().str.lower()
    return meta


def check_folders(meta: pd.DataFrame, checks: Checks) -> None:
    """Step 1: inventory every participant folder before building anything."""
    section("File inventory")
    folders = {p.name: p for p in RAW_DIR.iterdir() if p.is_dir() and not p.name.startswith(".")}
    meta_ids = set(meta["IDs"])

    missing_files: dict[str, list[str]] = {}
    extra_files: list[str] = []
    for pid in sorted(meta_ids & folders.keys()):
        present = {f.name for f in folders[pid].iterdir() if f.is_file()}
        expected = expected_files(pid)
        if absent := expected - present:
            missing_files[pid] = sorted(absent)
        extra_files.extend(f"{pid}/{name}" for name in present - expected)

    no_meta = sorted(folders.keys() - meta_ids)
    no_folder = sorted(meta_ids - folders.keys())

    print(f"  Folders found: {len(folders)}; metadata rows: {len(meta)}")
    print_names("Participants with missing files",
                [f"{pid}: {', '.join(files)}" for pid, files in missing_files.items()])
    print_names("Unexpected extra files", extra_files)
    print_names("Folders without a metadata row", no_meta)
    print_names("Metadata rows without a folder", no_folder)

    checks.report("All expected files present", not missing_files,
                  f"{len(missing_files)} participants with missing files")
    checks.report("No unexpected extra files", not extra_files, f"{len(extra_files)} extra")
    checks.report("Every folder has a metadata row", not no_meta, f"{len(no_meta)} without")
    checks.report("Every metadata row has a folder", not no_folder, f"{len(no_folder)} without")


def build_table(meta: pd.DataFrame) -> pd.DataFrame:
    """Step 2: one row per participant and task."""
    rows = []
    for rec in meta.itertuples(index=False):
        for task in TASKS:
            stem = RAW_DIR / rec.IDs / f"{rec.IDs}__{task}"
            rows.append({
                "participant_id": rec.IDs,
                "task": task,
                "audio_path": rel(stem.with_suffix(".wav")),
                "transcript_path": rel(stem.with_suffix(".txt")),
                "diagnosis": rec.diagnosis,
                "label_binary": LABEL_BINARY.get(rec.diagnosis_norm),
                "label_3class": LABEL_3CLASS.get(rec.diagnosis_norm),
                "split": rec.split_norm if rec.split_norm in SPLITS else None,
                "age": rec.age,
                "gender": rec.gender,
                "mmse": rec.MMSE,
            })
    table = pd.DataFrame(rows)
    for col in ("label_binary", "label_3class"):
        table[col] = table[col].astype("Int64")
    return table


def transcript_stats(path: Path) -> dict:
    stats = {"transcript_bytes": None, "transcript_chars": None,
             "transcript_words": None, "transcript_decode_error": False}
    if not path.is_file():
        return stats
    stats["transcript_bytes"] = path.stat().st_size
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        stats["transcript_decode_error"] = True
        return stats
    stats["transcript_chars"] = len(text)
    stats["transcript_words"] = len(text.split())
    return stats


def audio_stats(path: Path) -> dict:
    stats = {"duration_s": None, "sample_rate": None, "channels": None, "audio_error": False}
    if not path.is_file():
        stats["audio_error"] = True
        return stats
    try:
        info = sf.info(str(path))
    except Exception:  # soundfile raises several error types for unreadable files
        stats["audio_error"] = True
        return stats
    stats.update(duration_s=info.duration, sample_rate=info.samplerate, channels=info.channels)
    return stats


def add_file_stats(table: pd.DataFrame) -> pd.DataFrame:
    """Step 3: per-file metadata, computed without printing any content."""
    section("Reading file metadata")
    stats = []
    for i, row in enumerate(table.itertuples(index=False), start=1):
        stats.append({**transcript_stats(ROOT / row.transcript_path),
                      **audio_stats(ROOT / row.audio_path)})
        if i % 300 == 0 or i == len(table):
            print(f"  {i}/{len(table)} rows processed")
    out = pd.concat([table, pd.DataFrame(stats)], axis=1)
    for col in ("transcript_bytes", "transcript_chars", "transcript_words", "sample_rate", "channels"):
        out[col] = out[col].astype("Int64")
    return out


def run_checks(meta: pd.DataFrame, table: pd.DataFrame, checks: Checks) -> None:
    """Step 4: integrity checks."""
    section("Integrity checks")

    bad_split = meta.loc[~meta["split_norm"].isin(SPLITS), "IDs"]
    dup_ids = meta.loc[meta["IDs"].duplicated(keep=False), "IDs"].unique()
    checks.report("Every ID in exactly one split", bad_split.empty and len(dup_ids) == 0,
                  f"{len(bad_split)} with invalid split, {len(dup_ids)} duplicated IDs")
    print_names("IDs with invalid split", bad_split.unique())
    print_names("Duplicated IDs", dup_ids)

    splits_per_id = meta.groupby("IDs")["split_norm"].nunique()
    both = splits_per_id[splits_per_id > 1].index
    checks.report("No participant in both splits", len(both) == 0, f"{len(both)} in both")
    print_names("Participants in both splits", both)

    bad_dx = meta.loc[~meta["diagnosis_norm"].isin(LABEL_3CLASS), "diagnosis"]
    checks.report("All diagnoses recognised (HC, MCI, Dementia)", bad_dx.empty,
                  f"{len(bad_dx)} unrecognised; values: {sorted(bad_dx.astype(str).unique())}"
                  if not bad_dx.empty else "")

    tasks_per_id = table.groupby("participant_id")["task"].nunique()
    wrong_tasks = tasks_per_id[tasks_per_id != len(TASKS)]
    checks.report("3 tasks per participant", wrong_tasks.empty,
                  f"{len(wrong_tasks)} participants without exactly 3 tasks")

    checks.report(f"Row count is {EXPECTED_ROWS:,}", len(table) == EXPECTED_ROWS,
                  f"{len(table):,} rows")

    decode_errors = table.loc[table["transcript_decode_error"], "transcript_path"]
    checks.report("All transcripts decode as UTF-8", decode_errors.empty,
                  f"{len(decode_errors)} failed")
    print_names("Transcripts that failed to decode", decode_errors)

    empty = table.loc[table["transcript_words"].eq(0).fillna(False), "transcript_path"]
    checks.report("No empty transcripts (0 words)", empty.empty, f"{len(empty)} empty")
    print_names("Empty transcripts", empty)

    bad_audio = table.loc[table["audio_error"] | table["duration_s"].le(0).fillna(False), "audio_path"]
    checks.report("No unreadable or zero-length audio", bad_audio.empty, f"{len(bad_audio)} bad")
    print_names("Unreadable or zero-length audio", bad_audio)

    # Informational: mixed values are not a failure, but worth knowing before resampling.
    for col, label in (("sample_rate", "Sample rates"), ("channels", "Channel counts")):
        counts = table[col].value_counts(dropna=False).sort_index()
        print(f"[INFO] {label}: " + ", ".join(f"{k}: {v}" for k, v in counts.items()))


def print_summaries(table: pd.DataFrame) -> None:
    """Step 5: aggregate summaries only."""
    section("Rows per split and task")
    print(pd.crosstab(table["split"].fillna("(invalid)"), table["task"], margins=True).to_string())

    section("Label counts per split (participants)")
    per_participant = table.drop_duplicates("participant_id")
    split_col = per_participant["split"].fillna("(invalid)")
    print(pd.crosstab(per_participant["diagnosis"], split_col, margins=True).to_string())
    print()
    print(pd.crosstab(per_participant["label_binary"].astype("string").fillna("(none)"),
                      split_col, margins=True).rename_axis("label_binary").to_string())

    section("Audio duration per task (seconds)")
    dur = table.groupby("task")["duration_s"].agg(["min", "median", "max", "sum"])
    dur["total_hours"] = dur.pop("sum") / 3600
    print(dur.reindex(TASKS).round(2).to_string())
    print(f"  Total: {table['duration_s'].sum() / 3600:.2f} hours")

    section("Transcript word counts per task")
    words = table.groupby("task")["transcript_words"].agg(["min", "median", "max"])
    print(words.reindex(TASKS).to_string())


def main() -> int:
    if not RAW_DIR.is_dir():
        sys.exit(f"{rel(RAW_DIR)} not found. Run src/download_data.py first.")

    checks = Checks()
    meta = load_metadata()
    check_folders(meta, checks)
    table = add_file_stats(build_table(meta))
    run_checks(meta, table, checks)
    print_summaries(table)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT_PATH, index=False)
    section("Done")
    print(f"  Saved {len(table):,} rows to {rel(OUT_PATH)}")

    if checks.failed:
        print(f"\n{len(checks.failed)} check(s) failed: " + "; ".join(checks.failed))
        return 1
    print("\nAll checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
