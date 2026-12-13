"""Manual check of 50 Whisper transcripts (protocol item 11): checking sheet and summary.

Without options, picks 50 training recordings (no test recordings) from cache/ingest.csv with
random_state 42, stratified by task and diagnosis as evenly as the counts allow: 5 per task and
diagnosis cell, plus one more in 5 cells chosen so that tasks and diagnoses differ by at most one
(17/17/16 each). At most one recording per participant. Writes
cache/manual_check/A4_manual_check_sheet.csv (git-ignored) with absolute paths to the manual
transcript and the Whisper JSON, the recording's Whisper WER (same normalisation and alignment
as src/wer.py) and empty columns to fill in by hand. Items are numbered 1 to 50 in a shuffled
order, so neighbouring items do not share a task or diagnosis. An existing sheet is never
overwritten.

--summarise reads the filled sheet and writes results/A4_manual_check_summary.csv: counts and
shares per task and diagnosis, without participant IDs and without the notes.

Nothing is printed per recording.

Usage (from the repo root):
    python src/manual_check.py
    python src/manual_check.py --summarise
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

import transcripts
import wer
from evaluation import INGEST_PATH, RESULTS_DIR, ROOT, TASKS, transcript_styles

SEED = 42
N_ITEMS = 50
DIAGNOSES = ["HC", "MCI", "Dementia"]
# Cells that get a sixth recording: two per task and at most two per diagnosis.
EXTRA_CELLS = [("SFT", "HC"), ("PFT", "MCI"), ("CTD", "Dementia"), ("SFT", "MCI"), ("PFT", "Dementia")]
SHEET_PATH = ROOT / "cache" / "manual_check" / "A4_manual_check_sheet.csv"
SUMMARY_PATH = RESULTS_DIR / "A4_manual_check_summary.csv"
WHISPER_DIR = transcripts.ASR_DIRS["whisper"]
BINARY_COLUMNS = ["fillers_dropped", "repetitions_dropped", "helper_words_included", "hallucinated_text"]
COUNT_COLUMN = "content_words_wrong"
FILL_COLUMNS = ["fillers_dropped", "repetitions_dropped", "content_words_wrong", "helper_words_included",
                "hallucinated_text", "notes"]
SHEET_COLUMNS = ["item", "participant_id", "task", "diagnosis", "style", "manual_transcript_path",
                 "whisper_json_path", "whisper_wer", *FILL_COLUMNS]


def cell_sizes() -> dict[tuple[str, str], int]:
    base, extra = divmod(N_ITEMS, len(TASKS) * len(DIAGNOSES))
    assert extra == len(EXTRA_CELLS), "extra cells do not add up to 50"
    return {(t, d): base + ((t, d) in EXTRA_CELLS) for t in TASKS for d in DIAGNOSES}


def training_rows() -> pd.DataFrame:
    """Training rows of cache/ingest.csv, with the participant's transcript style."""
    ingest = pd.read_csv(INGEST_PATH, usecols=["participant_id", "task", "transcript_path", "diagnosis", "split"])
    split = ingest["split"].astype(str).str.strip().str.lower()
    assert set(split) == {"train", "test"}, f"split values: {sorted(set(split))}"
    test_ids = set(ingest.loc[split == "test", "participant_id"])
    train = ingest[split == "train"].reset_index(drop=True)
    assert not set(train["participant_id"]) & test_ids, "participant in both splits"
    assert set(train["diagnosis"]) == set(DIAGNOSES), f"diagnosis values: {sorted(set(train['diagnosis']))}"
    train["style"] = transcript_styles(train)
    return train


def pick(train: pd.DataFrame) -> pd.DataFrame:
    """Seeded sample per task and diagnosis cell, never two recordings of one participant."""
    rng = np.random.default_rng(SEED)
    chosen, used = [], set()
    for (task, diagnosis), n in cell_sizes().items():
        cell = train[(train["task"] == task) & (train["diagnosis"] == diagnosis)
                     & ~train["participant_id"].isin(used)].sort_values("participant_id")
        assert len(cell) >= n, f"{task} {diagnosis}: {len(cell)} recordings available, {n} needed"
        rows = cell.iloc[np.sort(rng.choice(len(cell), size=n, replace=False))]
        used.update(rows["participant_id"])
        chosen.append(rows)
    picked = pd.concat(chosen).sample(frac=1, random_state=SEED).reset_index(drop=True)
    assert len(picked) == N_ITEMS and picked["participant_id"].is_unique
    return picked


def recording_wer(row: pd.Series) -> float:
    """(S + D + I) / reference words of one recording, both sides normalised with model_text."""
    ref = transcripts.model_text(transcripts.read_transcript(ROOT / row["transcript_path"])).split()
    data = json.loads(whisper_path(row).read_text(encoding="utf-8"))
    hyp = transcripts.model_text(data["text"]).split()
    if not ref:
        return float("nan")
    return sum(wer.align_counts(ref, hyp)) / len(ref)


def whisper_path(row: pd.Series):
    path = WHISPER_DIR / f"{row['participant_id']}__{row['task']}.json"
    assert path.exists(), f"Whisper JSON missing for item {row.name + 1}"
    return path


def make_sheet() -> None:
    if SHEET_PATH.exists():
        raise SystemExit(f"{SHEET_PATH.relative_to(ROOT).as_posix()} exists; not overwritten (it may be filled in)")
    picked = pick(training_rows())
    sheet = pd.DataFrame({
        "item": range(1, N_ITEMS + 1),
        "participant_id": picked["participant_id"],
        "task": picked["task"],
        "diagnosis": picked["diagnosis"],
        "style": picked["style"],
        "manual_transcript_path": [str((ROOT / p).resolve()) for p in picked["transcript_path"]],
        "whisper_json_path": [str(whisper_path(r).resolve()) for _, r in picked.iterrows()],
        "whisper_wer": [round(recording_wer(r), 4) for _, r in picked.iterrows()],
        **dict.fromkeys(FILL_COLUMNS, ""),
    })[SHEET_COLUMNS]
    assert all(p.startswith(str((ROOT / "data" / "raw").resolve())) for p in sheet["manual_transcript_path"])
    SHEET_PATH.parent.mkdir(parents=True, exist_ok=True)
    sheet.to_csv(SHEET_PATH, index=False)
    print(f"Saved {SHEET_PATH.resolve()}: {len(sheet)} training recordings, "
          f"{sheet['participant_id'].nunique()} participants, 0 test recordings")
    print("\nRecordings per task and diagnosis:")
    counts = pd.crosstab(sheet["task"], sheet["diagnosis"], margins=True, margins_name="total")
    print(counts.reindex(index=[*TASKS, "total"], columns=[*DIAGNOSES, "total"]).to_string())
    print("\nRecordings per transcript style:", sheet["style"].value_counts().to_dict())


def read_filled() -> pd.DataFrame:
    """The filled sheet; asserts every item is complete, valid and from the training split."""
    assert SHEET_PATH.exists(), f"{SHEET_PATH.relative_to(ROOT).as_posix()} not found; create it first"
    sheet = pd.read_csv(SHEET_PATH, dtype={"notes": str})
    assert sheet.columns.tolist() == SHEET_COLUMNS, "sheet columns changed"
    assert sorted(sheet["item"]) == list(range(1, N_ITEMS + 1)), "items are not 1 to 50"
    train_ids = set(training_rows()["participant_id"])
    assert set(sheet["participant_id"]) <= train_ids, "sheet holds a recording outside the training split"
    problems = []
    for col in [*BINARY_COLUMNS, COUNT_COLUMN]:
        values = pd.to_numeric(sheet[col], errors="coerce")
        valid = values.isin([0, 1]) if col in BINARY_COLUMNS else (values >= 0) & (values == values.round())
        problems += [f"item {i}: {col}" for i in sheet.loc[~valid, "item"]]
        sheet[col] = values
    if problems:
        raise SystemExit(f"{len(problems)} empty or invalid entries (binary columns 0/1, {COUNT_COLUMN} a count):\n"
                         + "\n".join(problems))
    return sheet


def summarise() -> None:
    sheet = read_filled()
    groups = [("all", "all", sheet)]
    groups += [("task", t, sheet[sheet["task"] == t]) for t in TASKS]
    groups += [("diagnosis", d, sheet[sheet["diagnosis"] == d]) for d in DIAGNOSES]
    rows = []
    for group_type, group, frame in groups:
        row = {"group_type": group_type, "group": group, "n_recordings": len(frame),
               "whisper_wer_median": frame["whisper_wer"].median()}
        for col in BINARY_COLUMNS:
            row[f"{col}_n"] = int(frame[col].sum())
            row[f"{col}_share"] = frame[col].mean()
        row[f"{COUNT_COLUMN}_total"] = int(frame[COUNT_COLUMN].sum())
        row[f"{COUNT_COLUMN}_mean"] = frame[COUNT_COLUMN].mean()
        row[f"{COUNT_COLUMN}_any_share"] = (frame[COUNT_COLUMN] > 0).mean()
        rows.append(row)
    summary = pd.DataFrame(rows).round(4)
    summary.to_csv(SUMMARY_PATH, index=False)
    print(summary.to_string(index=False))
    print(f"\nSaved {SUMMARY_PATH.relative_to(ROOT).as_posix()} (no participant IDs, notes not copied)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--summarise", action="store_true",
                        help="summarise the filled sheet into results/A4_manual_check_summary.csv")
    args = parser.parse_args()
    summarise() if args.summarise else make_sheet()


if __name__ == "__main__":
    main()
