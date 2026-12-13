"""Manual check of 50 Whisper transcripts (protocol item 11): checking sheet and summary.

Without options, picks 50 training recordings (no test recordings) from cache/ingest.csv with
random_state 42, stratified by task and diagnosis as evenly as the counts allow: 5 per task and
diagnosis cell, plus one more in 5 cells chosen so that tasks and diagnoses differ by at most one
(17/17/16 each). At most one recording per participant. Writes
cache/manual_check/A4_manual_check_sheet.csv (git-ignored) with absolute paths to the manual
transcript and the Whisper JSON, the recording's Whisper WER (same normalisation and alignment
as src/wer.py) and two empty columns to fill in by hand:
    fillers_kept          1 if Whisper kept the fillers the manual transcript has, 0 if not,
                          empty if the manual transcript has none
    content_words_wrong   count of content words Whisper got wrong
Both files of each recording are also copied, under their original names, to
cache/manual_check/pairs/; file_name is their shared name without extension. Items are numbered
1 to 50 in a shuffled order, so neighbouring items do not share a task or diagnosis. An existing
sheet or a non-empty pairs folder is never overwritten.

--summarise reads the filled sheet and writes results/A4_manual_check_summary.csv: counts and
shares per task and diagnosis, without participant IDs.

Nothing is printed per recording.

Usage (from the repo root):
    python src/manual_check.py
    python src/manual_check.py --summarise
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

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
PAIRS_DIR = SHEET_PATH.parent / "pairs"
SUMMARY_PATH = RESULTS_DIR / "A4_manual_check_summary.csv"
WHISPER_DIR = transcripts.ASR_DIRS["whisper"]
FILLER_COLUMN = "fillers_kept"
COUNT_COLUMN = "content_words_wrong"
FILL_COLUMNS = [FILLER_COLUMN, COUNT_COLUMN]
SHEET_COLUMNS = ["item", "file_name", "participant_id", "task", "diagnosis", "style", "manual_transcript_path",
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


def whisper_path(row: pd.Series) -> Path:
    path = WHISPER_DIR / f"{row['participant_id']}__{row['task']}.json"
    assert path.exists(), f"Whisper JSON missing for item {row.name + 1}"
    return path


def manual_has_fillers(transcript_path: str) -> bool:
    """Whether the cleaned manual transcript has at least one filler (um, uh, er, erm, hm, mm)."""
    return "um" in transcripts.model_text(transcripts.read_transcript(ROOT / transcript_path)).split()


def make_sheet() -> None:
    if SHEET_PATH.exists():
        raise SystemExit(f"{SHEET_PATH.relative_to(ROOT).as_posix()} exists; not overwritten (it may be filled in)")
    if PAIRS_DIR.exists() and any(PAIRS_DIR.iterdir()):
        raise SystemExit(f"{PAIRS_DIR.relative_to(ROOT).as_posix()} is not empty; not overwritten")
    picked = pick(training_rows())
    manual = [ROOT / p for p in picked["transcript_path"]]
    whisper = [whisper_path(r) for _, r in picked.iterrows()]
    names = [m.stem for m in manual]
    assert names == [w.stem for w in whisper], "manual transcript and Whisper JSON names differ"
    assert len(set(names)) == N_ITEMS, "file names are not unique"
    sheet = pd.DataFrame({
        "item": range(1, N_ITEMS + 1),
        "file_name": names,
        "participant_id": picked["participant_id"],
        "task": picked["task"],
        "diagnosis": picked["diagnosis"],
        "style": picked["style"],
        "manual_transcript_path": [str(m.resolve()) for m in manual],
        "whisper_json_path": [str(w.resolve()) for w in whisper],
        "whisper_wer": [round(recording_wer(r), 4) for _, r in picked.iterrows()],
        **dict.fromkeys(FILL_COLUMNS, ""),
    })[SHEET_COLUMNS]
    assert all(p.startswith(str((ROOT / "data" / "raw").resolve())) for p in sheet["manual_transcript_path"])

    PAIRS_DIR.mkdir(parents=True, exist_ok=True)
    for source in [*manual, *whisper]:
        shutil.copy2(source, PAIRS_DIR / source.name)
    copied = sorted(f.name for f in PAIRS_DIR.iterdir())
    assert copied == sorted([*(m.name for m in manual), *(w.name for w in whisper)]), "pairs folder incomplete"
    sheet.to_csv(SHEET_PATH, index=False)

    with_fillers = sum(manual_has_fillers(p) for p in picked["transcript_path"])
    print(f"Saved {SHEET_PATH.resolve()}: {len(sheet)} training recordings, "
          f"{sheet['participant_id'].nunique()} participants, 0 test recordings")
    print(f"Copied {len(copied)} files to {PAIRS_DIR.resolve()}")
    print(f"Manual transcripts with at least one filler (fillers_kept to fill): {with_fillers} of {len(sheet)}")
    print("\nRecordings per task and diagnosis:")
    counts = pd.crosstab(sheet["task"], sheet["diagnosis"], margins=True, margins_name="total")
    print(counts.reindex(index=[*TASKS, "total"], columns=[*DIAGNOSES, "total"]).to_string())
    print("\nRecordings per transcript style:", sheet["style"].value_counts().to_dict())


def read_filled() -> pd.DataFrame:
    """The filled sheet; asserts every entry is valid and every item is from the training split.

    fillers_kept must be 0 or 1, or empty when the manual transcript has no filler;
    content_words_wrong must be a count. Items where fillers_kept is empty although the cleaned
    manual transcript has a filler (or filled although it has none) are counted, not rejected.
    """
    assert SHEET_PATH.exists(), f"{SHEET_PATH.relative_to(ROOT).as_posix()} not found; create it first"
    sheet = pd.read_csv(SHEET_PATH)
    assert sheet.columns.tolist() == SHEET_COLUMNS, "sheet columns changed"
    assert sorted(sheet["item"]) == list(range(1, N_ITEMS + 1)), "items are not 1 to 50"
    train = training_rows()
    assert set(sheet["participant_id"]) <= set(train["participant_id"]), \
        "sheet holds a recording outside the training split"
    fillers = pd.to_numeric(sheet[FILLER_COLUMN], errors="coerce")
    counts = pd.to_numeric(sheet[COUNT_COLUMN], errors="coerce")
    bad_fillers = sheet[FILLER_COLUMN].notna() & ~fillers.isin([0, 1])
    bad_counts = ~((counts >= 0) & (counts == counts.round()))
    problems = [f"item {i}: {FILLER_COLUMN} must be 0, 1 or empty" for i in sheet.loc[bad_fillers, "item"]]
    problems += [f"item {i}: {COUNT_COLUMN} must be a count" for i in sheet.loc[bad_counts, "item"]]
    if problems:
        raise SystemExit(f"{len(problems)} empty or invalid entries:\n" + "\n".join(problems))
    sheet[FILLER_COLUMN], sheet[COUNT_COLUMN] = fillers, counts
    paths = train.set_index(train["participant_id"] + "__" + train["task"])["transcript_path"]
    has_fillers = sheet.apply(lambda r: manual_has_fillers(paths[f"{r['participant_id']}__{r['task']}"]), axis=1)
    disagree = int((has_fillers != sheet[FILLER_COLUMN].notna()).sum())
    print(f"Items where {FILLER_COLUMN} is empty but the cleaned manual transcript has a filler, or the "
          f"reverse: {disagree}")
    return sheet


def summarise() -> None:
    sheet = read_filled()
    groups = [("all", "all", sheet)]
    groups += [("task", t, sheet[sheet["task"] == t]) for t in TASKS]
    groups += [("diagnosis", d, sheet[sheet["diagnosis"] == d]) for d in DIAGNOSES]
    rows = []
    for group_type, group, frame in groups:
        rated = frame[FILLER_COLUMN].dropna()
        rows.append({
            "group_type": group_type, "group": group, "n_recordings": len(frame),
            "whisper_wer_median": frame["whisper_wer"].median(),
            "n_manual_with_fillers": len(rated),
            f"{FILLER_COLUMN}_n": int(rated.sum()),
            f"{FILLER_COLUMN}_share": rated.mean() if len(rated) else None,
            f"{COUNT_COLUMN}_total": int(frame[COUNT_COLUMN].sum()),
            f"{COUNT_COLUMN}_mean": frame[COUNT_COLUMN].mean(),
            f"{COUNT_COLUMN}_any_share": (frame[COUNT_COLUMN] > 0).mean(),
        })
    summary = pd.DataFrame(rows).round(4)
    summary.to_csv(SUMMARY_PATH, index=False)
    print(summary.to_string(index=False))
    print(f"\nSaved {SUMMARY_PATH.relative_to(ROOT).as_posix()} (aggregate only, no participant IDs)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--summarise", action="store_true",
                        help="summarise the filled sheet into results/A4_manual_check_summary.csv")
    args = parser.parse_args()
    summarise() if args.summarise else make_sheet()


if __name__ == "__main__":
    main()
