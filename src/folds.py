"""Assign training participants to 5 stratified cross-validation folds.

Strata combine diagnosis and transcript style (labelled or unlabelled), one per
participant. Test participants never receive a fold.

Usage (from the repo root):
    python src/folds.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedKFold

import transcripts

ROOT = Path(__file__).resolve().parent.parent
INGEST_PATH = ROOT / "cache" / "ingest.csv"
OUT_PATH = ROOT / "cache" / "folds.csv"
INPUT_COLUMNS = ["participant_id", "task", "transcript_path", "diagnosis", "split"]
N_FOLDS = 5
SEED = 42
EXPECTED_TRAIN_PARTICIPANTS = 320


def train_split_value(ingest: pd.DataFrame) -> str:
    """The spelling of the training split as found in the file."""
    values = ingest["split"].dropna().unique()
    assert len(values) == 2, f"expected 2 split values, found {sorted(map(str, values))}"
    train = [v for v in values if str(v).strip().lower() == "train"]
    assert len(train) == 1, f"no unique train split among {sorted(map(str, values))}"
    return train[0]


def participant_strata(train: pd.DataFrame) -> pd.DataFrame:
    """One row per participant with diagnosis, style and stratum."""
    rows = train.assign(labelled=[
        transcripts.has_labels(transcripts.read_transcript(ROOT / p))
        for p in train["transcript_path"]
    ])
    participants = rows.groupby("participant_id").agg(
        diagnosis=("diagnosis", "first"),
        n_diagnoses=("diagnosis", "nunique"),
        labelled=("labelled", "any"),
    )
    assert (participants["n_diagnoses"] == 1).all(), "participant with more than one diagnosis"
    participants["style"] = participants["labelled"].map({True: "labelled", False: "unlabelled"})
    participants["stratum"] = participants["diagnosis"].astype(str) + "_" + participants["style"]
    return participants.drop(columns=["n_diagnoses", "labelled"]).sort_index()


def assign_folds(participants: pd.DataFrame) -> pd.Series:
    folds = pd.Series(-1, index=participants.index, name="fold")
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    for fold, (_, test_idx) in enumerate(skf.split(participants, participants["stratum"])):
        folds.iloc[test_idx] = fold
    return folds


def main() -> None:
    ingest = pd.read_csv(INGEST_PATH, usecols=INPUT_COLUMNS)
    train_value = train_split_value(ingest)
    train = ingest[ingest["split"] == train_value]
    test_ids = set(ingest.loc[ingest["split"] != train_value, "participant_id"])
    assert train["participant_id"].nunique() == EXPECTED_TRAIN_PARTICIPANTS, \
        f"{train['participant_id'].nunique()} train participants, expected {EXPECTED_TRAIN_PARTICIPANTS}"

    participants = participant_strata(train)
    participants["fold"] = assign_folds(participants)
    folds = participants["fold"].reset_index()

    assert len(folds) == EXPECTED_TRAIN_PARTICIPANTS, f"{len(folds)} rows"
    assert folds["participant_id"].is_unique, "duplicate participant_id"
    assert not set(folds["participant_id"]) & test_ids, "test participant received a fold"
    assert set(folds["fold"]) == set(range(N_FOLDS)), f"folds found: {sorted(folds['fold'].unique())}"

    folds.to_csv(OUT_PATH, index=False)
    print(f"Saved {OUT_PATH.relative_to(ROOT).as_posix()}: {len(folds)} participants\n")
    print("Participants per fold by stratum:")
    print(pd.crosstab(participants["fold"], participants["stratum"], margins=True).to_string())
    print("\nParticipants per fold by diagnosis:")
    print(pd.crosstab(participants["fold"], participants["diagnosis"], margins=True).to_string())


if __name__ == "__main__":
    main()
