"""Leakage checks on the training split, using the participant-level folds.

Test 1: do transcription-format markers predict impairment? (manual transcripts only)
Test 2: among healthy controls, does cleaned text still predict transcript style?

With --text whisper or crisperwhisper only test 2 runs, on that condition's text and
speech_* features; the transcript style always comes from the manual transcript's format.

Usage (from the repo root):
    python src/leakage_check.py
    python src/leakage_check.py --text whisper
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import transcripts

ROOT = Path(__file__).resolve().parent.parent
INGEST_PATH = ROOT / "cache" / "ingest.csv"
FOLDS_PATH = ROOT / "cache" / "folds.csv"
RESULTS_DIR = ROOT / "results"
OUT_PATH = RESULTS_DIR / "A2_leakage_check.csv"

INGEST_COLUMNS = ["participant_id", "task", "transcript_path", "label_binary", "split"]
TASKS = ["SFT", "PFT", "CTD"]
N_FOLDS = 5
SHUFFLE_SEED = 0
HEALTHY = 0
EXPECTED_PARTICIPANTS = 320
EXPECTED_ROWS = 960
FORBIDDEN = {"label_binary", "diagnosis", "label_3class", "split", "age", "gender", "mmse"}
PUNCTUATION = {
    "curly_apostrophe": "’‘",
    "straight_apostrophe": "'",
    "comma": ",",
    "full_stop": ".",
    "semicolon": ";",
    "question_mark": "?",
    "hyphen": "-",
}


def load_data(condition: str) -> pd.DataFrame:
    """Training transcripts with fold, label, the condition's speech_* features and model text, and raw text.

    raw is always the manual transcript.
    """
    ingest = pd.read_csv(INGEST_PATH, usecols=INGEST_COLUMNS)
    folds = pd.read_csv(FOLDS_PATH, usecols=["participant_id", "fold"])
    features = pd.read_csv(ROOT / "cache" / f"features_{condition}.csv")
    speech_cols = [c for c in features.columns if c.startswith("speech_")]
    features = features[["participant_id", "task", *speech_cols]]

    data = ingest.merge(folds, on="participant_id", how="inner", validate="m:1")
    data = data.merge(features, on=["participant_id", "task"], how="left", validate="1:1")

    is_train = ingest["split"].astype(str).str.strip().str.lower() == "train"
    test_ids = set(ingest.loc[~is_train, "participant_id"])
    assert data["participant_id"].nunique() == EXPECTED_PARTICIPANTS, \
        f"{data['participant_id'].nunique()} participants, expected {EXPECTED_PARTICIPANTS}"
    assert len(data) == EXPECTED_ROWS, f"{len(data)} rows, expected {EXPECTED_ROWS}"
    assert not set(data["participant_id"]) & test_ids, "test participant in folds"
    assert (data.groupby("participant_id")["fold"].nunique() == 1).all(), "participant in several folds"
    assert not data[speech_cols].isna().any().any(), "missing speech_* features"
    assert set(data["label_binary"].unique()) == {0, 1}, \
        f"label_binary is not binary: {sorted(data['label_binary'].unique())}"

    data["raw"] = [transcripts.read_transcript(ROOT / p) for p in data["transcript_path"]]
    texts = transcripts.condition_texts(ingest, condition)
    data["model_text"] = (data["participant_id"] + "__" + data["task"]).map(texts)
    return data.reset_index(drop=True)


def punctuation_features(raw: str) -> dict[str, float]:
    n = len(raw)
    return {
        f"format_{name}_per_100c": 100 * sum(raw.count(c) for c in chars) / n if n else 0.0
        for name, chars in PUNCTUATION.items()
    }


def check_features(features: pd.DataFrame | pd.Series) -> None:
    names = features.columns if isinstance(features, pd.DataFrame) else [features.name]
    leaked = FORBIDDEN & set(names)
    assert not leaked, f"forbidden columns in features: {sorted(leaked)}"


def make_model(text: bool) -> Pipeline:
    if text:
        return Pipeline([("tfidf", TfidfVectorizer()), ("clf", LogisticRegression(max_iter=2000))])
    return Pipeline([("scale", StandardScaler()), ("clf", LogisticRegression(max_iter=2000))])


def cv_auc(features: pd.DataFrame | pd.Series, y: np.ndarray, folds: np.ndarray) -> list[float]:
    """ROC AUC per fold; NaN for a fold where either side has a single class."""
    text = isinstance(features, pd.Series)
    X = features.to_numpy() if text else features.to_numpy(dtype=float)
    aucs = []
    for k in range(N_FOLDS):
        held_out = folds == k
        if len(np.unique(y[~held_out])) < 2 or len(np.unique(y[held_out])) < 2:
            aucs.append(np.nan)
            continue
        model = make_model(text).fit(X[~held_out], y[~held_out])
        aucs.append(roc_auc_score(y[held_out], model.predict_proba(X[held_out])[:, 1]))
    return aucs


def shuffle_by_participant(y: np.ndarray, participant_ids: np.ndarray) -> np.ndarray:
    per_participant = pd.Series(y, index=participant_ids).groupby(level=0).first()
    shuffled = pd.Series(
        np.random.default_rng(SHUFFLE_SEED).permutation(per_participant.to_numpy()),
        index=per_participant.index,
    )
    return shuffled.loc[participant_ids].to_numpy()


def evaluate(
    test: str,
    feature_set: str,
    frame: pd.DataFrame,
    features: pd.DataFrame | pd.Series,
    target: pd.Series,
) -> list[dict]:
    """Cross-validated AUC on all tasks together and on each task."""
    check_features(features)
    rows = []
    for task in ["all", *TASKS]:
        mask = np.ones(len(frame), dtype=bool) if task == "all" else (frame["task"] == task).to_numpy()
        y = target.to_numpy()[mask]
        folds = frame["fold"].to_numpy()[mask]
        aucs = pd.Series(cv_auc(features.loc[mask], y, folds))
        y_shuffled = shuffle_by_participant(y, frame["participant_id"].to_numpy()[mask])
        shuffled = pd.Series(cv_auc(features.loc[mask], y_shuffled, folds))
        rows.append({
            "test": test,
            "feature_set": feature_set,
            "task": task,
            "n_rows": int(mask.sum()),
            "auc_mean": aucs.mean(),
            "auc_std": aucs.std(),
            "n_folds_used": int(aucs.notna().sum()),
            "auc_shuffled_mean": shuffled.mean(),
        })
    return rows


def format_test(data: pd.DataFrame) -> list[dict]:
    """Test 1: format markers from raw text predict label_binary."""
    features = pd.DataFrame(
        [{**transcripts.format_features(raw), **punctuation_features(raw)} for raw in data["raw"]]
    ).astype(float)
    return evaluate("format_predicts_impairment", "format_markers", data, features, data["label_binary"])


def style_test(data: pd.DataFrame, condition: str) -> list[dict]:
    """Test 2: cleaned text of the condition predicts transcript style among healthy controls."""
    labelled = data.assign(labelled=data["raw"].map(transcripts.has_labels))
    style = labelled.groupby("participant_id")["labelled"].any().astype(int)
    hc = data[data["label_binary"] == HEALTHY].reset_index(drop=True)
    target = hc["participant_id"].map(style)

    speech_cols = [c for c in hc.columns if c.startswith("speech_")]
    return [
        *evaluate("clean_predicts_style_hc", f"speech_{condition}", hc, hc[speech_cols], target),
        *evaluate("clean_predicts_style_hc", "tfidf_model_text", hc, hc["model_text"], target),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--text", choices=transcripts.CONDITIONS, default="manual",
                        help="transcript condition of the text and speech_* features in the style test")
    args = parser.parse_args()

    data = load_data(args.text)
    if args.text == "manual":
        rows, out_path = [*format_test(data), *style_test(data, args.text)], OUT_PATH
    else:
        rows, out_path = style_test(data, args.text), RESULTS_DIR / f"A3_leakage_style_{args.text}.csv"
    results = pd.DataFrame(rows).round(3)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(out_path, index=False)
    print(results.to_string(index=False))
    print(f"\nSaved {out_path.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()
