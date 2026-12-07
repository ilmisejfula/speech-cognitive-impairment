"""System A: TF-IDF on model text plus hand-made speech_* features, Logistic Regression.

Cross-validation on the training split only, using the participant-level folds.
For each label set and task a 16-setting grid is scored by out-of-fold macro F1;
"all" averages the three tasks' out-of-fold probabilities per participant.

Usage (from the repo root):
    python src/system_a.py --time-one
    python src/system_a.py
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import wandb
from dotenv import load_dotenv
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import transcripts

ROOT = Path(__file__).resolve().parent.parent
INGEST_PATH = ROOT / "cache" / "ingest.csv"
FOLDS_PATH = ROOT / "cache" / "folds.csv"
FEATURES_PATH = ROOT / "cache" / "features_manual.csv"
RESULTS_DIR = ROOT / "results"
RUNS_DIR = ROOT / "runs"
WANDB_PROJECT = "speech-cognitive-impairment"
TEXT_MODES = {
    "clean": {"cv": "A2_system_a_cv.csv", "grid": "A2_system_a_grid.csv", "run": "all_manual"},
    "raw": {"cv": "A2_system_a_cv_raw.csv", "grid": "A2_system_a_grid_raw.csv", "run": "all_rawmanual"},
}

INGEST_COLUMNS = ["participant_id", "task", "transcript_path", "label_binary", "label_3class", "split"]
TASKS = ["SFT", "PFT", "CTD"]
LABEL_SETS = {"binary": "label_binary", "3class": "label_3class"}
EXPECTED_CLASSES = {"binary": {0, 1}, "3class": {0, 1, 2}}
STYLES = ["all", "labelled", "unlabelled"]
N_FOLDS = 5
EXPECTED_PARTICIPANTS = 320
EXPECTED_ROWS = 960
FORBIDDEN = {"label_binary", "label_3class", "diagnosis", "age", "gender", "mmse", "split"}


@dataclass(frozen=True)
class Setting:
    C: float
    ngram_range: tuple[int, int]
    min_df: int


GRID = [
    Setting(C, ngram_range, min_df)
    for C, ngram_range, min_df in product([0.01, 0.1, 1.0, 10.0], [(1, 1), (1, 2)], [1, 2])
]
TIME_ONE_SETTING = Setting(1.0, (1, 1), 1)


class RunLog:
    """Prints messages and keeps them for log.txt."""

    def __init__(self) -> None:
        self.lines: list[str] = []

    def __call__(self, message: str) -> None:
        print(message)
        self.lines.append(message)


def load_data(text_mode: str) -> tuple[pd.DataFrame, list[str]]:
    """Training transcripts with fold, labels, style, TF-IDF text and speech_* features."""
    ingest = pd.read_csv(INGEST_PATH, usecols=INGEST_COLUMNS)
    folds = pd.read_csv(FOLDS_PATH, usecols=["participant_id", "fold"])
    features = pd.read_csv(FEATURES_PATH)
    speech_cols = [c for c in features.columns if c.startswith("speech_")]
    features = features[["participant_id", "task", *speech_cols]]

    data = ingest.merge(folds, on="participant_id", how="inner", validate="m:1")
    data = data.merge(features, on=["participant_id", "task"], how="left", validate="1:1")
    data = data.reset_index(drop=True)

    is_train = ingest["split"].astype(str).str.strip().str.lower() == "train"
    test_ids = set(ingest.loc[~is_train, "participant_id"])
    assert data["participant_id"].nunique() == EXPECTED_PARTICIPANTS, \
        f"{data['participant_id'].nunique()} participants, expected {EXPECTED_PARTICIPANTS}"
    assert len(data) == EXPECTED_ROWS, f"{len(data)} rows, expected {EXPECTED_ROWS}"
    assert not set(data["participant_id"]) & test_ids, "test participant in folds"
    assert (data.groupby("participant_id")["fold"].nunique() == 1).all(), "participant in several folds"
    assert not data[speech_cols].isna().any().any(), "missing speech_* features"
    for label_set, label_col in LABEL_SETS.items():
        found = set(data[label_col].unique())
        assert found == EXPECTED_CLASSES[label_set], f"{label_col} values: {sorted(found)}"

    raw = [transcripts.read_transcript(ROOT / p) for p in data["transcript_path"]]
    data["text"] = raw if text_mode == "raw" else [transcripts.model_text(r) for r in raw]
    labelled = pd.Series([transcripts.has_labels(r) for r in raw]).groupby(data["participant_id"]).any()
    data["style"] = data["participant_id"].map(labelled).map({True: "labelled", False: "unlabelled"})
    return data, speech_cols


def task_frame(data: pd.DataFrame, task: str) -> pd.DataFrame:
    return data[data["task"] == task].sort_values("participant_id").reset_index(drop=True)


def check_features(X: pd.DataFrame) -> None:
    leaked = FORBIDDEN & set(X.columns)
    assert not leaked, f"forbidden columns in features: {sorted(leaked)}"


def make_model(setting: Setting, speech_cols: list[str]) -> Pipeline:
    features = ColumnTransformer([
        ("tfidf", TfidfVectorizer(ngram_range=setting.ngram_range, min_df=setting.min_df), "text"),
        ("speech", StandardScaler(), speech_cols),
    ])
    clf = LogisticRegression(C=setting.C, class_weight="balanced", max_iter=5000)
    return Pipeline([("features", features), ("clf", clf)])


def oof_proba(
    frame: pd.DataFrame,
    label_col: str,
    classes: np.ndarray,
    setting: Setting,
    speech_cols: list[str],
) -> np.ndarray:
    """Out-of-fold class probabilities; every model is fitted on the other four folds."""
    X = frame[["text", *speech_cols]]
    check_features(X)
    y = frame[label_col].to_numpy()
    folds = frame["fold"].to_numpy()
    proba = np.zeros((len(frame), len(classes)))
    for k in range(N_FOLDS):
        held_out = folds == k
        model = make_model(setting, speech_cols).fit(X.loc[~held_out], y[~held_out])
        columns = np.searchsorted(classes, model.classes_)
        proba[np.ix_(held_out, columns)] = model.predict_proba(X.loc[held_out])
    return proba


def macro_f1(y: np.ndarray, proba: np.ndarray, classes: np.ndarray) -> float:
    pred = classes[proba.argmax(axis=1)]
    return f1_score(y, pred, labels=np.unique(y), average="macro", zero_division=0)


def compute_metrics(y: np.ndarray, proba: np.ndarray, classes: np.ndarray) -> dict[str, float]:
    """Macro F1, ROC AUC (macro one-vs-rest for 3 classes) and per-class recall."""
    pred = classes[proba.argmax(axis=1)]
    if len(np.unique(y)) < len(classes):
        auc = np.nan
    elif len(classes) == 2:
        auc = roc_auc_score(y, proba[:, 1])
    else:
        auc = roc_auc_score(y, proba, multi_class="ovr", average="macro", labels=classes)
    recalls = recall_score(y, pred, labels=classes, average=None, zero_division=np.nan)
    return {
        "n_participants": len(y),
        "macro_f1": macro_f1(y, proba, classes),
        "auc": auc,
        **{f"recall_class_{c}": r for c, r in zip(classes, recalls)},
    }


def evaluate(
    label_set: str,
    task: str,
    setting: Setting | None,
    frame: pd.DataFrame,
    y: np.ndarray,
    proba: np.ndarray,
    classes: np.ndarray,
) -> tuple[list[dict], list[dict]]:
    """Metric rows for all participants and for each transcript style, plus per-fold scores."""
    rows, fold_rows = [], []
    folds = frame["fold"].to_numpy()
    for style in STYLES:
        mask = np.ones(len(frame), dtype=bool) if style == "all" else (frame["style"] == style).to_numpy()
        if not mask.any():
            continue
        keys = {"label_set": label_set, "task": task, "style": style}
        per_fold = []
        for k in range(N_FOLDS):
            in_fold = mask & (folds == k)
            if not in_fold.any():
                continue
            scores = compute_metrics(y[in_fold], proba[in_fold], classes)
            per_fold.append({**keys, "fold": k, "n_participants": scores["n_participants"],
                             "macro_f1": scores["macro_f1"], "auc": scores["auc"]})
        fold_scores = pd.DataFrame(per_fold)
        fold_rows += per_fold
        rows.append({
            **keys,
            "C": setting.C if setting else None,
            "ngram_range": f"{setting.ngram_range[0]},{setting.ngram_range[1]}" if setting else None,
            "min_df": setting.min_df if setting else None,
            **compute_metrics(y[mask], proba[mask], classes),
            "macro_f1_fold_mean": fold_scores["macro_f1"].mean(),
            "macro_f1_fold_std": fold_scores["macro_f1"].std(),
            "auc_fold_mean": fold_scores["auc"].mean(),
            "auc_fold_std": fold_scores["auc"].std(),
        })
    return rows, fold_rows


def prediction_frame(
    label_set: str, task: str, frame: pd.DataFrame, y: np.ndarray, proba: np.ndarray, classes: np.ndarray
) -> pd.DataFrame:
    return pd.DataFrame({
        "participant_id": frame["participant_id"].to_numpy(),
        "label_set": label_set,
        "task": task,
        "y_true": y,
        **{f"proba_{c}": proba[:, i] for i, c in enumerate(classes)},
        "fold": frame["fold"].to_numpy(),
    })


def time_one(data: pd.DataFrame, speech_cols: list[str]) -> None:
    """Time one setting on SFT, binary, all five folds; writes nothing."""
    frame = task_frame(data, "SFT")
    classes = np.sort(frame["label_binary"].unique())
    start = time.perf_counter()
    proba = oof_proba(frame, "label_binary", classes, TIME_ONE_SETTING, speech_cols)
    elapsed = time.perf_counter() - start
    f1 = macro_f1(frame["label_binary"].to_numpy(), proba, classes)
    n_runs = len(GRID) * len(TASKS) * len(LABEL_SETS)
    print(f"One setting (SFT, binary, {N_FOLDS} folds): {elapsed:.1f} s, macro F1 {f1:.3f}")
    print(f"Rough estimate for the full grid ({n_runs} settings x tasks x label sets): "
          f"{elapsed * n_runs / 60:.1f} min")


def full_run(
    data: pd.DataFrame, speech_cols: list[str], log: RunLog
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, dict]]:
    """Grid search per task and label set, then the "all" combination."""
    results, fold_scores, grid_rows, predictions, chosen = [], [], [], [], {}
    for label_set, label_col in LABEL_SETS.items():
        classes = np.sort(data[label_col].unique())
        task_probas = []
        for task in TASKS:
            frame = task_frame(data, task)
            y = frame[label_col].to_numpy()
            best: tuple[Setting, float, np.ndarray] | None = None
            for setting in GRID:
                proba = oof_proba(frame, label_col, classes, setting, speech_cols)
                f1 = macro_f1(y, proba, classes)
                grid_rows.append({"label_set": label_set, "task": task, **asdict(setting), "macro_f1": f1})
                if best is None or f1 > best[1]:
                    best = (setting, f1, proba)
            setting, f1, proba = best
            chosen[f"{label_set}/{task}"] = asdict(setting)
            log(f"{label_set} {task}: C={setting.C}, ngram_range={setting.ngram_range}, "
                f"min_df={setting.min_df}, OOF macro F1 {f1:.3f}")
            rows, fold_rows = evaluate(label_set, task, setting, frame, y, proba, classes)
            results += rows
            fold_scores += fold_rows
            predictions.append(prediction_frame(label_set, task, frame, y, proba, classes))
            task_probas.append((frame, proba))

        frame = task_probas[0][0]
        for other, _ in task_probas[1:]:
            assert other["participant_id"].equals(frame["participant_id"]), "task frames not aligned"
        proba = np.mean([p for _, p in task_probas], axis=0)
        y = frame[label_col].to_numpy()
        log(f"{label_set} all: OOF macro F1 {macro_f1(y, proba, classes):.3f}")
        rows, fold_rows = evaluate(label_set, "all", None, frame, y, proba, classes)
        results += rows
        fold_scores += fold_rows
        predictions.append(prediction_frame(label_set, "all", frame, y, proba, classes))

    grid = pd.DataFrame(grid_rows)
    grid["ngram_range"] = grid["ngram_range"].map(lambda r: f"{r[0]},{r[1]}")
    return (pd.DataFrame(results), pd.DataFrame(fold_scores), grid,
            pd.concat(predictions, ignore_index=True), chosen)


def to_json_records(frame: pd.DataFrame) -> list[dict]:
    return frame.astype(object).where(frame.notna(), None).to_dict(orient="records")


def start_wandb(run_name: str, config: dict) -> wandb.sdk.wandb_run.Run:
    """W&B run with key and entity from .env; console capture off so only logged tables leave."""
    load_dotenv(ROOT / ".env", override=True)
    assert os.getenv("WANDB_API_KEY"), "WANDB_API_KEY is not set in .env"
    return wandb.init(
        project=os.getenv("WANDB_PROJECT") or WANDB_PROJECT,
        entity=os.getenv("WANDB_ENTITY") or None,
        name=run_name,
        config=config,
        settings=wandb.Settings(console="off"),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--time-one", action="store_true",
                        help="time one setting on SFT, binary; write nothing")
    parser.add_argument("--text", choices=list(TEXT_MODES), default="clean",
                        help="TF-IDF input: clean model text or the full raw transcript")
    parser.add_argument("--no-wandb", action="store_true", help="disable Weights & Biases logging")
    args = parser.parse_args()
    outputs = TEXT_MODES[args.text]
    cv_path = RESULTS_DIR / outputs["cv"]
    grid_path = RESULTS_DIR / outputs["grid"]

    start = time.perf_counter()
    data, speech_cols = load_data(args.text)
    if args.time_one:
        time_one(data, speech_cols)
        return

    run_dir = RUNS_DIR / f"SpeechCI_SystemA_{outputs['run']}_{datetime.now():%Y%m%d_%H%M%S}"
    run_dir.mkdir(parents=True)
    wandb_run = None if args.no_wandb else start_wandb(
        run_dir.name, {"grid": [asdict(s) for s in GRID], "text": args.text}
    )
    log = RunLog()
    log(f"Run folder: {run_dir.relative_to(ROOT).as_posix()}")
    log(f"{data['participant_id'].nunique()} participants, {len(data)} transcripts, "
        f"{len(speech_cols)} speech_* features, {len(GRID)} settings")

    results, fold_scores, grid, predictions, chosen = full_run(data, speech_cols, log)
    results = results.round(3)
    fold_scores = fold_scores.round(3)
    elapsed = time.perf_counter() - start

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(cv_path, index=False)
    grid.round(4).to_csv(grid_path, index=False)
    predictions.to_csv(run_dir / "predictions.csv", index=False)
    config = {
        "system": "A",
        "inputs": [p.relative_to(ROOT).as_posix() for p in (INGEST_PATH, FOLDS_PATH, FEATURES_PATH)],
        "tasks": TASKS,
        "label_sets": LABEL_SETS,
        "n_folds": N_FOLDS,
        "text": args.text,
        "speech_features": speech_cols,
        "model": "ColumnTransformer(TfidfVectorizer, StandardScaler) + "
                 "LogisticRegression(class_weight='balanced', max_iter=5000)",
        "grid": [asdict(s) for s in GRID],
        "selection": "highest out-of-fold macro F1 per label set and task",
        "all_tasks": "mean of the three tasks' out-of-fold probabilities per participant",
        "chosen": chosen,
    }
    (run_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    metrics = {"results": to_json_records(results), "elapsed_s": round(elapsed, 1)}
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    log("")
    log(results.to_string(index=False))
    log(f"\nTotal elapsed: {elapsed:.1f} s")
    (run_dir / "log.txt").write_text("\n".join(log.lines) + "\n", encoding="utf-8")

    if wandb_run:
        wandb_run.config.update({"chosen": chosen})
        wandb_run.log({
            "results": wandb.Table(dataframe=results),
            "fold_scores": wandb.Table(dataframe=fold_scores),
        })
        wandb_run.finish()


if __name__ == "__main__":
    main()
