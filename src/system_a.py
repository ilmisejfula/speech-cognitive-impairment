"""System A: TF-IDF on model text plus hand-made speech_* features, Logistic Regression.

Cross-validation on the training split only, using the participant-level folds.
For each label set and task a 16-setting grid is scored by out-of-fold macro F1;
"all" averages the three tasks' out-of-fold probabilities per participant.

--test scores the official test split once: each setting is chosen exactly as in
cross-validation, refitted on all training participants and applied to the test participants;
results go to results/A4_test_system_a_<text>[_nooth].csv, which must not exist yet.

Usage (from the repo root):
    python src/system_a.py --time-one
    python src/system_a.py
    python src/system_a.py --text whisper
    python src/system_a.py --test --text whisper
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import wandb
from matplotlib.figure import Figure
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import pauses
import transcripts
from evaluation import (
    FOLDS_PATH,
    INGEST_PATH,
    LABEL_SETS,
    N_FOLDS,
    RESULTS_DIR,
    ROOT,
    RUNS_DIR,
    TASKS,
    TEST_TAG,
    Evaluation,
    RunLog,
    assert_test_inputs,
    concat_test_probabilities,
    evaluate,
    evaluate_test,
    exclude_other_speaker,
    exclude_other_speaker_split,
    load_recording_csv,
    load_test,
    load_training,
    log_exclusion,
    log_split_exclusion,
    macro_f1,
    prediction_frame,
    refuse_existing,
    report_plots,
    save_figure,
    start_wandb,
    style_masks,
    task_frame,
    test_probabilities,
    test_probs_path,
    test_results_path,
    to_json_records,
    transcript_styles,
    write_test_outputs,
)

TEXT_MODES = {
    "clean": {"condition": "manual", "cv": "A2_system_a_cv.csv", "grid": "A2_system_a_grid.csv",
              "run": "all_manual"},
    "raw": {"condition": "manual", "cv": "A2_system_a_cv_raw.csv", "grid": "A2_system_a_grid_raw.csv",
            "run": "all_rawmanual"},
    **{condition: {"condition": condition, "cv": f"A3_system_a_cv_{condition}.csv",
                   "grid": f"A3_system_a_grid_{condition}.csv", "run": f"all_{condition}"}
       for condition in transcripts.ASR_DIRS},
}
TEST_TEXT_NAMES = {"clean": "manual", "raw": "rawmanual", **{c: c for c in transcripts.ASR_DIRS}}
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


def features_path(text_mode: str) -> Path:
    return ROOT / "cache" / f"features_{TEXT_MODES[text_mode]['condition']}.csv"


def load_pauses() -> pd.DataFrame:
    """Pause features from src/pauses.py."""
    path = pauses.OUT_PATH
    assert path.exists(), f"{path.relative_to(ROOT).as_posix()} not found; run src/pauses.py first"
    return pd.read_csv(path, usecols=[*pauses.KEY_COLUMNS, *pauses.PAUSE_COLUMNS])


def load_data(text_mode: str, with_pauses: bool) -> tuple[pd.DataFrame, list[str]]:
    """Training transcripts with fold, labels, style, TF-IDF text and speech_* (and pause) features.

    Style always comes from the manual transcript's format and is used for evaluation only.
    """
    ingest, data = load_training()
    return add_inputs(data, ingest, text_mode, with_pauses)


def load_test_data(text_mode: str, with_pauses: bool) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Training and test transcripts with the same inputs; asserts the split and the test inputs."""
    ingest, train = load_training()
    test = load_test(ingest, train)
    train, speech_cols = add_inputs(train, ingest, text_mode, with_pauses)
    test, _ = add_inputs(test, ingest, text_mode, with_pauses)
    assert_test_inputs(test, ["text", *speech_cols], f"System A inputs ({text_mode})")
    return train, test, speech_cols


def add_inputs(
    data: pd.DataFrame, ingest: pd.DataFrame, text_mode: str, with_pauses: bool
) -> tuple[pd.DataFrame, list[str]]:
    """TF-IDF text, speech_* (and pause) features and style for the given rows of cache/ingest.csv."""
    features = load_recording_csv(features_path(text_mode), ingest, "features.py")
    speech_cols = [c for c in features.columns if c.startswith("speech_")]
    features = features[["participant_id", "task", *speech_cols]]

    data = data.merge(features, on=["participant_id", "task"], how="left", validate="1:1")
    if with_pauses:
        data = data.merge(load_pauses(), on=pauses.KEY_COLUMNS, how="left", validate="1:1", indicator=True)
        assert (data.pop("_merge") == "both").all(), "rows without a match in cache/pauses.csv"
        assert not data[pauses.PAUSE_COLUMNS].isna().any().any(), "missing pause features"
        speech_cols = [*speech_cols, *pauses.PAUSE_COLUMNS]
    data = data.reset_index(drop=True)
    assert not data[speech_cols].isna().any().any(), "missing speech_* features"

    if text_mode in transcripts.ASR_DIRS:
        texts = transcripts.condition_texts(ingest, text_mode)
        data["text"] = (data["participant_id"] + "__" + data["task"]).map(texts)
    else:
        raw = [transcripts.read_transcript(ROOT / p) for p in data["transcript_path"]]
        data["text"] = raw if text_mode == "raw" else [transcripts.model_text(r) for r in raw]
    data["style"] = transcript_styles(data)
    return data, speech_cols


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


def setting_columns(setting: Setting | None) -> dict[str, object]:
    """Setting values as written into the metric rows; None for the "all" combination."""
    return {
        "C": setting.C if setting else None,
        "ngram_range": f"{setting.ngram_range[0]},{setting.ngram_range[1]}" if setting else None,
        "min_df": setting.min_df if setting else None,
    }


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
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, dict], list[Evaluation]]:
    """Grid search per task and label set, then the "all" combination."""
    results, fold_scores, grid_rows, predictions, chosen, evaluations = [], [], [], [], {}, []
    for label_set, label_col in LABEL_SETS.items():
        classes = np.sort(data[label_col].unique())
        task_probas = []
        for task in TASKS:
            frame = task_frame(data, task)
            y = frame[label_col].to_numpy()
            masks = style_masks(frame)
            best: tuple[Setting, float, np.ndarray] | None = None
            for setting in GRID:
                proba = oof_proba(frame, label_col, classes, setting, speech_cols)
                f1 = macro_f1(y, proba, classes)
                grid_rows += [
                    {"label_set": label_set, "task": task, "style": style, **asdict(setting),
                     "macro_f1": macro_f1(y[mask], proba[mask], classes)}
                    for style, mask in masks.items()
                ]
                if best is None or f1 > best[1]:
                    best = (setting, f1, proba)
            setting, f1, proba = best
            chosen[f"{label_set}/{task}"] = asdict(setting)
            log(f"{label_set} {task}: C={setting.C}, ngram_range={setting.ngram_range}, "
                f"min_df={setting.min_df}, OOF macro F1 {f1:.3f}")
            rows, fold_rows, evals = evaluate(
                label_set, task, setting_columns(setting), frame, y, proba, classes
            )
            results += rows
            fold_scores += fold_rows
            evaluations += evals
            predictions.append(prediction_frame(label_set, task, frame, y, proba, classes))
            task_probas.append((frame, proba))

        frame = task_probas[0][0]
        for other, _ in task_probas[1:]:
            assert other["participant_id"].equals(frame["participant_id"]), "task frames not aligned"
        proba = np.mean([p for _, p in task_probas], axis=0)
        y = frame[label_col].to_numpy()
        log(f"{label_set} all: OOF macro F1 {macro_f1(y, proba, classes):.3f}")
        rows, fold_rows, evals = evaluate(
            label_set, "all", setting_columns(None), frame, y, proba, classes
        )
        results += rows
        fold_scores += fold_rows
        evaluations += evals
        predictions.append(prediction_frame(label_set, "all", frame, y, proba, classes))

    grid = pd.DataFrame(grid_rows)
    grid["ngram_range"] = grid["ngram_range"].map(lambda r: f"{r[0]},{r[1]}")
    return (pd.DataFrame(results), pd.DataFrame(fold_scores), grid,
            pd.concat(predictions, ignore_index=True), chosen, evaluations)


def fit_predict(
    train: pd.DataFrame,
    test: pd.DataFrame,
    label_col: str,
    classes: np.ndarray,
    setting: Setting,
    speech_cols: list[str],
) -> np.ndarray:
    """Fits one setting on all training rows and returns the test rows' class probabilities."""
    X_train, X_test = train[["text", *speech_cols]], test[["text", *speech_cols]]
    check_features(X_train)
    check_features(X_test)
    model = make_model(setting, speech_cols).fit(X_train, train[label_col].to_numpy())
    proba = np.zeros((len(test), len(classes)))
    proba[:, np.searchsorted(classes, model.classes_)] = model.predict_proba(X_test)
    return proba


def test_run(
    train: pd.DataFrame, test: pd.DataFrame, speech_cols: list[str], log: RunLog
) -> tuple[pd.DataFrame, pd.DataFrame, list[Evaluation], dict[str, dict]]:
    """Settings chosen by full_run on the training split, refitted on it and scored on the test split.

    Returns the metric rows, the per-participant test probabilities, the evaluations and the settings.
    """
    log("Choosing the settings by cross-validation on the training split:")
    *_, chosen, _ = full_run(train, speech_cols, log)
    log("\nTest split:")
    results, probabilities, evaluations = [], [], []
    for label_set, label_col in LABEL_SETS.items():
        classes = np.sort(train[label_col].unique())
        task_probas = []
        for task in TASKS:
            frame = task_frame(test, task)
            setting = Setting(**chosen[f"{label_set}/{task}"])
            y = frame[label_col].to_numpy()
            proba = fit_predict(task_frame(train, task), frame, label_col, classes, setting, speech_cols)
            log(f"{label_set} {task}: C={setting.C}, ngram_range={setting.ngram_range}, "
                f"min_df={setting.min_df}, test macro F1 {macro_f1(y, proba, classes):.3f}")
            rows, evals = evaluate_test(label_set, task, setting_columns(setting), frame, y, proba, classes)
            results += rows
            evaluations += evals
            probabilities.append(test_probabilities(label_set, task, frame, y, proba, classes))
            task_probas.append((frame, proba))

        frame = task_probas[0][0]
        for other, _ in task_probas[1:]:
            assert other["participant_id"].equals(frame["participant_id"]), "task frames not aligned"
        proba = np.mean([p for _, p in task_probas], axis=0)
        y = frame[label_col].to_numpy()
        log(f"{label_set} all: test macro F1 {macro_f1(y, proba, classes):.3f}")
        rows, evals = evaluate_test(label_set, "all", setting_columns(None), frame, y, proba, classes)
        results += rows
        evaluations += evals
        probabilities.append(test_probabilities(label_set, "all", frame, y, proba, classes))
    return pd.DataFrame(results), concat_test_probabilities(probabilities), evaluations, chosen


def main_test(args: argparse.Namespace, name: str) -> None:
    """--test: one scoring of the official test split; refuses to overwrite its results file."""
    results_path = test_results_path("system_a", name)
    probs_path = test_probs_path("system_a", name)
    refuse_existing([results_path, probs_path])
    start = time.perf_counter()
    train, test, speech_cols = load_test_data(args.text, args.with_pauses)
    exclusion = None
    if args.exclude_other_speaker:
        train, test, exclusion = exclude_other_speaker_split(train, test)

    run_dir = RUNS_DIR / f"SpeechCI_SystemA_test_{name}_{datetime.now():%Y%m%d_%H%M%S}"
    run_dir.mkdir(parents=True)
    wandb_run = None if args.no_wandb else start_wandb(
        run_dir.name, {"split": "test", "grid": [asdict(s) for s in GRID], "text": args.text}, tags=[TEST_TAG]
    )
    log = RunLog()
    log(f"Run folder: {run_dir.relative_to(ROOT).as_posix()}")
    log(f"Training: {train['participant_id'].nunique()} participants, {len(train)} transcripts; "
        f"test: {test['participant_id'].nunique()} participants, {len(test)} transcripts; "
        f"{len(speech_cols)} speech_* features, {len(GRID)} settings")
    if exclusion:
        log_split_exclusion(exclusion, log)

    results, probabilities, evaluations, chosen = test_run(train, test, speech_cols, log)
    results = results.round(3)
    elapsed = time.perf_counter() - start

    write_test_outputs([(results, results_path), (probabilities, probs_path)])
    log(f"Saved {results_path.relative_to(ROOT).as_posix()} and {probs_path.relative_to(ROOT).as_posix()}")
    inputs = [INGEST_PATH, FOLDS_PATH, features_path(args.text)]
    if args.text in transcripts.ASR_DIRS:
        inputs.append(transcripts.ASR_DIRS[args.text])
    if args.with_pauses:
        inputs.append(pauses.OUT_PATH)
    config = {
        "system": "A",
        "split": "test",
        "inputs": [p.relative_to(ROOT).as_posix() for p in inputs],
        "tasks": TASKS,
        "label_sets": LABEL_SETS,
        "text": args.text,
        "speech_features": speech_cols,
        "model": "ColumnTransformer(TfidfVectorizer, StandardScaler) + "
                 "LogisticRegression(class_weight='balanced', max_iter=5000)",
        "grid": [asdict(s) for s in GRID],
        "selection": f"highest out-of-fold macro F1 per label set and task over {N_FOLDS} folds of the "
                     "training split, as in cross-validation",
        "test": "chosen setting refitted on all training participants (TF-IDF, scaler and model fitted on "
                "training data only) and applied once to the test participants",
        "all_tasks": "mean of the three tasks' test probabilities per participant",
        "n_participants": {"train": int(train["participant_id"].nunique()),
                           "test": int(test["participant_id"].nunique())},
        "chosen": chosen,
        "test_probabilities": probs_path.relative_to(ROOT).as_posix(),
    }
    if exclusion:
        config["exclude_other_speaker"] = exclusion
    if args.with_pauses:
        config["pauses"] = {"pause_min_s": pauses.PAUSE_MIN_S, "long_pause_min_s": pauses.LONG_PAUSE_MIN_S}
    (run_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    metrics = {"results": to_json_records(results), "elapsed_s": round(elapsed, 1)}
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    log("")
    log(results.to_string(index=False))
    log(f"\nTotal elapsed: {elapsed:.1f} s")
    (run_dir / "log.txt").write_text("\n".join(log.lines) + "\n", encoding="utf-8")

    report_plots(evaluations, None, run_dir / "plots", wandb_run)
    if wandb_run:
        wandb_run.config.update({"chosen": chosen})
        wandb_run.log({"results": wandb.Table(dataframe=results)})
        wandb_run.finish()


def grid_png(grid: pd.DataFrame, title: str, path: Path) -> None:
    fig = Figure(figsize=(6, 4))
    ax = fig.subplots()
    for (ngram_range, min_df), group in grid.groupby(["ngram_range", "min_df"]):
        ax.plot(group["C"], group["macro_f1"], marker="o", label=f"ngram {ngram_range}, min_df {min_df}")
    ax.set_xscale("log")
    ax.set(xlabel="C", ylabel="Out-of-fold macro F1", title=title)
    ax.legend()
    save_figure(fig, path)


def report_grid(
    grid: pd.DataFrame, plot_dir: Path, wandb_run: wandb.sdk.wandb_run.Run | None
) -> None:
    """Macro F1 against C for each n-gram and min_df combination, per label set, task and style."""
    for (label_set, task, style), subset in grid.groupby(["label_set", "task", "style"], sort=False):
        title = f"{label_set}, {task}, {style}"
        grid_png(subset, f"Grid: {title}", plot_dir / label_set / task / style / "grid_macro_f1_vs_C.png")
        if wandb_run is None:
            continue
        combos = subset.groupby(["ngram_range", "min_df"])
        wandb_run.log({f"{label_set}/{task}/{style}/grid_macro_f1_vs_C": wandb.plot.line_series(
            xs=sorted(subset["C"].unique()),
            ys=[group.sort_values("C")["macro_f1"].tolist() for _, group in combos],
            keys=[f"ngram {ngram_range}, min_df {min_df}" for (ngram_range, min_df), _ in combos],
            title=f"Grid macro F1 vs C: {title}",
            xname="C",
        )})
    if wandb_run is not None:
        wandb_run.log({"grid": wandb.Table(dataframe=grid)})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--time-one", action="store_true",
                        help="time one setting on SFT, binary; write nothing")
    parser.add_argument("--text", choices=list(TEXT_MODES), default="clean",
                        help="TF-IDF input: clean model text, the full raw transcript, or an ASR transcript")
    parser.add_argument("--exclude-other-speaker", action="store_true",
                        help="drop participants with another speaker in any manual transcript")
    parser.add_argument("--with-pauses", action="store_true",
                        help="add the Whisper pause features from cache/pauses.csv")
    parser.add_argument("--no-wandb", action="store_true", help="disable Weights & Biases logging")
    parser.add_argument("--test", action="store_true",
                        help="score the official test split once (settings chosen by cross-validation, "
                             "refitted on all training participants); writes "
                             "results/A4_test_system_a_<text>[_nooth].csv and stops if it exists")
    args = parser.parse_args()
    if args.test and args.time_one:
        parser.error("--test and --time-one cannot be combined")
    outputs = TEXT_MODES[args.text]
    suffixes = [s for s, on in [("nooth", args.exclude_other_speaker), ("pauses", args.with_pauses)] if on]
    if suffixes:
        if args.text == "raw":
            parser.error("--exclude-other-speaker and --with-pauses cannot be combined with --text raw")
        name = "_".join([outputs["condition"], *suffixes])
        outputs = {**outputs, "cv": f"A3_system_a_cv_{name}.csv", "grid": f"A3_system_a_grid_{name}.csv",
                   "run": f"all_{name}"}
    if args.test:
        main_test(args, "_".join([TEST_TEXT_NAMES[args.text], *suffixes]))
        return
    cv_path = RESULTS_DIR / outputs["cv"]
    grid_path = RESULTS_DIR / outputs["grid"]

    start = time.perf_counter()
    data, speech_cols = load_data(args.text, args.with_pauses)
    exclusion = None
    if args.exclude_other_speaker:
        data, exclusion = exclude_other_speaker(data)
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
    if exclusion:
        log_exclusion(exclusion, log)

    results, fold_scores, grid, predictions, chosen, evaluations = full_run(data, speech_cols, log)
    results = results.round(3)
    fold_scores = fold_scores.round(3)
    elapsed = time.perf_counter() - start

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(cv_path, index=False)
    grid[grid["style"] == "all"].drop(columns="style").round(4).to_csv(grid_path, index=False)
    predictions.to_csv(run_dir / "predictions.csv", index=False)
    inputs = [INGEST_PATH, FOLDS_PATH, features_path(args.text)]
    if args.text in transcripts.ASR_DIRS:
        inputs.append(transcripts.ASR_DIRS[args.text])
    if args.with_pauses:
        inputs.append(pauses.OUT_PATH)
    config = {
        "system": "A",
        "inputs": [p.relative_to(ROOT).as_posix() for p in inputs],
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
    if exclusion:
        config["exclude_other_speaker"] = exclusion
    if args.with_pauses:
        config["pauses"] = {"pause_min_s": pauses.PAUSE_MIN_S, "long_pause_min_s": pauses.LONG_PAUSE_MIN_S}
    (run_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    metrics = {"results": to_json_records(results), "elapsed_s": round(elapsed, 1)}
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    log("")
    log(results.to_string(index=False))
    log(f"\nTotal elapsed: {elapsed:.1f} s")
    (run_dir / "log.txt").write_text("\n".join(log.lines) + "\n", encoding="utf-8")

    report_plots(evaluations, fold_scores, run_dir / "plots", wandb_run)
    report_grid(grid.round(4), run_dir / "plots", wandb_run)
    if wandb_run:
        wandb_run.config.update({"chosen": chosen})
        wandb_run.log({
            "results": wandb.Table(dataframe=results),
            "fold_scores": wandb.Table(dataframe=fold_scores),
        })
        wandb_run.finish()


if __name__ == "__main__":
    main()
