"""System C: WavLM audio model, alone and fused with System B's out-of-fold probabilities.

Cross-validation on the training split only, using the participant-level folds. The audio
model is StandardScaler + Logistic Regression on the 768 WavLM Base Plus dimensions, one per
task and label set, with C chosen from a 16-value grid by out-of-fold macro F1. The fusion
averages, per recording and seed, System B's out-of-fold probability from its final progress
file and the audio model's (weight 0.5 each; nothing is fitted). "all" averages the three
tasks' out-of-fold probabilities per participant. Fusion scores are computed per seed and
averaged over the seeds; the seed ensemble (mean of the seeds' probabilities) is used only
for the ROC, confusion matrix and recall plots and for predictions.csv. The audio-only
results are the same for every --text.

--test scores the official test split once: the audio model's C is chosen exactly as in
cross-validation, refitted on all training participants and applied to the test participants;
the fusion uses System B's per-seed test probabilities from
cache/system_b/progress_test_<text>[_nooth].json (src/system_b.py --test). Results go to
results/A4_test_audio_<text>[_nooth].csv and results/A4_test_system_c_<text>[_nooth].csv,
which must not exist yet.

Usage (from the repo root):
    python src/system_c.py
    python src/system_c.py --text whisper --exclude-other-speaker
    python src/system_c.py --test --text whisper
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import wandb
from matplotlib.figure import Figure
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import audio_embed
import system_b
import transcripts
from evaluation import (
    FOLDS_PATH,
    INGEST_PATH,
    LABEL_SETS,
    METRIC_KEYS,
    N_FOLDS,
    RESULTS_DIR,
    ROOT,
    RUNS_DIR,
    SEED_ENSEMBLE,
    TASKS,
    TEST_TAG,
    Evaluation,
    RunLog,
    assert_test_inputs,
    concat_test_probabilities,
    evaluate,
    evaluate_test,
    evaluate_test_seeds,
    exclude_other_speaker,
    exclude_other_speaker_split,
    load_recording_csv,
    load_test,
    load_training,
    log_exclusion,
    log_split_exclusion,
    macro_f1,
    mean_over_seeds,
    prediction_frame,
    refuse_existing,
    report_plots,
    report_seeds,
    save_figure,
    start_wandb,
    style_masks,
    task_frame,
    seed_test_probabilities,
    test_probabilities,
    test_probs_path,
    test_results_path,
    to_json_records,
    transcript_styles,
    write_test_outputs,
)

AUDIO_GRID = [float(C) for C in np.logspace(-4, 2, 16)]
MAX_ITER = 5000
FUSION_WEIGHT = 0.5
FUSION_PARAMS = ["C", "lr", "epochs", "batch_size"]
AUDIO_PREFIX = "audio/"


def load_embeddings(ingest: pd.DataFrame) -> pd.DataFrame:
    """WavLM embeddings from src/audio_embed.py; asserts one row per ingest row."""
    embeddings = load_recording_csv(audio_embed.OUT_PATH, ingest, "audio_embed.py")
    assert embeddings.columns.tolist() == [*audio_embed.KEY_COLUMNS, *audio_embed.EMBED_COLUMNS], \
        f"{audio_embed.OUT_PATH.name}: unexpected columns"
    return embeddings


def load_data() -> pd.DataFrame:
    """Training recordings with fold, labels, style and the WavLM embedding.

    Style always comes from the manual transcript's format and is used for evaluation only.
    """
    ingest, data = load_training()
    return add_embeddings(data, load_embeddings(ingest))


def load_test_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Training and test recordings with the WavLM embedding; asserts the split and the test embeddings."""
    ingest, train = load_training()
    test = load_test(ingest, train)
    embeddings = load_embeddings(ingest)
    train, test = add_embeddings(train, embeddings), add_embeddings(test, embeddings)
    assert_test_inputs(test, audio_embed.EMBED_COLUMNS, "WavLM embeddings")
    return train, test


def add_embeddings(data: pd.DataFrame, embeddings: pd.DataFrame) -> pd.DataFrame:
    data = data.merge(embeddings, on=audio_embed.KEY_COLUMNS, how="left", validate="1:1")
    assert np.isfinite(data[audio_embed.EMBED_COLUMNS].to_numpy()).all(), "missing or invalid embeddings"
    data["style"] = transcript_styles(data)
    return data


def make_model(C: float) -> Pipeline:
    clf = LogisticRegression(C=C, solver="lbfgs", class_weight="balanced", max_iter=MAX_ITER)
    return Pipeline([("scaler", StandardScaler()), ("clf", clf)])


def oof_proba(frame: pd.DataFrame, label_col: str, classes: np.ndarray, C: float) -> np.ndarray:
    """Out-of-fold class probabilities; every model is fitted on the other four folds."""
    X = frame[audio_embed.EMBED_COLUMNS].to_numpy()
    y = frame[label_col].to_numpy()
    folds = frame["fold"].to_numpy()
    proba = np.zeros((len(frame), len(classes)))
    for k in range(N_FOLDS):
        held_out = folds == k
        model = make_model(C).fit(X[~held_out], y[~held_out])
        columns = np.searchsorted(classes, model.classes_)
        proba[np.ix_(held_out, columns)] = model.predict_proba(X[held_out])
    return proba


def task_frames(data: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """One frame per task, and the first task's frame for "all"; asserts the tasks are aligned."""
    frames = {task: task_frame(data, task) for task in TASKS}
    for task in TASKS[1:]:
        assert frames[task]["participant_id"].equals(frames[TASKS[0]]["participant_id"]), \
            "task frames not aligned"
    return {**frames, "all": frames[TASKS[0]]}


def audio_run(
    data: pd.DataFrame, log: RunLog
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, tuple[float, np.ndarray]],
           list[Evaluation]]:
    """Grid search over C per task and label set, then the "all" combination."""
    results, fold_scores, grid_rows, predictions, runs, evaluations = [], [], [], [], {}, []
    frames = task_frames(data)
    for label_set, label_col in LABEL_SETS.items():
        classes = np.sort(data[label_col].unique())
        for task in TASKS:
            frame = frames[task]
            y = frame[label_col].to_numpy()
            masks = style_masks(frame)
            best: tuple[float, float, np.ndarray] | None = None
            for C in AUDIO_GRID:
                proba = oof_proba(frame, label_col, classes, C)
                f1 = macro_f1(y, proba, classes)
                grid_rows += [
                    {"label_set": label_set, "task": task, "style": style, "C": C,
                     "macro_f1": macro_f1(y[mask], proba[mask], classes)}
                    for style, mask in masks.items()
                ]
                if best is None or f1 > best[1]:
                    best = (C, f1, proba)
            C, f1, proba = best
            runs[f"{label_set}/{task}"] = (C, proba)
            log(f"audio {label_set} {task}: C={C:.4g}, OOF macro F1 {f1:.3f}")

        proba = np.mean([runs[f"{label_set}/{task}"][1] for task in TASKS], axis=0)
        y = frames["all"][label_col].to_numpy()
        log(f"audio {label_set} all: OOF macro F1 {macro_f1(y, proba, classes):.3f}")
        for task in [*TASKS, "all"]:
            C, task_proba = runs[f"{label_set}/{task}"] if task != "all" else (None, proba)
            frame = frames[task]
            y = frame[label_col].to_numpy()
            rows, fold_rows, evals = evaluate(label_set, task, {"C": C}, frame, y, task_proba, classes)
            results += rows
            fold_scores += fold_rows
            evaluations += evals
            predictions.append(prediction_frame(label_set, task, frame, y, task_proba, classes))

    return (pd.DataFrame(results), pd.DataFrame(fold_scores), pd.DataFrame(grid_rows),
            pd.concat(predictions, ignore_index=True), runs, evaluations)


def read_system_b(
    path: Path, data: pd.DataFrame, settings: dict[str, system_b.Setting]
) -> dict[str, np.ndarray]:
    """System B's out-of-fold probabilities per seed (seeds x recordings x classes) per label set and task.

    Asserts that the participants, folds and classes match this run's data.
    """
    assert path.exists(), f"{path.relative_to(ROOT).as_posix()} not found; run src/system_b.py --final first"
    progress = system_b.Progress(path)
    frames = task_frames(data)
    runs = {}
    for label_set, label_col in LABEL_SETS.items():
        classes = np.sort(data[label_col].unique())
        for task in TASKS:
            seed_probas = []
            setting_text = system_b.setting_text(settings[f"{label_set}/{task}"])
            for seed in system_b.FINAL_SEEDS:
                key = f"{label_set}/{task}/{setting_text}/seed={seed}"
                assert key in progress, f"{key} not in {path.name}"
                proba, history = progress.get(key, frames[task])
                assert proba.shape == (len(frames[task]), len(classes)), f"{key}: classes differ"
                assert {h["fold"] for h in history} == set(range(N_FOLDS)), f"{key}: folds differ"
                seed_probas.append(proba)
            runs[f"{label_set}/{task}"] = np.array(seed_probas)
    return runs


def fuse(
    data: pd.DataFrame,
    audio_runs: dict[str, tuple[float, np.ndarray]],
    settings: dict[str, system_b.Setting],
    b_runs: dict[str, np.ndarray],
    log: RunLog,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, list[Evaluation]]:
    """Fusion scores per task and for "all", computed per seed and averaged over the seeds.

    Returns the averaged metric rows, per-fold scores averaged over the seeds, macro F1 and AUC
    per seed, and the seed ensemble's predictions and evaluations (for plots only).
    """
    seed_rows, seed_folds, predictions, evaluations = [], [], [], []
    frames = task_frames(data)
    seeds = system_b.FINAL_SEEDS
    for label_set, label_col in LABEL_SETS.items():
        classes = np.sort(data[label_col].unique())
        entries = []
        for task in TASKS:
            key = f"{label_set}/{task}"
            C, audio_proba = audio_runs[key]
            fused = FUSION_WEIGHT * b_runs[key] + (1 - FUSION_WEIGHT) * audio_proba
            described = f"audio C={C:.4g}, System B {system_b.setting_text(settings[key])}"
            entries.append((task, {"C": C, **asdict(settings[key])}, described, fused))
        entries.append(("all", dict.fromkeys(FUSION_PARAMS), "mean of the three tasks",
                        np.mean([p for *_, p in entries], axis=0)))

        for task, params, described, seed_probas in entries:
            frame = frames[task]
            y = frame[label_col].to_numpy()
            for seed, proba in zip(seeds, seed_probas):
                rows, fold_rows, _ = evaluate(label_set, task, params, frame, y, proba, classes)
                seed_rows += [{**row, "seed": seed} for row in rows]
                seed_folds += [{**row, "seed": seed} for row in fold_rows]
            ensemble = seed_probas.mean(axis=0)
            evaluations += [Evaluation(label_set, task, style, y[mask], ensemble[mask], classes)
                            for style, mask in style_masks(frame).items()]
            predictions.append(prediction_frame(label_set, task, frame, y, ensemble, classes))
            f1s = [macro_f1(y, proba, classes) for proba in seed_probas]
            log(f"fusion {label_set} {task}: {described}, OOF macro F1 {np.mean(f1s):.3f}, "
                f"sd {np.std(f1s, ddof=1):.3f} over {len(seeds)} seeds")

    per_seed = pd.DataFrame(seed_rows)
    fold_scores = pd.DataFrame(seed_folds).groupby([*METRIC_KEYS, "fold"], sort=False).agg(
        n_participants=("n_participants", "first"), macro_f1=("macro_f1", "mean"), auc=("auc", "mean"),
    ).reset_index()
    averaged = mean_over_seeds(per_seed, [*FUSION_PARAMS, "n_participants"])
    return (averaged, fold_scores, per_seed[[*METRIC_KEYS, "seed", "macro_f1", "auc"]],
            pd.concat(predictions, ignore_index=True), evaluations)


def audio_test(
    train: pd.DataFrame, test: pd.DataFrame, log: RunLog
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, tuple[float, np.ndarray]], list[Evaluation]]:
    """C chosen by audio_run on the training split, refitted on it and scored on the test split.

    Returns the metric rows, the per-participant test probabilities, C and probabilities per
    label set and task, and the evaluations.
    """
    log("Choosing the audio model's C by cross-validation on the training split:")
    *_, cv_runs, _ = audio_run(train, log)
    log("\nTest split:")
    train_frames, test_frames = task_frames(train), task_frames(test)
    results, probabilities, runs, evaluations = [], [], {}, []
    for label_set, label_col in LABEL_SETS.items():
        classes = np.sort(train[label_col].unique())
        for task in TASKS:
            C = cv_runs[f"{label_set}/{task}"][0]
            fit_rows, frame = train_frames[task], test_frames[task]
            model = make_model(C).fit(fit_rows[audio_embed.EMBED_COLUMNS].to_numpy(),
                                      fit_rows[label_col].to_numpy())
            proba = np.zeros((len(frame), len(classes)))
            proba[:, np.searchsorted(classes, model.classes_)] = \
                model.predict_proba(frame[audio_embed.EMBED_COLUMNS].to_numpy())
            runs[f"{label_set}/{task}"] = (C, proba)
            log(f"audio {label_set} {task}: C={C:.4g}, test macro F1 "
                f"{macro_f1(frame[label_col].to_numpy(), proba, classes):.3f}")
        runs[f"{label_set}/all"] = (None, np.mean([runs[f"{label_set}/{task}"][1] for task in TASKS], axis=0))
        for task in [*TASKS, "all"]:
            C, proba = runs[f"{label_set}/{task}"]
            frame = test_frames[task]
            y = frame[label_col].to_numpy()
            if task == "all":
                log(f"audio {label_set} all: test macro F1 {macro_f1(y, proba, classes):.3f}")
            rows, evals = evaluate_test(label_set, task, {"C": C}, frame, y, proba, classes)
            results += rows
            evaluations += evals
            probabilities.append(test_probabilities(label_set, task, frame, y, proba, classes))
    return pd.DataFrame(results), concat_test_probabilities(probabilities), runs, evaluations


def read_system_b_test(
    path: Path, train: pd.DataFrame, test: pd.DataFrame, settings: dict[str, system_b.Setting]
) -> dict[str, np.ndarray]:
    """System B's test probabilities per seed (seeds x recordings x classes) per label set and task.

    Asserts that every seed is present for every task and label set, that the test participants
    match and that System B was trained on as many transcripts as this run's training split.
    """
    assert path.exists(), f"{path.relative_to(ROOT).as_posix()} not found; run src/system_b.py --test first"
    progress = system_b.Progress(path)
    train_frames, test_frames = task_frames(train), task_frames(test)
    runs = {}
    for label_set, label_col in LABEL_SETS.items():
        classes = np.sort(train[label_col].unique())
        for task in TASKS:
            seed_probas = []
            setting_text = system_b.setting_text(settings[f"{label_set}/{task}"])
            for seed in system_b.FINAL_SEEDS:
                key = f"{label_set}/{task}/{setting_text}/seed={seed}"
                assert key in progress, f"{key} not in {path.name}"
                assert progress.items[key]["n_train_transcripts"] == len(train_frames[task]), \
                    f"{key}: training transcripts differ from {path.name}"
                proba, _ = progress.get(key, test_frames[task])
                assert proba.shape == (len(test_frames[task]), len(classes)), f"{key}: classes differ"
                assert np.isfinite(proba).all(), f"{key}: invalid probabilities"
                seed_probas.append(proba)
            runs[f"{label_set}/{task}"] = np.array(seed_probas)
    return runs


def fuse_test(
    test: pd.DataFrame,
    audio_runs: dict[str, tuple[float, np.ndarray]],
    settings: dict[str, system_b.Setting],
    b_runs: dict[str, np.ndarray],
    log: RunLog,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[Evaluation]]:
    """Fused test scores per task and for "all", computed per seed and averaged over the seeds.

    Returns the averaged metric rows, macro F1 and AUC per seed, the per-participant fused test
    probabilities (per seed and seed ensemble) and the seed ensemble's evaluations (plots only).
    """
    seed_rows, probabilities, evaluations = [], [], []
    frames = task_frames(test)
    for label_set, label_col in LABEL_SETS.items():
        classes = np.sort(test[label_col].unique())
        entries = []
        for task in TASKS:
            key = f"{label_set}/{task}"
            C, audio_proba = audio_runs[key]
            fused = FUSION_WEIGHT * b_runs[key] + (1 - FUSION_WEIGHT) * audio_proba
            described = f"audio C={C:.4g}, System B {system_b.setting_text(settings[key])}"
            entries.append((task, {"C": C, **asdict(settings[key])}, described, fused))
        entries.append(("all", dict.fromkeys(FUSION_PARAMS), "mean of the three tasks",
                        np.mean([p for *_, p in entries], axis=0)))
        for task, params, described, seed_probas in entries:
            frame = frames[task]
            y = frame[label_col].to_numpy()
            rows, evals, f1s = evaluate_test_seeds(label_set, task, params, frame, y, seed_probas,
                                                   system_b.FINAL_SEEDS, classes)
            seed_rows += rows
            evaluations += evals
            probabilities += seed_test_probabilities(label_set, task, frame, y, seed_probas,
                                                     system_b.FINAL_SEEDS, classes)
            log(f"fusion {label_set} {task}: {described}, test macro F1 {np.mean(f1s):.3f}, "
                f"sd {np.std(f1s, ddof=1):.3f} over {len(f1s)} seeds")
    per_seed = pd.DataFrame(seed_rows)
    averaged = mean_over_seeds(per_seed, [*FUSION_PARAMS, "n_participants"])
    return (averaged, per_seed[[*METRIC_KEYS, "seed", "macro_f1", "auc"]],
            concat_test_probabilities(probabilities), evaluations)


def main_test(args: argparse.Namespace, name: str) -> None:
    """--test: one scoring of the official test split; refuses to overwrite its results files."""
    audio_path = test_results_path("audio", name)
    results_path = test_results_path("system_c", name)
    audio_probs_path = test_probs_path("audio", name)
    probs_path = test_probs_path("system_c", name)
    refuse_existing([audio_path, results_path, audio_probs_path, probs_path])
    progress_path = system_b.PROGRESS_DIR / f"progress_test_{name}.json"
    start = time.perf_counter()
    train, test = load_test_data()
    exclusion = None
    if args.exclude_other_speaker:
        train, test, exclusion = exclude_other_speaker_split(train, test)
    settings = system_b.read_chosen()
    b_runs = read_system_b_test(progress_path, train, test, settings)

    run_dir = RUNS_DIR / f"SpeechCI_SystemC_test_{name}_{datetime.now():%Y%m%d_%H%M%S}"
    run_dir.mkdir(parents=True)
    wandb_run = None if args.no_wandb else start_wandb(run_dir.name, {
        "split": "test", "text": args.text, "audio_model": audio_embed.MODEL_NAME, "audio_grid": AUDIO_GRID,
        "fusion_weight": FUSION_WEIGHT, "seeds": system_b.FINAL_SEEDS,
    }, tags=[TEST_TAG])
    log = RunLog()
    log(f"Run folder: {run_dir.relative_to(ROOT).as_posix()}")
    log(f"Training: {train['participant_id'].nunique()} participants, {len(train)} recordings; "
        f"test: {test['participant_id'].nunique()} participants, {len(test)} recordings; "
        f"{len(audio_embed.EMBED_COLUMNS)} WavLM dimensions, {len(AUDIO_GRID)} values of C, text {args.text}")
    log(f"System B test probabilities: {progress_path.relative_to(ROOT).as_posix()}")
    if exclusion:
        log_split_exclusion(exclusion, log)

    audio_results, audio_probabilities, audio_runs, audio_evaluations = audio_test(train, test, log)
    log("")
    results, seed_scores, probabilities, evaluations = fuse_test(test, audio_runs, settings, b_runs, log)
    audio_results = audio_results.round(dict.fromkeys(audio_results.columns.drop("C"), 3))
    results = results.round(dict.fromkeys(results.columns.drop(FUSION_PARAMS), 3))
    results_table = results.astype({"epochs": "Int64", "batch_size": "Int64"})
    chosen = {"audio_C": {key: C for key, (C, _) in audio_runs.items() if not key.endswith("/all")},
              "system_b": {key: asdict(setting) for key, setting in settings.items()}}
    elapsed = time.perf_counter() - start

    outputs = [(audio_results, audio_path), (results_table, results_path),
               (audio_probabilities, audio_probs_path), (probabilities, probs_path)]
    write_test_outputs(outputs)
    log("Saved " + ", ".join(path.relative_to(ROOT).as_posix() for _, path in outputs))
    inputs = [INGEST_PATH, FOLDS_PATH, audio_embed.OUT_PATH, system_b.GRID_PATH, progress_path]
    config = {
        "system": "C",
        "split": "test",
        "inputs": [p.relative_to(ROOT).as_posix() for p in inputs],
        "tasks": TASKS,
        "label_sets": LABEL_SETS,
        "text": args.text,
        "audio_features": f"{audio_embed.MODEL_NAME} as given; time-mean of the last hidden state per "
                          f"{audio_embed.PIECE_S}-second piece, mean over the pieces weighted by length",
        "audio_model": f"StandardScaler + LogisticRegression(solver='lbfgs', class_weight='balanced', "
                       f"max_iter={MAX_ITER})",
        "audio_grid": AUDIO_GRID,
        "audio_selection": f"highest out-of-fold macro F1 per label set and task over {N_FOLDS} folds of the "
                           "training split, as in cross-validation",
        "audio_test": "chosen C refitted on all training participants (scaler and model fitted on training "
                      "data only) and applied once to the test participants",
        "fusion": f"{FUSION_WEIGHT} x System B test probability + {1 - FUSION_WEIGHT} x audio model test "
                  "probability per recording and seed; nothing fitted",
        "seeds": system_b.FINAL_SEEDS,
        "metrics": "fusion metrics computed per seed and averaged over the seeds; *_seed_std is the "
                   "standard deviation over the seeds",
        "seed_ensemble": "mean of the seeds' fused test probabilities; used only for the ROC, confusion "
                         "matrix and recall plots",
        "all_tasks": "mean of the three tasks' test probabilities per participant",
        "n_participants": {"train": int(train["participant_id"].nunique()),
                           "test": int(test["participant_id"].nunique())},
        "chosen": chosen,
        "test_probabilities": {"audio": audio_probs_path.relative_to(ROOT).as_posix(),
                               "system_c": probs_path.relative_to(ROOT).as_posix()},
    }
    if exclusion:
        config["exclude_other_speaker"] = exclusion
    (run_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    metrics = {"results": to_json_records(results), "audio_results": to_json_records(audio_results),
               "seed_scores": to_json_records(seed_scores.round(4)), "elapsed_s": round(elapsed, 1)}
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    log("")
    log("Audio model:")
    log(audio_results.to_string(index=False))
    log("\nFusion:")
    log(results_table.to_string(index=False))
    log(f"\nTotal elapsed: {elapsed:.1f} s")
    (run_dir / "log.txt").write_text("\n".join(log.lines) + "\n", encoding="utf-8")

    plot_dir = run_dir / "plots"
    report_plots(audio_evaluations, None, plot_dir / "audio", wandb_run, key_prefix=AUDIO_PREFIX)
    report_plots(evaluations, None, plot_dir / "fusion", wandb_run, SEED_ENSEMBLE)
    report_seeds(seed_scores, plot_dir / "fusion", wandb_run)
    if wandb_run:
        wandb_run.config.update({"chosen": chosen})
        wandb_run.log({
            "results": wandb.Table(dataframe=results),
            f"{AUDIO_PREFIX}results": wandb.Table(dataframe=audio_results),
        })
        wandb_run.finish()


def write_if_new(frame: pd.DataFrame, path: Path, log: RunLog) -> None:
    """Writes an audio-only results file unless it exists; an existing file is kept and compared."""
    content = frame.to_csv(index=False).encode("utf-8")
    name = path.relative_to(ROOT).as_posix()
    if not path.exists():
        path.write_bytes(content)
        log(f"Saved {name}")
    elif path.read_bytes() == content:
        log(f"{name} already exists and is identical")
    else:
        log(f"WARNING: {name} differs from this run's audio results; the existing file is kept")


def grid_png(grid: pd.DataFrame, title: str, path: Path) -> None:
    fig = Figure(figsize=(6, 4))
    ax = fig.subplots()
    for style, group in grid.groupby("style", sort=False):
        ax.plot(group["C"], group["macro_f1"], marker="o", label=style)
    ax.set_xscale("log")
    ax.set(xlabel="C", ylabel="Out-of-fold macro F1", title=title)
    ax.legend()
    save_figure(fig, path)


def report_grid(grid: pd.DataFrame, plot_dir: Path, wandb_run: wandb.sdk.wandb_run.Run | None) -> None:
    """Audio model macro F1 against C per label set and task, one line per style."""
    for (label_set, task), subset in grid.groupby(["label_set", "task"], sort=False):
        title = f"{label_set}, {task}"
        grid_png(subset, f"Audio grid: {title}", plot_dir / label_set / task / "grid_macro_f1_vs_C.png")
        if wandb_run is None:
            continue
        styles = subset.groupby("style", sort=False)
        wandb_run.log({f"{AUDIO_PREFIX}{label_set}/{task}/grid_macro_f1_vs_C": wandb.plot.line_series(
            xs=np.log10(AUDIO_GRID).tolist(),
            ys=[group.sort_values("C")["macro_f1"].tolist() for _, group in styles],
            keys=[style for style, _ in styles],
            title=f"Audio grid macro F1 vs log10(C): {title}",
            xname="log10(C)",
        )})
    if wandb_run is not None:
        wandb_run.log({f"{AUDIO_PREFIX}grid": wandb.Table(dataframe=grid)})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--text", choices=transcripts.CONDITIONS, default="manual",
                        help="transcript condition of the System B probabilities that are fused")
    parser.add_argument("--exclude-other-speaker", action="store_true",
                        help="drop participants with another speaker in any manual transcript")
    parser.add_argument("--no-wandb", action="store_true", help="disable Weights & Biases logging")
    parser.add_argument("--test", action="store_true",
                        help="score the official test split once (audio C chosen by cross-validation and "
                             "refitted on all training participants, fused with src/system_b.py --test); "
                             "writes results/A4_test_{audio,system_c}_<text>[_nooth].csv and stops if "
                             "either exists")
    args = parser.parse_args()
    nooth = "_nooth" if args.exclude_other_speaker else ""
    if args.test:
        main_test(args, f"{args.text}{nooth}")
        return
    audio_grid_path = RESULTS_DIR / f"A3_system_c_audio_grid{nooth}.csv"
    audio_cv_path = RESULTS_DIR / f"A3_system_c_audio_cv{nooth}.csv"
    cv_path = RESULTS_DIR / f"A3_system_c_cv_{args.text}{nooth}.csv"
    progress_path = system_b.PROGRESS_DIR / f"progress_final_{args.text}{nooth}.json"

    start = time.perf_counter()
    data = load_data()
    exclusion = None
    if args.exclude_other_speaker:
        data, exclusion = exclude_other_speaker(data)
    settings = system_b.read_chosen()
    b_runs = read_system_b(progress_path, data, settings)

    run_dir = RUNS_DIR / f"SpeechCI_SystemC_all_{args.text}{nooth}_{datetime.now():%Y%m%d_%H%M%S}"
    run_dir.mkdir(parents=True)
    wandb_run = None if args.no_wandb else start_wandb(run_dir.name, {
        "text": args.text, "audio_model": audio_embed.MODEL_NAME, "audio_grid": AUDIO_GRID,
        "fusion_weight": FUSION_WEIGHT, "seeds": system_b.FINAL_SEEDS,
    })
    log = RunLog()
    log(f"Run folder: {run_dir.relative_to(ROOT).as_posix()}")
    log(f"{data['participant_id'].nunique()} participants, {len(data)} recordings, "
        f"{len(audio_embed.EMBED_COLUMNS)} WavLM dimensions, {len(AUDIO_GRID)} values of C, text {args.text}")
    log(f"System B probabilities: {progress_path.relative_to(ROOT).as_posix()}")
    if exclusion:
        log_exclusion(exclusion, log)

    audio_results, audio_folds, audio_grid, audio_predictions, audio_runs, audio_evaluations = \
        audio_run(data, log)
    results, fold_scores, seed_scores, predictions, evaluations = \
        fuse(data, audio_runs, settings, b_runs, log)
    audio_results = audio_results.round(dict.fromkeys(audio_results.columns.drop("C"), 3))
    audio_folds = audio_folds.round(3)
    audio_grid = audio_grid.round({"macro_f1": 4})
    results = results.round(dict.fromkeys(results.columns.drop(FUSION_PARAMS), 3))
    results_table = results.astype({"epochs": "Int64", "batch_size": "Int64"})
    fold_scores = fold_scores.round(3)
    chosen = {"audio_C": {key: C for key, (C, _) in audio_runs.items()},
              "system_b": {key: asdict(setting) for key, setting in settings.items()}}
    elapsed = time.perf_counter() - start

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    write_if_new(audio_grid[audio_grid["style"] == "all"].drop(columns="style"), audio_grid_path, log)
    write_if_new(audio_results, audio_cv_path, log)
    results_table.to_csv(cv_path, index=False)
    predictions.to_csv(run_dir / "predictions.csv", index=False)
    audio_predictions.to_csv(run_dir / "predictions_audio.csv", index=False)
    inputs = [INGEST_PATH, FOLDS_PATH, audio_embed.OUT_PATH, system_b.GRID_PATH, progress_path]
    config = {
        "system": "C",
        "inputs": [p.relative_to(ROOT).as_posix() for p in inputs],
        "tasks": TASKS,
        "label_sets": LABEL_SETS,
        "n_folds": N_FOLDS,
        "text": args.text,
        "audio_features": f"{audio_embed.MODEL_NAME} as given; time-mean of the last hidden state per "
                          f"{audio_embed.PIECE_S}-second piece, mean over the pieces weighted by length",
        "audio_model": f"StandardScaler + LogisticRegression(solver='lbfgs', class_weight='balanced', "
                       f"max_iter={MAX_ITER})",
        "audio_grid": AUDIO_GRID,
        "audio_selection": "highest out-of-fold macro F1 per label set and task",
        "fusion": f"{FUSION_WEIGHT} x System B probability + {1 - FUSION_WEIGHT} x audio model probability "
                  "per recording and seed; nothing fitted",
        "seeds": system_b.FINAL_SEEDS,
        "metrics": "fusion metrics computed per seed and averaged over the seeds; *_seed_std is the "
                   "standard deviation over the seeds",
        "seed_ensemble": "mean of the seeds' fused out-of-fold probabilities; used only for the ROC, "
                         "confusion matrix and recall plots and predictions.csv",
        "all_tasks": "mean of the three tasks' out-of-fold probabilities per participant",
        "chosen": chosen,
    }
    if exclusion:
        config["exclude_other_speaker"] = exclusion
    (run_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    metrics = {"results": to_json_records(results), "audio_results": to_json_records(audio_results),
               "seed_scores": to_json_records(seed_scores.round(4)), "elapsed_s": round(elapsed, 1)}
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    log("")
    log("Audio model:")
    log(audio_results.to_string(index=False))
    log("\nFusion:")
    log(results_table.to_string(index=False))
    log(f"\nTotal elapsed: {elapsed:.1f} s")
    (run_dir / "log.txt").write_text("\n".join(log.lines) + "\n", encoding="utf-8")

    plot_dir = run_dir / "plots"
    report_plots(audio_evaluations, audio_folds, plot_dir / "audio", wandb_run, key_prefix=AUDIO_PREFIX)
    report_grid(audio_grid, plot_dir / "audio", wandb_run)
    report_plots(evaluations, fold_scores, plot_dir / "fusion", wandb_run, SEED_ENSEMBLE)
    report_seeds(seed_scores, plot_dir / "fusion", wandb_run)
    if wandb_run:
        wandb_run.config.update({"chosen": chosen})
        wandb_run.log({
            "results": wandb.Table(dataframe=results),
            "fold_scores": wandb.Table(dataframe=fold_scores),
            f"{AUDIO_PREFIX}results": wandb.Table(dataframe=audio_results),
            f"{AUDIO_PREFIX}fold_scores": wandb.Table(dataframe=audio_folds),
        })
        wandb_run.finish()


if __name__ == "__main__":
    main()
