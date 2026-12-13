"""System B: fine-tuned distilbert-base-uncased on model text, one classifier per task and label set.

Cross-validation on the training split only, using the participant-level folds.
Transcripts are split into overlapping windows of at most 512 tokens (stride 128),
so nothing is truncated; a transcript's probability is the mean over its windows.
Tuning (--text manual) scores a 16-setting grid by out-of-fold macro F1 with seed 42;
--final reruns the chosen setting per task and label set with seeds 42 to 46 on any
transcript condition. "all" averages the three tasks' out-of-fold probabilities per
participant. Scores are computed per seed and averaged over the seeds; the seed
ensemble (mean of the seeds' probabilities) is used only for the ROC, confusion
matrix and recall plots and for predictions.csv. Finished runs are kept in a
progress file in cache/system_b/, so a restart skips them.

--test scores the official test split once: the chosen setting per task and label set is
trained on all training participants with seeds 42 to 46 (fresh pretrained weights per seed,
model after the last epoch) and applied to the test participants. Test probabilities per seed
are kept in cache/system_b/progress_test_<text>[_nooth].json; results go to
results/A4_test_system_b_<text>[_nooth].csv, which must not exist yet.

Usage (from the repo root):
    python src/system_b.py --time-one
    python src/system_b.py
    python src/system_b.py --final --text whisper
    python src/system_b.py --test --text whisper
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
import time
from dataclasses import asdict, dataclass, fields
from datetime import datetime
from itertools import product
from pathlib import Path
from typing import TYPE_CHECKING

os.environ["USE_HUB_KERNELS"] = "NO"

import numpy as np
import pandas as pd
import torch
import wandb
from matplotlib.figure import Figure
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding
from transformers.utils import logging as hf_logging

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
    compute_metrics,
    concat_test_probabilities,
    evaluate,
    evaluate_test_seeds,
    exclude_other_speaker,
    exclude_other_speaker_split,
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
    test_probs_path,
    test_results_path,
    to_json_records,
    transcript_styles,
    write_test_outputs,
)

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

GRID_PATH = RESULTS_DIR / "A3_system_b_grid_manual.csv"
PROGRESS_DIR = ROOT / "cache" / "system_b"

MODEL_NAME = "distilbert-base-uncased"
MAX_LENGTH = 512
STRIDE = 128
EVAL_BATCH_SIZE = 32
WEIGHT_DECAY = 0.01
WARMUP_FRACTION = 0.1
TUNING_SEED = 42
FINAL_SEEDS = [42, 43, 44, 45, 46]
DEVICE = torch.device("cuda")
EPOCH_METRICS = {
    "train_loss": "Training loss", "val_macro_f1": "Validation macro F1", "val_auc": "Validation AUC",
}


@dataclass(frozen=True)
class Setting:
    lr: float
    epochs: int
    batch_size: int


GRID = [
    Setting(lr, epochs, batch_size)
    for lr, epochs, batch_size in product([1e-5, 2e-5, 3e-5, 5e-5], [3, 5], [8, 16])
]
TIME_ONE_SETTING = Setting(2e-5, 5, 8)


@dataclass(frozen=True)
class TaskWindows:
    """Token windows of one task's transcripts; owner[i] is the frame row of window i."""
    frame: pd.DataFrame
    windows: list[dict[str, list[int]]]
    owner: np.ndarray


@dataclass(frozen=True)
class FoldResult:
    """Held-out transcript probabilities after the last epoch, per-epoch history and resource use."""
    proba: np.ndarray
    history: list[dict]
    n_train_windows: int
    epoch_seconds: list[float]
    peak_mb: float


class Progress:
    """Finished (label set, task, setting, seed) runs, saved after each one so a restart skips them."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.items: dict[str, dict] = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

    def __contains__(self, key: str) -> bool:
        return key in self.items

    def add(self, key: str, record: dict) -> None:
        self.items[key] = record
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.items), encoding="utf-8")
        tmp.replace(self.path)

    def get(self, key: str, frame: pd.DataFrame) -> tuple[np.ndarray, list[dict]]:
        record = self.items[key]
        assert record["participant_ids"] == frame["participant_id"].tolist(), \
            f"{key}: participants differ from {self.path.name}"
        return np.array(record["proba"]), record["history"]


def load_data(condition: str) -> pd.DataFrame:
    """Training transcripts with fold, labels, style and the condition's model text.

    Style always comes from the manual transcript's format and is used for evaluation only.
    """
    ingest, data = load_training()
    texts = transcripts.condition_texts(ingest, condition)
    data["text"] = (data["participant_id"] + "__" + data["task"]).map(texts)
    data["style"] = transcript_styles(data)
    return data


def load_test_data(condition: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Training and test transcripts with the condition's model text; asserts the split and the texts."""
    ingest, train = load_training()
    test = load_test(ingest, train)
    texts = transcripts.condition_texts(ingest, condition)
    for data in (train, test):
        data["text"] = (data["participant_id"] + "__" + data["task"]).map(texts)
        data["style"] = transcript_styles(data)
    assert_test_inputs(test, ["text"], f"System B text ({condition})")
    return train, test


def tokenize_task(tokenizer: PreTrainedTokenizerBase, frame: pd.DataFrame) -> TaskWindows:
    """Overlapping windows of at most 512 tokens that cover every transcript in full."""
    encoded = tokenizer(frame["text"].tolist(), max_length=MAX_LENGTH, stride=STRIDE, truncation=True,
                        return_overflowing_tokens=True)
    windows = [{"input_ids": ids, "attention_mask": mask}
               for ids, mask in zip(encoded["input_ids"], encoded["attention_mask"])]
    return TaskWindows(frame, windows, np.array(encoded["overflow_to_sample_mapping"]))


def setting_text(setting: Setting) -> str:
    return f"lr={setting.lr:g}, epochs={setting.epochs}, batch_size={setting.batch_size}"


def setting_columns(setting: Setting | None) -> dict[str, object]:
    """Setting values as written into the metric rows; None for the "all" combination."""
    return asdict(setting) if setting else {f.name: None for f in fields(Setting)}


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def free_gpu() -> None:
    gc.collect()
    torch.cuda.empty_cache()


def linear_warmup(optimizer: torch.optim.Optimizer, total_steps: int) -> torch.optim.lr_scheduler.LambdaLR:
    """Linear rise over the first 10% of steps, then linear decay to zero."""
    warmup = int(WARMUP_FRACTION * total_steps)

    def factor(step: int) -> float:
        if step < warmup:
            return step / warmup
        return max(0.0, (total_steps - step) / max(1, total_steps - warmup))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def mean_by_owner(window_proba: np.ndarray, owner: np.ndarray, n: int) -> np.ndarray:
    """Mean window probability per transcript."""
    sums = np.zeros((n, window_proba.shape[1]))
    np.add.at(sums, owner, window_proba)
    return sums / np.bincount(owner, minlength=n)[:, np.newaxis]


@torch.no_grad()
def predict_windows(
    model: torch.nn.Module, data: list[dict[str, list[int]]], collator: DataCollatorWithPadding
) -> np.ndarray:
    model.eval()
    proba = []
    for batch in DataLoader(data, batch_size=EVAL_BATCH_SIZE, collate_fn=collator):
        batch = {k: v.to(DEVICE) for k, v in batch.items()}
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(**batch).logits
        proba.append(torch.softmax(logits.float(), dim=-1).cpu().numpy())
    return np.concatenate(proba)


def train_fold(
    tw: TaskWindows,
    labels: np.ndarray,
    classes: np.ndarray,
    held_out: np.ndarray,
    setting: Setting,
    seed: int,
    collator: DataCollatorWithPadding,
) -> FoldResult:
    """Fine-tune on the other folds' windows; the held-out transcripts are scored after every epoch.

    Class weights, n_transcripts / (n_classes * class_count), come from this fold's training
    transcripts, so a transcript counts once however many windows it has.
    """
    seed_everything(seed)
    torch.cuda.reset_peak_memory_stats()
    in_val = held_out[tw.owner]
    train_ids = np.flatnonzero(~in_val)
    train_data = [{**tw.windows[i], "labels": int(labels[tw.owner[i]])} for i in train_ids]
    val_data = [tw.windows[i] for i in np.flatnonzero(in_val)]
    val_rows = np.flatnonzero(held_out)
    val_owner = np.searchsorted(val_rows, tw.owner[in_val])
    y_val = classes[labels[val_rows]]

    train_rows = np.flatnonzero(~held_out)
    counts = np.bincount(labels[train_rows], minlength=len(classes))
    assert (counts > 0).all(), "class missing from the training transcripts"
    weights = torch.tensor(len(train_rows) / (len(classes) * counts), dtype=torch.float32, device=DEVICE)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=len(classes), dtype=torch.float32
    ).to(DEVICE)
    loader = DataLoader(train_data, batch_size=setting.batch_size, shuffle=True, collate_fn=collator,
                        generator=torch.Generator().manual_seed(seed))
    optimizer = torch.optim.AdamW(model.parameters(), lr=setting.lr, weight_decay=WEIGHT_DECAY)
    scheduler = linear_warmup(optimizer, setting.epochs * len(loader))
    scaler = torch.amp.GradScaler("cuda")
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights)

    history, epoch_seconds = [], []
    for epoch in range(1, setting.epochs + 1):
        start = time.perf_counter()
        model.train()
        losses = []
        for batch in loader:
            batch = {k: v.to(DEVICE) for k, v in batch.items()}
            targets = batch.pop("labels")
            with torch.autocast("cuda", dtype=torch.float16):
                loss = loss_fn(model(**batch).logits.float(), targets)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            losses.append(loss.item())
        proba = mean_by_owner(predict_windows(model, val_data, collator), val_owner, len(val_rows))
        epoch_seconds.append(time.perf_counter() - start)
        scores = compute_metrics(y_val, proba, classes)
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)),
                        "val_macro_f1": scores["macro_f1"], "val_auc": scores["auc"]})

    peak_mb = torch.cuda.max_memory_allocated() / 2**20
    del model, optimizer, scheduler, scaler, loss_fn, weights
    free_gpu()
    return FoldResult(proba, history, len(train_ids), epoch_seconds, peak_mb)


def train_full(
    train_tw: TaskWindows,
    test_tw: TaskWindows,
    labels: np.ndarray,
    classes: np.ndarray,
    setting: Setting,
    seed: int,
    collator: DataCollatorWithPadding,
) -> dict:
    """Fine-tunes fresh pretrained weights on all training windows; scores the test transcripts once.

    Same training as train_fold, but nothing is scored during training and the test split is
    scored only after the last epoch. labels index classes per training transcript; class weights
    come from the training transcripts.
    """
    seed_everything(seed)
    torch.cuda.reset_peak_memory_stats()
    train_data = [{**window, "labels": int(labels[owner])}
                  for window, owner in zip(train_tw.windows, train_tw.owner, strict=True)]
    counts = np.bincount(labels, minlength=len(classes))
    assert (counts > 0).all(), "class missing from the training transcripts"
    weights = torch.tensor(len(labels) / (len(classes) * counts), dtype=torch.float32, device=DEVICE)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=len(classes), dtype=torch.float32
    ).to(DEVICE)
    loader = DataLoader(train_data, batch_size=setting.batch_size, shuffle=True, collate_fn=collator,
                        generator=torch.Generator().manual_seed(seed))
    optimizer = torch.optim.AdamW(model.parameters(), lr=setting.lr, weight_decay=WEIGHT_DECAY)
    scheduler = linear_warmup(optimizer, setting.epochs * len(loader))
    scaler = torch.amp.GradScaler("cuda")
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights)

    history = []
    for epoch in range(1, setting.epochs + 1):
        model.train()
        losses = []
        for batch in loader:
            batch = {k: v.to(DEVICE) for k, v in batch.items()}
            targets = batch.pop("labels")
            with torch.autocast("cuda", dtype=torch.float16):
                loss = loss_fn(model(**batch).logits.float(), targets)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            losses.append(loss.item())
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses))})
    proba = mean_by_owner(predict_windows(model, test_tw.windows, collator), test_tw.owner, len(test_tw.frame))

    del model, optimizer, scheduler, scaler, loss_fn, weights
    free_gpu()
    return {"participant_ids": test_tw.frame["participant_id"].tolist(),
            "n_train_transcripts": len(train_tw.frame), "proba": proba.tolist(), "history": history}


def run_item(
    tw: TaskWindows,
    label_col: str,
    classes: np.ndarray,
    setting: Setting,
    seed: int,
    collator: DataCollatorWithPadding,
) -> dict:
    """Out-of-fold probabilities and per-epoch history over all folds for one setting and seed."""
    frame = tw.frame
    labels = np.searchsorted(classes, frame[label_col].to_numpy())
    folds = frame["fold"].to_numpy()
    proba = np.zeros((len(frame), len(classes)))
    history = []
    for k in range(N_FOLDS):
        held_out = folds == k
        result = train_fold(tw, labels, classes, held_out, setting, seed, collator)
        proba[held_out] = result.proba
        history += [{"fold": k, **h} for h in result.history]
    return {"participant_ids": frame["participant_id"].tolist(), "proba": proba.tolist(), "history": history}


def run_seed(
    progress: Progress,
    tw: TaskWindows,
    label_set: str,
    task: str,
    classes: np.ndarray,
    setting: Setting,
    seed: int,
    collator: DataCollatorWithPadding,
    log: RunLog,
) -> tuple[np.ndarray, list[dict]]:
    """One setting and seed over all folds; taken from the progress file when already finished."""
    key = f"{label_set}/{task}/{setting_text(setting)}/seed={seed}"
    resumed = key in progress
    if not resumed:
        progress.add(key, run_item(tw, LABEL_SETS[label_set], classes, setting, seed, collator))
    proba, history = progress.get(key, tw.frame)
    f1 = macro_f1(tw.frame[LABEL_SETS[label_set]].to_numpy(), proba, classes)
    log(f"{label_set} {task} {setting_text(setting)}, seed {seed}: OOF macro F1 {f1:.3f}"
        + (" (from progress file)" if resumed else ""))
    return proba, history


def tune(
    data: pd.DataFrame,
    windows: dict[str, TaskWindows],
    progress: Progress,
    collator: DataCollatorWithPadding,
    log: RunLog,
) -> tuple[dict[str, tuple[Setting, np.ndarray]], pd.DataFrame, list[dict]]:
    """Grid search with seed 42; the highest out-of-fold macro F1 per label set and task is chosen."""
    runs, grid_rows, histories = {}, [], []
    for label_set, label_col in LABEL_SETS.items():
        classes = np.sort(data[label_col].unique())
        for task in TASKS:
            tw = windows[task]
            y = tw.frame[label_col].to_numpy()
            masks = style_masks(tw.frame)
            best: tuple[Setting, float, np.ndarray, list[dict]] | None = None
            for setting in GRID:
                proba, history = run_seed(progress, tw, label_set, task, classes, setting, TUNING_SEED,
                                          collator, log)
                f1 = macro_f1(y, proba, classes)
                grid_rows += [
                    {"label_set": label_set, "task": task, "style": style, **asdict(setting),
                     "macro_f1": macro_f1(y[mask], proba[mask], classes)}
                    for style, mask in masks.items()
                ]
                if best is None or f1 > best[1]:
                    best = (setting, f1, proba, history)
            setting, _, proba, history = best
            runs[f"{label_set}/{task}"] = (setting, proba[np.newaxis])
            histories += [{"label_set": label_set, "task": task, "seed": TUNING_SEED, **h} for h in history]

    grid = pd.DataFrame(grid_rows)
    grid["chosen"] = [
        Setting(r.lr, r.epochs, r.batch_size) == runs[f"{r.label_set}/{r.task}"][0] for r in grid.itertuples()
    ]
    return runs, grid, histories


def read_chosen() -> dict[str, Setting]:
    """Chosen setting per label set and task from the manual tuning grid."""
    assert GRID_PATH.exists(), f"{GRID_PATH.relative_to(ROOT).as_posix()} not found; run the tuning first"
    grid = pd.read_csv(GRID_PATH)
    rows = grid[grid["chosen"]]
    chosen = {f"{r.label_set}/{r.task}": Setting(float(r.lr), int(r.epochs), int(r.batch_size))
              for r in rows.itertuples()}
    expected = {f"{label_set}/{task}" for label_set in LABEL_SETS for task in TASKS}
    assert len(rows) == len(expected) and chosen.keys() == expected, \
        f"{GRID_PATH.name} needs exactly one chosen setting per label set and task"
    return chosen


def final_runs(
    data: pd.DataFrame,
    windows: dict[str, TaskWindows],
    chosen: dict[str, Setting],
    progress: Progress,
    collator: DataCollatorWithPadding,
    log: RunLog,
) -> tuple[dict[str, tuple[Setting, np.ndarray]], list[dict]]:
    """The chosen setting per label set and task with seeds 42 to 46."""
    runs, histories = {}, []
    for label_set, label_col in LABEL_SETS.items():
        classes = np.sort(data[label_col].unique())
        for task in TASKS:
            setting = chosen[f"{label_set}/{task}"]
            seed_probas = []
            for seed in FINAL_SEEDS:
                proba, history = run_seed(progress, windows[task], label_set, task, classes, setting, seed,
                                          collator, log)
                seed_probas.append(proba)
                histories += [{"label_set": label_set, "task": task, "seed": seed, **h} for h in history]
            runs[f"{label_set}/{task}"] = (setting, np.array(seed_probas))
    return runs, histories


def test_runs(
    train_windows: dict[str, TaskWindows],
    test_windows: dict[str, TaskWindows],
    chosen: dict[str, Setting],
    progress: Progress,
    collator: DataCollatorWithPadding,
    log: RunLog,
) -> tuple[dict[str, tuple[Setting, np.ndarray]], list[dict]]:
    """Test probabilities of the chosen setting per label set and task, seeds 42 to 46, resumable."""
    runs, histories = {}, []
    for label_set, label_col in LABEL_SETS.items():
        for task in TASKS:
            train_tw, test_tw = train_windows[task], test_windows[task]
            classes = np.sort(train_tw.frame[label_col].unique())
            labels = np.searchsorted(classes, train_tw.frame[label_col].to_numpy())
            setting = chosen[f"{label_set}/{task}"]
            seed_probas = []
            for seed in FINAL_SEEDS:
                key = f"{label_set}/{task}/{setting_text(setting)}/seed={seed}"
                resumed = key in progress
                if not resumed:
                    progress.add(key, train_full(train_tw, test_tw, labels, classes, setting, seed, collator))
                assert progress.items[key]["n_train_transcripts"] == len(train_tw.frame), \
                    f"{key}: training transcripts differ from {progress.path.name}"
                proba, history = progress.get(key, test_tw.frame)
                assert proba.shape == (len(test_tw.frame), len(classes)) and np.isfinite(proba).all(), \
                    f"{key}: incomplete test probabilities"
                f1 = macro_f1(test_tw.frame[label_col].to_numpy(), proba, classes)
                log(f"{label_set} {task} {setting_text(setting)}, seed {seed}: test macro F1 {f1:.3f}"
                    + (" (from progress file)" if resumed else ""))
                seed_probas.append(proba)
                histories += [{"label_set": label_set, "task": task, "seed": seed, **h} for h in history]
            runs[f"{label_set}/{task}"] = (setting, np.array(seed_probas))
    return runs, histories


def summarise_test(
    test_windows: dict[str, TaskWindows], runs: dict[str, tuple[Setting, np.ndarray]], log: RunLog
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[Evaluation]]:
    """Test scores per task and for "all", computed per seed and averaged over the seeds.

    Returns the averaged metric rows, macro F1 and AUC per seed, the per-participant test
    probabilities (per seed and seed ensemble) and the seed ensemble's evaluations (plots only).
    """
    seed_rows, probabilities, evaluations = [], [], []
    for label_set, label_col in LABEL_SETS.items():
        frames = [test_windows[task].frame for task in TASKS]
        classes = np.sort(frames[0][label_col].unique())
        for other in frames[1:]:
            assert other["participant_id"].equals(frames[0]["participant_id"]), "task frames not aligned"
        entries = [(task, *runs[f"{label_set}/{task}"]) for task in TASKS]
        entries.append(("all", None, np.mean([p for *_, p in entries], axis=0)))
        for task, setting, seed_probas in entries:
            y = frames[0][label_col].to_numpy()
            rows, evals, f1s = evaluate_test_seeds(label_set, task, setting_columns(setting), frames[0], y,
                                                   seed_probas, FINAL_SEEDS, classes)
            seed_rows += rows
            evaluations += evals
            probabilities += seed_test_probabilities(label_set, task, frames[0], y, seed_probas, FINAL_SEEDS,
                                                     classes)
            log(f"{label_set} {task}: {setting_text(setting) if setting else 'mean of the three tasks'}, "
                f"test macro F1 {np.mean(f1s):.3f}, sd {np.std(f1s, ddof=1):.3f} over {len(f1s)} seeds")
    per_seed = pd.DataFrame(seed_rows)
    averaged = mean_over_seeds(per_seed, [*setting_columns(None), "n_participants"])
    return (averaged, per_seed[[*METRIC_KEYS, "seed", "macro_f1", "auc"]],
            concat_test_probabilities(probabilities), evaluations)


def main_test(args: argparse.Namespace, name: str) -> None:
    """--test: one scoring of the official test split; refuses to overwrite its results file."""
    results_path = test_results_path("system_b", name)
    probs_path = test_probs_path("system_b", name)
    refuse_existing([results_path, probs_path])
    start = time.perf_counter()
    chosen = read_chosen()
    train, test = load_test_data(args.text)
    exclusion = None
    if args.exclude_other_speaker:
        train, test, exclusion = exclude_other_speaker_split(train, test)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    collator = DataCollatorWithPadding(tokenizer)
    train_windows = {task: tokenize_task(tokenizer, task_frame(train, task)) for task in TASKS}
    test_windows = {task: tokenize_task(tokenizer, task_frame(test, task)) for task in TASKS}

    progress = Progress(PROGRESS_DIR / f"progress_test_{name}.json")
    run_dir = RUNS_DIR / f"SpeechCI_SystemB_test_{name}_{datetime.now():%Y%m%d_%H%M%S}"
    run_dir.mkdir(parents=True)
    wandb_run = None if args.no_wandb else start_wandb(run_dir.name, {
        "split": "test", "text": args.text, "model": MODEL_NAME, "seeds": FINAL_SEEDS,
    }, tags=[TEST_TAG])
    log = RunLog()
    log(f"Run folder: {run_dir.relative_to(ROOT).as_posix()}")
    log(f"Training: {train['participant_id'].nunique()} participants, {len(train)} transcripts, "
        f"{sum(len(tw.windows) for tw in train_windows.values())} windows; "
        f"test: {test['participant_id'].nunique()} participants, {len(test)} transcripts, "
        f"{sum(len(tw.windows) for tw in test_windows.values())} windows; text {args.text}")
    log(f"Progress file: {progress.path.relative_to(ROOT).as_posix()}, {len(progress.items)} finished runs")
    if exclusion:
        log_split_exclusion(exclusion, log)

    runs, histories = test_runs(train_windows, test_windows, chosen, progress, collator, log)
    log("")
    results, seed_scores, probabilities, evaluations = summarise_test(test_windows, runs, log)
    results = results.round(dict.fromkeys(results.columns.drop(["lr", "epochs", "batch_size"]), 3))
    results_table = results.astype({"epochs": "Int64", "batch_size": "Int64"})
    history = pd.DataFrame(histories).round(4)
    chosen_settings = {key: asdict(setting) for key, (setting, _) in runs.items()}
    elapsed = time.perf_counter() - start

    write_test_outputs([(results_table, results_path), (probabilities, probs_path)])
    log(f"Saved {results_path.relative_to(ROOT).as_posix()} and {probs_path.relative_to(ROOT).as_posix()}")
    inputs = [INGEST_PATH, FOLDS_PATH, GRID_PATH]
    if args.text in transcripts.ASR_DIRS:
        inputs.append(transcripts.ASR_DIRS[args.text])
    config = {
        "system": "B",
        "split": "test",
        "inputs": [p.relative_to(ROOT).as_posix() for p in inputs],
        "progress_file": progress.path.relative_to(ROOT).as_posix(),
        "test_probabilities": probs_path.relative_to(ROOT).as_posix(),
        "tasks": TASKS,
        "label_sets": LABEL_SETS,
        "text": args.text,
        "model": f"AutoModelForSequenceClassification({MODEL_NAME}), fresh pretrained weights per seed",
        "use_hub_kernels": os.environ["USE_HUB_KERNELS"],
        "windows": {"max_length": MAX_LENGTH, "stride": STRIDE,
                    "transcript_proba": "mean of the window probabilities"},
        "training": {
            "data": "all training participants of the task",
            "loss": "cross-entropy, class weights n_transcripts / (n_classes * class_count) "
                    "over the training transcripts",
            "optimizer": "AdamW",
            "weight_decay": WEIGHT_DECAY,
            "schedule": f"linear, {WARMUP_FRACTION:.0%} warm-up",
            "precision": "fp16 autocast with GradScaler",
            "padding": "dynamic per batch",
            "eval_batch_size": EVAL_BATCH_SIZE,
            "model_used": "after the last epoch; the test split is scored once, after training",
        },
        "selection": f"settings chosen on manual transcripts in {GRID_PATH.name} (out-of-fold macro F1, "
                     f"seed {TUNING_SEED}); nothing chosen on the test split",
        "seeds": FINAL_SEEDS,
        "metrics": "computed per seed and averaged over the seeds; *_seed_std is the standard deviation "
                   "over the seeds",
        "seed_ensemble": "mean of the seeds' test probabilities; used only for the ROC, confusion matrix "
                         "and recall plots",
        "all_tasks": "mean of the three tasks' test probabilities per participant",
        "n_participants": {"train": int(train["participant_id"].nunique()),
                           "test": int(test["participant_id"].nunique())},
        "chosen": chosen_settings,
    }
    if exclusion:
        config["exclude_other_speaker"] = exclusion
    (run_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    metrics = {"results": to_json_records(results), "seed_scores": to_json_records(seed_scores.round(4)),
               "train_loss_history": to_json_records(history), "elapsed_s": round(elapsed, 1)}
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    log("")
    log(results_table.to_string(index=False))
    log(f"\nTotal elapsed: {elapsed:.1f} s")
    (run_dir / "log.txt").write_text("\n".join(log.lines) + "\n", encoding="utf-8")

    plot_dir = run_dir / "plots"
    report_plots(evaluations, None, plot_dir, wandb_run, SEED_ENSEMBLE)
    report_seeds(seed_scores, plot_dir, wandb_run)
    if wandb_run:
        wandb_run.config.update({"chosen": chosen_settings})
        wandb_run.log({"results": wandb.Table(dataframe=results)})
        wandb_run.finish()


def summarise(
    data: pd.DataFrame,
    windows: dict[str, TaskWindows],
    runs: dict[str, tuple[Setting, np.ndarray]],
    seeds: list[int],
    log: RunLog,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, list[Evaluation]]:
    """Scores per task and for "all", computed per seed and averaged over the seeds.

    Returns the averaged metric rows, per-fold scores averaged over the seeds, macro F1 and AUC
    per seed, and the seed ensemble's predictions and evaluations (for plots only).
    """
    seed_rows, seed_folds, predictions, evaluations = [], [], [], []
    for label_set, label_col in LABEL_SETS.items():
        classes = np.sort(data[label_col].unique())
        entries = [(task, *runs[f"{label_set}/{task}"], windows[task].frame) for task in TASKS]
        frame = entries[0][3]
        for *_, other in entries[1:]:
            assert other["participant_id"].equals(frame["participant_id"]), "task frames not aligned"
        entries.append(("all", None, np.mean([p for _, _, p, _ in entries], axis=0), frame))

        for task, setting, seed_probas, task_rows in entries:
            y = task_rows[label_col].to_numpy()
            params = setting_columns(setting)
            for seed, proba in zip(seeds, seed_probas):
                rows, fold_rows, _ = evaluate(label_set, task, params, task_rows, y, proba, classes)
                seed_rows += [{**row, "seed": seed} for row in rows]
                seed_folds += [{**row, "seed": seed} for row in fold_rows]
            ensemble = seed_probas.mean(axis=0)
            evaluations += [Evaluation(label_set, task, style, y[mask], ensemble[mask], classes)
                            for style, mask in style_masks(task_rows).items()]
            predictions.append(prediction_frame(label_set, task, task_rows, y, ensemble, classes))
            f1s = [macro_f1(y, proba, classes) for proba in seed_probas]
            spread = f", sd {np.std(f1s, ddof=1):.3f} over {len(seeds)} seeds" if len(seeds) > 1 else ""
            log(f"{label_set} {task}: {setting_text(setting) if setting else 'mean of the three tasks'}, "
                f"OOF macro F1 {np.mean(f1s):.3f}{spread}")

    per_seed = pd.DataFrame(seed_rows)
    fold_scores = pd.DataFrame(seed_folds).groupby([*METRIC_KEYS, "fold"], sort=False).agg(
        n_participants=("n_participants", "first"), macro_f1=("macro_f1", "mean"), auc=("auc", "mean"),
    ).reset_index()
    averaged = mean_over_seeds(per_seed, [*setting_columns(None), "n_participants"])
    return (averaged, fold_scores, per_seed[[*METRIC_KEYS, "seed", "macro_f1", "auc"]],
            pd.concat(predictions, ignore_index=True), evaluations)


def time_one(windows: dict[str, TaskWindows], collator: DataCollatorWithPadding) -> None:
    """Time one setting on binary, fold 0, once per task; writes nothing."""
    seconds = {}
    for task in TASKS:
        tw = windows[task]
        classes = np.sort(tw.frame["label_binary"].unique())
        labels = np.searchsorted(classes, tw.frame["label_binary"].to_numpy())
        result = train_fold(tw, labels, classes, tw.frame["fold"].to_numpy() == 0, TIME_ONE_SETTING,
                            TUNING_SEED, collator)
        seconds[task] = float(np.mean(result.epoch_seconds))
        print(f"{task}: {seconds[task]:.1f} s per epoch, peak GPU memory {result.peak_mb:.0f} MB, "
              f"{result.n_train_windows} training windows")

    epoch_all_tasks = sum(seconds.values())
    grid_s = epoch_all_tasks * sum(s.epochs for s in GRID) * N_FOLDS * len(LABEL_SETS)
    final_s = epoch_all_tasks * TIME_ONE_SETTING.epochs * len(FINAL_SEEDS) * N_FOLDS * len(LABEL_SETS)
    print(f"Projected grid ({len(GRID)} settings x {N_FOLDS} folds x {len(TASKS)} tasks x "
          f"{len(LABEL_SETS)} label sets, scaled by epochs): {grid_s / 3600:.1f} h")
    print(f"Projected final runs ({len(FINAL_SEEDS)} seeds x {N_FOLDS} folds x {len(TASKS)} tasks x "
          f"{len(LABEL_SETS)} label sets, {TIME_ONE_SETTING.epochs} epochs): {final_s / 3600:.1f} h")


def epochs_png(history: pd.DataFrame, title: str, path: Path) -> None:
    fig = Figure(figsize=(13, 3.5))
    axes = fig.subplots(1, len(EPOCH_METRICS))
    for ax, (metric, label) in zip(axes, EPOCH_METRICS.items()):
        for (seed, fold), group in history.groupby(["seed", "fold"]):
            ax.plot(group["epoch"], group[metric], marker="o", label=f"seed {seed}, fold {fold}")
        ax.set(xlabel="Epoch", ylabel=label, title=label)
    axes[-1].legend(fontsize="xx-small", loc="center left", bbox_to_anchor=(1, 0.5))
    fig.suptitle(title)
    save_figure(fig, path)


def report_epochs(history: pd.DataFrame, plot_dir: Path, wandb_run: wandb.sdk.wandb_run.Run | None) -> None:
    """Training loss and validation macro F1 and AUC per epoch for every fold and seed."""
    for (label_set, task), subset in history.groupby(["label_set", "task"], sort=False):
        title = f"{label_set}, {task}"
        epochs_png(subset, f"Per-epoch curves: {title}", plot_dir / label_set / task / "epochs.png")
        if wandb_run is None:
            continue
        curves = subset.groupby(["seed", "fold"])
        wandb_run.log({
            f"{label_set}/{task}/epoch_{metric}": wandb.plot.line_series(
                xs=sorted(subset["epoch"].unique()),
                ys=[group.sort_values("epoch")[metric].tolist() for _, group in curves],
                keys=[f"seed {seed}, fold {fold}" for (seed, fold), _ in curves],
                title=f"{label}: {title}",
                xname="epoch",
            )
            for metric, label in EPOCH_METRICS.items()
        })
    if wandb_run is not None:
        wandb_run.log({"epoch_history": wandb.Table(dataframe=history)})


def grid_png(grid: pd.DataFrame, title: str, path: Path) -> None:
    fig = Figure(figsize=(6, 4))
    ax = fig.subplots()
    for (epochs, batch_size), group in grid.groupby(["epochs", "batch_size"]):
        ax.plot(group["lr"], group["macro_f1"], marker="o", label=f"{epochs} epochs, batch {batch_size}")
    ax.set_xscale("log")
    ax.set(xlabel="Learning rate", ylabel="Out-of-fold macro F1", title=title)
    ax.legend()
    save_figure(fig, path)


def report_grid(grid: pd.DataFrame, plot_dir: Path, wandb_run: wandb.sdk.wandb_run.Run | None) -> None:
    """Macro F1 against learning rate for each epochs and batch size pair, per label set, task and style."""
    for (label_set, task, style), subset in grid.groupby(["label_set", "task", "style"], sort=False):
        title = f"{label_set}, {task}, {style}"
        grid_png(subset, f"Grid: {title}", plot_dir / label_set / task / style / "grid_macro_f1_vs_lr.png")
        if wandb_run is None:
            continue
        combos = subset.groupby(["epochs", "batch_size"])
        wandb_run.log({f"{label_set}/{task}/{style}/grid_macro_f1_vs_lr": wandb.plot.line_series(
            xs=sorted(subset["lr"].unique()),
            ys=[group.sort_values("lr")["macro_f1"].tolist() for _, group in combos],
            keys=[f"{epochs} epochs, batch {batch_size}" for (epochs, batch_size), _ in combos],
            title=f"Grid macro F1 vs learning rate: {title}",
            xname="lr",
        )})
    if wandb_run is not None:
        wandb_run.log({"grid": wandb.Table(dataframe=grid)})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--text", choices=transcripts.CONDITIONS, default="manual",
                        help="transcript condition the model reads")
    parser.add_argument("--time-one", action="store_true",
                        help="time one setting on binary, fold 0, once per task; write nothing")
    parser.add_argument("--final", action="store_true",
                        help="run the chosen setting per task and label set with seeds 42 to 46")
    parser.add_argument("--exclude-other-speaker", action="store_true",
                        help="drop participants with another speaker in any manual transcript; "
                             "--final or --test only")
    parser.add_argument("--test", action="store_true",
                        help="score the official test split once (chosen settings, seeds 42 to 46, trained "
                             "on all training participants); writes results/A4_test_system_b_<text>"
                             "[_nooth].csv and stops if it exists")
    parser.add_argument("--no-wandb", action="store_true", help="disable Weights & Biases logging")
    args = parser.parse_args()
    if args.time_one and args.final:
        parser.error("--time-one and --final cannot be combined")
    if args.test and (args.time_one or args.final):
        parser.error("--test cannot be combined with --time-one or --final")
    if args.exclude_other_speaker and not (args.final or args.test):
        parser.error("--exclude-other-speaker runs only with --final or --test")
    if not (args.time_one or args.final or args.test) and args.text != "manual":
        parser.error("tuning runs only with --text manual; use --final for the ASR conditions")
    if args.test:
        name = f"{args.text}_nooth" if args.exclude_other_speaker else args.text
        refuse_existing([test_results_path("system_b", name), test_probs_path("system_b", name)])
    assert torch.cuda.is_available(), "System B needs a CUDA GPU"
    hf_logging.set_verbosity_error()
    if args.test:
        main_test(args, name)
        return

    start = time.perf_counter()
    chosen = read_chosen() if args.final else None
    data = load_data(args.text)
    exclusion = None
    if args.exclude_other_speaker:
        data, exclusion = exclude_other_speaker(data)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    collator = DataCollatorWithPadding(tokenizer)
    windows = {task: tokenize_task(tokenizer, task_frame(data, task)) for task in TASKS}
    if args.time_one:
        time_one(windows, collator)
        return

    mode = "final" if args.final else "grid"
    seeds = FINAL_SEEDS if args.final else [TUNING_SEED]
    name = f"{args.text}_nooth" if args.exclude_other_speaker else args.text
    cv_path = RESULTS_DIR / f"A3_system_b_cv_{name}.csv"
    progress = Progress(PROGRESS_DIR / f"progress_{mode}_{name}.json")
    run_dir = RUNS_DIR / f"SpeechCI_SystemB_all_{name}_{datetime.now():%Y%m%d_%H%M%S}"
    run_dir.mkdir(parents=True)
    wandb_run = None if args.no_wandb else start_wandb(run_dir.name, {
        "mode": mode, "text": args.text, "model": MODEL_NAME, "grid": [asdict(s) for s in GRID],
        "seeds": seeds,
    })
    log = RunLog()
    log(f"Run folder: {run_dir.relative_to(ROOT).as_posix()}")
    log(f"{data['participant_id'].nunique()} participants, {len(data)} transcripts, "
        f"{sum(len(tw.windows) for tw in windows.values())} windows, mode {mode}, text {args.text}")
    log(f"Progress file: {progress.path.relative_to(ROOT).as_posix()}, {len(progress.items)} finished runs")
    if exclusion:
        log_exclusion(exclusion, log)

    if args.final:
        runs, histories = final_runs(data, windows, chosen, progress, collator, log)
    else:
        runs, grid, histories = tune(data, windows, progress, collator, log)
    results, fold_scores, seed_scores, predictions, evaluations = summarise(data, windows, runs, seeds, log)
    results = results.round(dict.fromkeys(results.columns.drop(["lr", "epochs", "batch_size"]), 3))
    results_table = results.astype({"epochs": "Int64", "batch_size": "Int64"})
    fold_scores = fold_scores.round(3)
    history = pd.DataFrame(histories).round(4)
    chosen_settings = {key: asdict(setting) for key, (setting, _) in runs.items()}
    elapsed = time.perf_counter() - start

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if args.final:
        results_table.to_csv(cv_path, index=False)
    else:
        grid_all = grid[grid["style"] == "all"].drop(columns="style")
        grid_all.round({"macro_f1": 4}).to_csv(GRID_PATH, index=False)
    predictions.to_csv(run_dir / "predictions.csv", index=False)
    inputs = [INGEST_PATH, FOLDS_PATH]
    if args.text in transcripts.ASR_DIRS:
        inputs.append(transcripts.ASR_DIRS[args.text])
    if args.final:
        inputs.append(GRID_PATH)
    config = {
        "system": "B",
        "mode": mode,
        "inputs": [p.relative_to(ROOT).as_posix() for p in inputs],
        "tasks": TASKS,
        "label_sets": LABEL_SETS,
        "n_folds": N_FOLDS,
        "text": args.text,
        "model": f"AutoModelForSequenceClassification({MODEL_NAME})",
        "use_hub_kernels": os.environ["USE_HUB_KERNELS"],
        "windows": {"max_length": MAX_LENGTH, "stride": STRIDE,
                    "transcript_proba": "mean of the window probabilities"},
        "training": {
            "loss": "cross-entropy, class weights n_transcripts / (n_classes * class_count) "
                    "over the training transcripts of each fold",
            "optimizer": "AdamW",
            "weight_decay": WEIGHT_DECAY,
            "schedule": f"linear, {WARMUP_FRACTION:.0%} warm-up",
            "precision": "fp16 autocast with GradScaler",
            "padding": "dynamic per batch",
            "eval_batch_size": EVAL_BATCH_SIZE,
            "model_used": "after the last epoch; per-epoch validation is logged only",
        },
        "grid": [asdict(s) for s in GRID],
        "selection": f"highest out-of-fold macro F1 per label set and task, seed {TUNING_SEED}, manual text",
        "seeds": seeds,
        "metrics": "computed per seed and averaged over the seeds; *_seed_std is the standard deviation "
                   "over the seeds",
        "seed_ensemble": "mean of the seeds' out-of-fold probabilities; used only for the ROC, confusion "
                         "matrix and recall plots and predictions.csv",
        "all_tasks": "mean of the three tasks' out-of-fold probabilities per participant",
        "chosen": chosen_settings,
    }
    if exclusion:
        config["exclude_other_speaker"] = exclusion
    (run_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    metrics = {"results": to_json_records(results), "epoch_history": to_json_records(history),
               "elapsed_s": round(elapsed, 1)}
    if args.final:
        metrics["seed_scores"] = to_json_records(seed_scores.round(4))
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    log("")
    log(results_table.to_string(index=False))
    log(f"\nTotal elapsed: {elapsed:.1f} s")
    (run_dir / "log.txt").write_text("\n".join(log.lines) + "\n", encoding="utf-8")

    plot_dir = run_dir / "plots"
    report_plots(evaluations, fold_scores, plot_dir, wandb_run, SEED_ENSEMBLE if args.final else None)
    report_epochs(history, plot_dir, wandb_run)
    if args.final:
        report_seeds(seed_scores, plot_dir, wandb_run)
    else:
        report_grid(grid.round({"macro_f1": 4}), plot_dir, wandb_run)
    if wandb_run:
        wandb_run.config.update({"chosen": chosen_settings})
        wandb_run.log({
            "results": wandb.Table(dataframe=results),
            "fold_scores": wandb.Table(dataframe=fold_scores),
        })
        wandb_run.finish()


if __name__ == "__main__":
    main()
