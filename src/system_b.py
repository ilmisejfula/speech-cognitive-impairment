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

Usage (from the repo root):
    python src/system_b.py --time-one
    python src/system_b.py
    python src/system_b.py --final --text whisper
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
    EXPECTED_CLASSES,
    EXPECTED_PARTICIPANTS,
    EXPECTED_ROWS,
    FOLDS_PATH,
    INGEST_COLUMNS,
    INGEST_PATH,
    LABEL_SETS,
    N_FOLDS,
    RESULTS_DIR,
    ROOT,
    RUNS_DIR,
    TASKS,
    Evaluation,
    RunLog,
    compute_metrics,
    evaluate,
    exclude_other_speaker,
    log_exclusion,
    macro_f1,
    prediction_frame,
    report_plots,
    save_figure,
    start_wandb,
    style_masks,
    task_frame,
    to_json_records,
)

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

GRID_PATH = RESULTS_DIR / "A3_system_b_grid_manual.csv"
PROGRESS_DIR = ROOT / "cache" / "system_b"
SEED_ENSEMBLE = "seed ensemble"
METRIC_KEYS = ["label_set", "task", "style"]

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
    ingest = pd.read_csv(INGEST_PATH, usecols=INGEST_COLUMNS)
    folds = pd.read_csv(FOLDS_PATH, usecols=["participant_id", "fold"])
    data = ingest.merge(folds, on="participant_id", how="inner", validate="m:1").reset_index(drop=True)

    is_train = ingest["split"].astype(str).str.strip().str.lower() == "train"
    test_ids = set(ingest.loc[~is_train, "participant_id"])
    assert data["participant_id"].nunique() == EXPECTED_PARTICIPANTS, \
        f"{data['participant_id'].nunique()} participants, expected {EXPECTED_PARTICIPANTS}"
    assert len(data) == EXPECTED_ROWS, f"{len(data)} rows, expected {EXPECTED_ROWS}"
    assert not set(data["participant_id"]) & test_ids, "test participant in folds"
    assert (data.groupby("participant_id")["fold"].nunique() == 1).all(), "participant in several folds"
    for label_set, label_col in LABEL_SETS.items():
        found = set(data[label_col].unique())
        assert found == EXPECTED_CLASSES[label_set], f"{label_col} values: {sorted(found)}"

    texts = transcripts.condition_texts(ingest, condition)
    data["text"] = (data["participant_id"] + "__" + data["task"]).map(texts)
    raw = [transcripts.read_transcript(ROOT / p) for p in data["transcript_path"]]
    labelled = pd.Series([transcripts.has_labels(r) for r in raw]).groupby(data["participant_id"]).any()
    data["style"] = data["participant_id"].map(labelled).map({True: "labelled", False: "unlabelled"})
    return data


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
    return (mean_over_seeds(per_seed), fold_scores, per_seed[[*METRIC_KEYS, "seed", "macro_f1", "auc"]],
            pd.concat(predictions, ignore_index=True), evaluations)


def mean_over_seeds(per_seed: pd.DataFrame) -> pd.DataFrame:
    """Metric rows averaged over the seeds, plus the standard deviation over the seeds of macro F1 and AUC."""
    first = [*setting_columns(None), "n_participants"]
    means = [c for c in per_seed.columns if c not in [*METRIC_KEYS, *first, "seed"]]
    grouped = per_seed.groupby(METRIC_KEYS, sort=False)
    spread = grouped.agg(macro_f1_seed_std=("macro_f1", "std"), auc_seed_std=("auc", "std"))
    averaged = grouped.agg({**dict.fromkeys(first, "first"), **dict.fromkeys(means, "mean")})
    return averaged.join(spread).reset_index()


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


def seeds_png(scores: pd.DataFrame, title: str, path: Path) -> None:
    fig = Figure(figsize=(9, 4))
    axes = fig.subplots(1, 2)
    tasks = list(dict.fromkeys(scores["task"]))
    for ax, (metric, label) in zip(axes, [("macro_f1", "Macro F1"), ("auc", "AUC")]):
        for i, task in enumerate(tasks):
            values = scores.loc[scores["task"] == task, metric]
            ax.scatter(np.full(len(values), i), values)
        ax.set_xticks(range(len(tasks)), tasks)
        ax.set(ylim=(0, 1), ylabel=label, title=label)
    fig.suptitle(title)
    save_figure(fig, path)


def report_seeds(
    seed_scores: pd.DataFrame, plot_dir: Path, wandb_run: wandb.sdk.wandb_run.Run | None
) -> None:
    """Spread of macro F1 and AUC over the final seeds per label set and task, all participants."""
    overall = seed_scores[seed_scores["style"] == "all"]
    for label_set, subset in overall.groupby("label_set", sort=False):
        seeds_png(subset, f"Seed spread: {label_set}", plot_dir / label_set / "seed_spread.png")
        if wandb_run is None:
            continue
        for task, group in subset.groupby("task", sort=False):
            seed_table = wandb.Table(
                columns=["seed", "macro_f1", "auc"],
                data=[[str(r.seed), r.macro_f1, r.auc] for r in group.sort_values("seed").itertuples()],
            )
            wandb_run.log({
                f"{label_set}/{task}/seed_{metric}": wandb.plot.bar(
                    seed_table, "seed", metric, title=f"{label} per seed: {label_set}, {task}")
                for metric, label in [("macro_f1", "Macro F1"), ("auc", "AUC")]
            })
    if wandb_run is not None:
        wandb_run.log({"seed_scores": wandb.Table(dataframe=seed_scores)})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--text", choices=transcripts.CONDITIONS, default="manual",
                        help="transcript condition the model reads")
    parser.add_argument("--time-one", action="store_true",
                        help="time one setting on binary, fold 0, once per task; write nothing")
    parser.add_argument("--final", action="store_true",
                        help="run the chosen setting per task and label set with seeds 42 to 46")
    parser.add_argument("--exclude-other-speaker", action="store_true",
                        help="drop participants with another speaker in any manual transcript; --final only")
    parser.add_argument("--no-wandb", action="store_true", help="disable Weights & Biases logging")
    args = parser.parse_args()
    if args.time_one and args.final:
        parser.error("--time-one and --final cannot be combined")
    if args.exclude_other_speaker and not args.final:
        parser.error("--exclude-other-speaker runs only with --final")
    if not (args.time_one or args.final) and args.text != "manual":
        parser.error("tuning runs only with --text manual; use --final for the ASR conditions")
    assert torch.cuda.is_available(), "System B needs a CUDA GPU"
    hf_logging.set_verbosity_error()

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
