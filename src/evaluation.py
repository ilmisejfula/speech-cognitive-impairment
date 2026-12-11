"""Code and constants shared by the systems.

Inputs, tasks and label sets, training data and style, run log, participant exclusion, metrics,
per-style, per-fold and per-seed scores, plots and W&B.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import wandb
from dotenv import load_dotenv
from matplotlib.figure import Figure
from sklearn.metrics import confusion_matrix, f1_score, recall_score, roc_auc_score, roc_curve

import transcripts

ROOT = Path(__file__).resolve().parent.parent
INGEST_PATH = ROOT / "cache" / "ingest.csv"
FOLDS_PATH = ROOT / "cache" / "folds.csv"
RESULTS_DIR = ROOT / "results"
RUNS_DIR = ROOT / "runs"
WANDB_PROJECT = "speech-cognitive-impairment"

INGEST_COLUMNS = ["participant_id", "task", "transcript_path", "label_binary", "label_3class", "split"]
EXPECTED_PARTICIPANTS = 320
EXPECTED_ROWS = 960
TASKS = ["SFT", "PFT", "CTD"]
LABEL_SETS = {"binary": "label_binary", "3class": "label_3class"}
EXPECTED_CLASSES = {"binary": {0, 1}, "3class": {0, 1, 2}}
CLASS_NAMES = {"binary": ["HC", "MCI/Dementia"], "3class": ["HC", "MCI", "Dementia"]}
STYLES = ["all", "labelled", "unlabelled"]
N_FOLDS = 5
METRIC_KEYS = ["label_set", "task", "style"]
SEED_ENSEMBLE = "seed ensemble"


@dataclass(frozen=True)
class Evaluation:
    """Out-of-fold labels and probabilities for one label set, task and style; kept in memory only."""
    label_set: str
    task: str
    style: str
    y: np.ndarray
    proba: np.ndarray
    classes: np.ndarray


class RunLog:
    """Prints messages and keeps them for log.txt."""

    def __init__(self) -> None:
        self.lines: list[str] = []

    def __call__(self, message: str) -> None:
        print(message)
        self.lines.append(message)


def load_training() -> tuple[pd.DataFrame, pd.DataFrame]:
    """cache/ingest.csv and its training rows with their fold; checks participants, folds and classes."""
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
    return ingest, data


def load_recording_csv(path: Path, ingest: pd.DataFrame, script: str) -> pd.DataFrame:
    """Per-recording CSV written by src/<script>; asserts one row per ingest row."""
    assert path.exists(), f"{path.relative_to(ROOT).as_posix()} not found; run src/{script} first"
    table = pd.read_csv(path)
    keys = ingest["participant_id"] + "__" + ingest["task"]
    assert sorted(table["participant_id"] + "__" + table["task"]) == sorted(keys), \
        f"{path.name}: rows do not match cache/ingest.csv one to one"
    return table


def transcript_styles(data: pd.DataFrame) -> pd.Series:
    """labelled or unlabelled per row, from the format of the participant's manual transcripts.

    Used for evaluation only.
    """
    raw = [transcripts.read_transcript(ROOT / p) for p in data["transcript_path"]]
    labelled = pd.Series([transcripts.has_labels(r) for r in raw]).groupby(data["participant_id"]).any()
    return data["participant_id"].map(labelled).map({True: "labelled", False: "unlabelled"})


def task_frame(data: pd.DataFrame, task: str) -> pd.DataFrame:
    return data[data["task"] == task].sort_values("participant_id").reset_index(drop=True)


def count_by(values: pd.Series, keys: list) -> dict:
    counts = values.value_counts()
    return {key: int(counts.get(key, 0)) for key in keys}


def exclude_other_speaker(data: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, dict]]:
    """Drops every participant with another speaker in the manual transcript of any task.

    Returns the remaining rows and the participant counts for the log and config.json.
    """
    other = pd.Series([transcripts.has_other_speaker(transcripts.read_transcript(ROOT / p))
                       for p in data["transcript_path"]], index=data.index)
    participants = data.drop_duplicates("participant_id").set_index("participant_id")
    excluded = other.groupby(data["participant_id"]).any().reindex(participants.index)
    diagnosis = participants["label_3class"].map(dict(enumerate(CLASS_NAMES["3class"])))
    counts = {
        "excluded_per_diagnosis": count_by(diagnosis[excluded], CLASS_NAMES["3class"]),
        "remaining_per_fold": count_by(participants.loc[~excluded, "fold"], list(range(N_FOLDS))),
        "remaining_per_diagnosis": count_by(diagnosis[~excluded], CLASS_NAMES["3class"]),
    }
    kept = data[~data["participant_id"].map(excluded)].reset_index(drop=True)
    return kept, counts


def log_exclusion(counts: dict[str, dict], log: RunLog) -> None:
    excluded = counts["excluded_per_diagnosis"]
    log(f"Excluded for another speaker: {sum(excluded.values())} participants ("
        + ", ".join(f"{name} {n}" for name, n in excluded.items()) + ")")
    log("Remaining per fold: " + ", ".join(f"fold {k} {n}" for k, n in counts["remaining_per_fold"].items()))
    log("Remaining per diagnosis: "
        + ", ".join(f"{name} {n}" for name, n in counts["remaining_per_diagnosis"].items()))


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


def style_masks(frame: pd.DataFrame) -> dict[str, np.ndarray]:
    """Row masks for all participants and each non-empty transcript style."""
    masks = {style: (frame["style"] == style).to_numpy() for style in STYLES[1:]}
    return {"all": np.ones(len(frame), dtype=bool), **{s: m for s, m in masks.items() if m.any()}}


def evaluate(
    label_set: str,
    task: str,
    params: dict[str, object],
    frame: pd.DataFrame,
    y: np.ndarray,
    proba: np.ndarray,
    classes: np.ndarray,
) -> tuple[list[dict], list[dict], list[Evaluation]]:
    """Metric rows for all participants and each transcript style, per-fold scores and evaluations.

    params are written into every metric row between the keys and the metrics.
    """
    rows, fold_rows, evaluations = [], [], []
    folds = frame["fold"].to_numpy()
    for style, mask in style_masks(frame).items():
        evaluations.append(Evaluation(label_set, task, style, y[mask], proba[mask], classes))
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
            **params,
            **compute_metrics(y[mask], proba[mask], classes),
            "macro_f1_fold_mean": fold_scores["macro_f1"].mean(),
            "macro_f1_fold_std": fold_scores["macro_f1"].std(),
            "auc_fold_mean": fold_scores["auc"].mean(),
            "auc_fold_std": fold_scores["auc"].std(),
        })
    return rows, fold_rows, evaluations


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


def mean_over_seeds(per_seed: pd.DataFrame, first: list[str]) -> pd.DataFrame:
    """Metric rows averaged over the seeds, plus the standard deviation over the seeds of macro F1 and AUC.

    first are the columns that are the same for every seed (settings and n_participants).
    """
    means = [c for c in per_seed.columns if c not in [*METRIC_KEYS, *first, "seed"]]
    grouped = per_seed.groupby(METRIC_KEYS, sort=False)
    spread = grouped.agg(macro_f1_seed_std=("macro_f1", "std"), auc_seed_std=("auc", "std"))
    averaged = grouped.agg({**dict.fromkeys(first, "first"), **dict.fromkeys(means, "mean")})
    return averaged.join(spread).reset_index()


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


def save_figure(fig: Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")


def fold_scores_png(folds: pd.DataFrame, title: str, path: Path) -> None:
    fig = Figure(figsize=(6, 4))
    ax = fig.subplots()
    x = np.arange(len(folds))
    ax.bar(x - 0.2, folds["macro_f1"], 0.4, label="macro F1")
    ax.bar(x + 0.2, folds["auc"], 0.4, label="AUC")
    ax.set_xticks(x, [f"fold {k}" for k in folds["fold"]])
    ax.set(ylim=(0, 1), title=title)
    ax.legend()
    save_figure(fig, path)


def confusion_png(y: np.ndarray, pred: np.ndarray, names: list[str], title: str, path: Path) -> None:
    matrix = confusion_matrix(y, pred, labels=list(range(len(names))))
    fig = Figure(figsize=(4.5, 4))
    ax = fig.subplots()
    ax.imshow(matrix, cmap="Blues")
    for (i, j), count in np.ndenumerate(matrix):
        ax.text(j, i, str(count), ha="center", va="center",
                color="white" if count > matrix.max() / 2 else "black")
    ax.set_xticks(range(len(names)), names)
    ax.set_yticks(range(len(names)), names)
    ax.set(xlabel="Predicted", ylabel="Actual", title=title)
    save_figure(fig, path)


def roc_png(y: np.ndarray, proba: np.ndarray, names: list[str], title: str, path: Path) -> None:
    """ROC curve for the positive class (binary) or one-vs-rest curves (3-class)."""
    fig = Figure(figsize=(5, 4.5))
    ax = fig.subplots()
    for i in ([1] if len(names) == 2 else range(len(names))):
        fpr, tpr, _ = roc_curve(y == i, proba[:, i])
        ax.plot(fpr, tpr, label=f"{names[i]} (AUC {roc_auc_score(y == i, proba[:, i]):.2f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey")
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title=title)
    ax.legend()
    save_figure(fig, path)


def recall_png(recalls: dict[str, float], title: str, path: Path) -> None:
    fig = Figure(figsize=(5, 4))
    ax = fig.subplots()
    ax.bar(list(recalls), list(recalls.values()))
    ax.set(ylim=(0, 1), ylabel="Recall", title=title)
    save_figure(fig, path)


def report_evaluation(
    ev: Evaluation,
    folds: pd.DataFrame,
    plot_dir: Path,
    wandb_run: wandb.sdk.wandb_run.Run | None,
    proba_label: str | None = None,
    key_prefix: str = "",
) -> None:
    """Fold scores, confusion matrix, ROC and recall plots as PNG and, if enabled, in W&B.

    proba_label names what ev.proba is; it goes into the titles, file names and W&B keys
    of the plots made from ev.proba. key_prefix goes in front of every W&B key.
    """
    names = CLASS_NAMES[ev.label_set]
    prefix = f"{key_prefix}{ev.label_set}/{ev.task}/{ev.style}"
    title = f"{ev.label_set}, {ev.task}, {ev.style}"
    out_dir = plot_dir / ev.label_set / ev.task / ev.style
    tag = f" ({proba_label})" if proba_label else ""
    suffix = f"_{proba_label.replace(' ', '_')}" if proba_label else ""
    pred = ev.classes[ev.proba.argmax(axis=1)]
    metrics = compute_metrics(ev.y, ev.proba, ev.classes)
    recalls = {names[c]: metrics[f"recall_class_{c}"] for c in ev.classes
               if not np.isnan(metrics[f"recall_class_{c}"])}
    all_classes_present = len(np.unique(ev.y)) == len(ev.classes)

    fold_scores_png(folds, f"Per-fold scores: {title}", out_dir / "fold_scores.png")
    confusion_png(ev.y, pred, names, f"Confusion matrix{tag}: {title}",
                  out_dir / f"confusion_matrix{suffix}.png")
    recall_png(recalls, f"Recall per class{tag}: {title}", out_dir / f"recall{suffix}.png")
    if all_classes_present:
        roc_png(ev.y, ev.proba, names, f"ROC{tag}: {title}", out_dir / f"roc{suffix}.png")

    if wandb_run is None:
        return
    fold_table = wandb.Table(
        columns=["fold", "macro_f1", "auc"],
        data=[[f"fold {r.fold}", r.macro_f1, r.auc] for r in folds.itertuples()],
    )
    payload = {
        f"{prefix}/fold_macro_f1": wandb.plot.bar(fold_table, "fold", "macro_f1",
                                                  title=f"Per-fold macro F1: {title}"),
        f"{prefix}/fold_auc": wandb.plot.bar(fold_table, "fold", "auc", title=f"Per-fold AUC: {title}"),
        f"{prefix}/confusion_matrix{suffix}": wandb.plot.confusion_matrix(
            y_true=ev.y.tolist(), preds=pred.tolist(), class_names=names,
            title=f"Confusion matrix{tag}: {title}"),
        f"{prefix}/recall{suffix}": wandb.plot.bar(
            wandb.Table(columns=["class", "recall"], data=[[n, r] for n, r in recalls.items()]),
            "class", "recall", title=f"Recall per class{tag}: {title}"),
    }
    if all_classes_present:
        payload[f"{prefix}/roc{suffix}"] = wandb.plot.roc_curve(
            ev.y.tolist(), ev.proba.tolist(), labels=names, title=f"ROC{tag}: {title}")
    wandb_run.log(payload)


def report_plots(
    evaluations: list[Evaluation],
    fold_scores: pd.DataFrame,
    plot_dir: Path,
    wandb_run: wandb.sdk.wandb_run.Run | None,
    proba_label: str | None = None,
    key_prefix: str = "",
) -> None:
    for ev in evaluations:
        folds = fold_scores[(fold_scores["label_set"] == ev.label_set) & (fold_scores["task"] == ev.task)
                            & (fold_scores["style"] == ev.style)]
        report_evaluation(ev, folds, plot_dir, wandb_run, proba_label, key_prefix)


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
