"""Code and constants shared by the systems.

Inputs, tasks and label sets, training data and style, run log, participant exclusion, metrics,
per-style, per-fold and per-seed scores, plots and W&B. Also the checks, metrics and guard of the
one-off evaluation on the official test split (--test).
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
TEST_PROBS_DIR = ROOT / "cache" / "test_probs"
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
EXPECTED_TEST_PARTICIPANTS = 80
EXPECTED_TEST_ROWS = 240
EXPECTED_TEST_DIAGNOSES = {"HC": 40, "MCI": 30, "Dementia": 10}
TEST_TAG = "test"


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


def load_test(ingest: pd.DataFrame, train: pd.DataFrame) -> pd.DataFrame:
    """Rows of the official test split, after check_split; nothing about them is printed."""
    split = ingest["split"].astype(str).str.strip().str.lower()
    assert set(split) == {"train", "test"}, f"split values: {sorted(set(split))}"
    test = ingest[split == "test"].reset_index(drop=True)
    check_split(train, test)
    return test.astype({col: int for col in LABEL_SETS.values()})


def check_split(train: pd.DataFrame, test: pd.DataFrame) -> None:
    """Asserts 320 training and 80 test participants, no overlap, 3 tasks each and the test classes."""
    train_ids, test_ids = set(train["participant_id"]), set(test["participant_id"])
    assert len(train_ids) == EXPECTED_PARTICIPANTS, \
        f"{len(train_ids)} training participants, expected {EXPECTED_PARTICIPANTS}"
    assert len(test_ids) == EXPECTED_TEST_PARTICIPANTS, \
        f"{len(test_ids)} test participants, expected {EXPECTED_TEST_PARTICIPANTS}"
    assert not train_ids & test_ids, f"{len(train_ids & test_ids)} participants in both splits"
    assert len(test) == EXPECTED_TEST_ROWS, f"{len(test)} test rows, expected {EXPECTED_TEST_ROWS}"
    assert not test.duplicated(["participant_id", "task"]).any(), "duplicate test recordings"
    assert (test["task"].value_counts().reindex(TASKS) == EXPECTED_TEST_PARTICIPANTS).all(), \
        "test participant without all three tasks"
    for label_set, label_col in LABEL_SETS.items():
        assert test[label_col].notna().all(), f"test rows without {label_col}"
        found = set(test[label_col].astype(int))
        assert found == EXPECTED_CLASSES[label_set], f"test {label_col} values: {sorted(found)}"
        assert (test.groupby("participant_id")[label_col].nunique() == 1).all(), \
            f"test participant with more than one {label_col}"
    assert (test["label_binary"].astype(int) == (test["label_3class"].astype(int) > 0)).all(), \
        "test label_binary does not match label_3class"
    participants = test.drop_duplicates("participant_id")
    diagnosis = participants["label_3class"].astype(int).map(dict(enumerate(CLASS_NAMES["3class"])))
    found = count_by(diagnosis, CLASS_NAMES["3class"])
    assert found == EXPECTED_TEST_DIAGNOSES, f"test classes {found}, expected {EXPECTED_TEST_DIAGNOSES}"


def assert_test_inputs(test: pd.DataFrame, columns: list[str], what: str) -> None:
    """Asserts that every test participant has all three recordings and that columns are complete."""
    per_participant = test.groupby("participant_id")["task"].apply(lambda t: sorted(t) == sorted(TASKS))
    assert per_participant.all(), f"{what}: test participant without all three recordings"
    values = test[columns]
    assert values.notna().all().all(), f"{what}: missing for {int(values.isna().any(axis=1).sum())} " \
                                       "test recordings"
    numeric = values.select_dtypes("number").to_numpy()
    assert np.isfinite(numeric).all(), f"{what}: non-finite values for test recordings"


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
    counts = {"excluded_per_diagnosis": count_by(diagnosis[excluded], CLASS_NAMES["3class"])}
    if "fold" in participants:
        counts["remaining_per_fold"] = count_by(participants.loc[~excluded, "fold"], list(range(N_FOLDS)))
    counts["remaining_per_diagnosis"] = count_by(diagnosis[~excluded], CLASS_NAMES["3class"])
    kept = data[~data["participant_id"].map(excluded)].reset_index(drop=True)
    return kept, counts


def log_exclusion(counts: dict[str, dict], log: RunLog) -> None:
    excluded = counts["excluded_per_diagnosis"]
    log(f"Excluded for another speaker: {sum(excluded.values())} participants ("
        + ", ".join(f"{name} {n}" for name, n in excluded.items()) + ")")
    if "remaining_per_fold" in counts:
        log("Remaining per fold: "
            + ", ".join(f"fold {k} {n}" for k, n in counts["remaining_per_fold"].items()))
    log("Remaining per diagnosis: "
        + ", ".join(f"{name} {n}" for name, n in counts["remaining_per_diagnosis"].items()))


def exclude_other_speaker_split(
    train: pd.DataFrame, test: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, dict]]:
    """exclude_other_speaker on the training and the test rows; counts for both."""
    train, train_counts = exclude_other_speaker(train)
    test, test_counts = exclude_other_speaker(test)
    assert not set(train["participant_id"]) & set(test["participant_id"]), "participant in both splits"
    return train, test, {"train": train_counts, "test": test_counts}


def log_split_exclusion(counts: dict[str, dict], log: RunLog) -> None:
    for split, split_counts in counts.items():
        log(f"{split.capitalize()} split:")
        log_exclusion(split_counts, log)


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


def evaluate_test(
    label_set: str,
    task: str,
    params: dict[str, object],
    frame: pd.DataFrame,
    y: np.ndarray,
    proba: np.ndarray,
    classes: np.ndarray,
) -> tuple[list[dict], list[Evaluation]]:
    """Test metric rows for all participants and each transcript style; no folds."""
    rows, evaluations = [], []
    for style, mask in style_masks(frame).items():
        evaluations.append(Evaluation(label_set, task, style, y[mask], proba[mask], classes))
        rows.append({"label_set": label_set, "task": task, "style": style, **params,
                     **compute_metrics(y[mask], proba[mask], classes)})
    return rows, evaluations


def evaluate_test_seeds(
    label_set: str,
    task: str,
    params: dict[str, object],
    frame: pd.DataFrame,
    y: np.ndarray,
    seed_probas: np.ndarray,
    seeds: list[int],
    classes: np.ndarray,
) -> tuple[list[dict], list[Evaluation], list[float]]:
    """Test metric rows per seed, the seed ensemble's evaluations (plots only) and macro F1 per seed."""
    rows = []
    for seed, proba in zip(seeds, seed_probas, strict=True):
        seed_rows, _ = evaluate_test(label_set, task, params, frame, y, proba, classes)
        rows += [{**row, "seed": seed} for row in seed_rows]
    _, evaluations = evaluate_test(label_set, task, params, frame, y, seed_probas.mean(axis=0), classes)
    return rows, evaluations, [macro_f1(y, proba, classes) for proba in seed_probas]


def test_results_path(system: str, name: str) -> Path:
    """results/A4_test_<system>_<text>[_nooth].csv"""
    return RESULTS_DIR / f"A4_test_{system}_{name}.csv"


def test_probs_path(system: str, name: str) -> Path:
    """cache/test_probs/<system>_<text>[_nooth][_pauses].csv: per-participant test probabilities."""
    return TEST_PROBS_DIR / f"{system}_{name}.csv"


def test_probabilities(
    label_set: str,
    task: str,
    frame: pd.DataFrame,
    y: np.ndarray,
    proba: np.ndarray,
    classes: np.ndarray,
    seed: int | str | None = None,
) -> pd.DataFrame:
    """Per-participant test probabilities and predicted label; seed None for unseeded systems."""
    return pd.DataFrame({
        "participant_id": frame["participant_id"].to_numpy(),
        "task": task,
        "label_set": label_set,
        "seed": pd.Series([seed] * len(frame), dtype=object),
        "y_true": y,
        **{f"proba_{c}": proba[:, i] for i, c in enumerate(classes)},
        "y_pred": classes[proba.argmax(axis=1)],
    })


def concat_test_probabilities(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """test_probabilities frames in one table; proba_* columns of all label sets before y_pred."""
    table = pd.concat(frames, ignore_index=True)
    return table[[*table.columns.drop("y_pred"), "y_pred"]]


def seed_test_probabilities(
    label_set: str,
    task: str,
    frame: pd.DataFrame,
    y: np.ndarray,
    seed_probas: np.ndarray,
    seeds: list[int],
    classes: np.ndarray,
) -> list[pd.DataFrame]:
    """test_probabilities per seed, then for the seed ensemble (mean of the seeds) as seed "ensemble"."""
    frames = [test_probabilities(label_set, task, frame, y, proba, classes, seed)
              for seed, proba in zip(seeds, seed_probas, strict=True)]
    return [*frames, test_probabilities(label_set, task, frame, y, seed_probas.mean(axis=0), classes,
                                        "ensemble")]


def refuse_existing(paths: list[Path]) -> None:
    """Stops the run if a test results file exists: the test split is scored once per configuration."""
    existing = [(p.relative_to(ROOT) if p.is_relative_to(ROOT) else p).as_posix() for p in paths if p.exists()]
    if existing:
        raise SystemExit(f"--test: {', '.join(existing)} already exists. The test split is scored once; "
                         "nothing was run. Move the file away only if you mean to score it again.")


def write_test_results(frame: pd.DataFrame, path: Path) -> None:
    """Writes a test results file; fails rather than overwrite one."""
    refuse_existing([path])
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="") as f:
        frame.to_csv(f, index=False)


def write_test_outputs(outputs: list[tuple[pd.DataFrame, Path]]) -> None:
    """Writes the test results and probability files of one run; none is written if any exists."""
    refuse_existing([path for _, path in outputs])
    for frame, path in outputs:
        write_test_results(frame, path)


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


def start_wandb(run_name: str, config: dict, tags: list[str] | None = None) -> wandb.sdk.wandb_run.Run:
    """W&B run with key and entity from .env; console capture off so only logged tables leave."""
    load_dotenv(ROOT / ".env", override=True)
    assert os.getenv("WANDB_API_KEY"), "WANDB_API_KEY is not set in .env"
    return wandb.init(
        project=os.getenv("WANDB_PROJECT") or WANDB_PROJECT,
        entity=os.getenv("WANDB_ENTITY") or None,
        name=run_name,
        config=config,
        tags=tags,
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
    folds: pd.DataFrame | None,
    plot_dir: Path,
    wandb_run: wandb.sdk.wandb_run.Run | None,
    proba_label: str | None = None,
    key_prefix: str = "",
) -> None:
    """Fold scores, confusion matrix, ROC and recall plots as PNG and, if enabled, in W&B.

    proba_label names what ev.proba is; it goes into the titles, file names and W&B keys
    of the plots made from ev.proba. key_prefix goes in front of every W&B key.
    folds None (test split) leaves out the fold scores.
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

    if folds is not None:
        fold_scores_png(folds, f"Per-fold scores: {title}", out_dir / "fold_scores.png")
    confusion_png(ev.y, pred, names, f"Confusion matrix{tag}: {title}",
                  out_dir / f"confusion_matrix{suffix}.png")
    recall_png(recalls, f"Recall per class{tag}: {title}", out_dir / f"recall{suffix}.png")
    if all_classes_present:
        roc_png(ev.y, ev.proba, names, f"ROC{tag}: {title}", out_dir / f"roc{suffix}.png")

    if wandb_run is None:
        return
    payload = {}
    if folds is not None:
        fold_table = wandb.Table(
            columns=["fold", "macro_f1", "auc"],
            data=[[f"fold {r.fold}", r.macro_f1, r.auc] for r in folds.itertuples()],
        )
        payload[f"{prefix}/fold_macro_f1"] = wandb.plot.bar(fold_table, "fold", "macro_f1",
                                                            title=f"Per-fold macro F1: {title}")
        payload[f"{prefix}/fold_auc"] = wandb.plot.bar(fold_table, "fold", "auc",
                                                       title=f"Per-fold AUC: {title}")
    payload |= {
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
    fold_scores: pd.DataFrame | None,
    plot_dir: Path,
    wandb_run: wandb.sdk.wandb_run.Run | None,
    proba_label: str | None = None,
    key_prefix: str = "",
) -> None:
    for ev in evaluations:
        folds = None if fold_scores is None else fold_scores[
            (fold_scores["label_set"] == ev.label_set) & (fold_scores["task"] == ev.task)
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
