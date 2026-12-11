"""How clinical markers survive speech-to-text, and which words the ASR models insert.

Training split only. Part 1 compares hand-made markers per transcript condition (and the
audio pause features) by diagnosis, with their agreement with the manual values and their
AUC for impairment. Part 2 aligns each cleaned ASR transcript with the cleaned manual one
(same alignment as src/wer.py) and sorts every inserted word into filler, repeat, non_word
or other_word. Only aggregate numbers are written or printed: no word, transcript text or
participant ID.

Usage (from the repo root):
    python src/marker_survival.py
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import spacy
from matplotlib.figure import Figure
from sklearn.metrics import roc_auc_score
from spacy.vocab import Vocab

import features
import pauses
import transcripts
import wer
from evaluation import CLASS_NAMES, RESULTS_DIR, ROOT, TASKS, load_recording_csv, load_training, save_figure

SURVIVAL_PATH = RESULTS_DIR / "A3_marker_survival.csv"
INSERTIONS_PATH = RESULTS_DIR / "A3_asr_insertions.csv"
FIGURE_PATH = ROOT / "figures" / "A3_marker_auc.png"
KEY_COLUMNS = ["participant_id", "task"]
DIAGNOSES = CLASS_NAMES["3class"]
AUDIO = "audio"
TEXT_MARKERS = ["speech_pat_words", "speech_fillers_per_100w", "speech_repetitions_per_100w"]
SFT_MARKERS = ["speech_sft_items", "speech_sft_switches", "speech_sft_cluster_size_mean"]
INSERTION_KINDS = ["filler", "repeat", "non_word", "other_word"]


def marker_tables(ingest: pd.DataFrame, data: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Training rows with label_binary, diagnosis and markers per condition; "audio" holds the pauses.

    Every table has the rows of data in the same order.
    """
    base = data[[*KEY_COLUMNS, "label_binary"]].assign(
        diagnosis=data["label_3class"].map(dict(enumerate(DIAGNOSES)))
    )
    sources = [(c, features.features_path(c), "features.py") for c in transcripts.CONDITIONS]
    sources.append((AUDIO, pauses.OUT_PATH, "pauses.py"))
    tables = {}
    for condition, path, script in sources:
        table = load_recording_csv(path, ingest, script)
        tables[condition] = base.merge(table, on=KEY_COLUMNS, how="left", validate="1:1")
    return tables


def survival(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One row per marker, condition and task: medians by diagnosis, Spearman vs manual and AUC."""
    rows = []
    manual = tables["manual"]
    for marker in [*TEXT_MARKERS, *SFT_MARKERS, *pauses.PAUSE_COLUMNS]:
        conditions = [AUDIO] if marker in pauses.PAUSE_COLUMNS else transcripts.CONDITIONS
        for condition in conditions:
            table = tables[condition]
            for task in ["SFT"] if marker in SFT_MARKERS else TASKS:
                in_task = table["task"] == task
                values = table.loc[in_task, marker]
                medians = values.groupby(table.loc[in_task, "diagnosis"]).median()
                rows.append({
                    "marker": marker,
                    "condition": condition,
                    "task": task,
                    "n": int(in_task.sum()),
                    **{f"median_{name}": medians.get(name, np.nan) for name in DIAGNOSES},
                    "spearman_vs_manual": np.nan if condition == AUDIO
                    else values.corr(manual.loc[in_task, marker], method="spearman"),
                    "auc_impaired": roc_auc_score(table.loc[in_task, "label_binary"], values),
                })
    return pd.DataFrame(rows)


def auc_png(table: pd.DataFrame, path: Path) -> None:
    """auc_impaired per marker and condition, one panel per task."""
    conditions = [*transcripts.CONDITIONS, AUDIO]
    width = 0.8 / len(conditions)
    fig = Figure(figsize=(16, 5))
    axes = fig.subplots(1, len(TASKS), sharey=True)
    for ax, task in zip(axes, TASKS):
        subset = table[table["task"] == task]
        markers = list(dict.fromkeys(subset["marker"]))
        x = np.arange(len(markers))
        for i, condition in enumerate(conditions):
            rows = subset[subset["condition"] == condition].set_index("marker")
            auc = rows["auc_impaired"].reindex(markers)
            ax.bar(x + (i - (len(conditions) - 1) / 2) * width, auc, width, label=condition)
        ax.axhline(0.5, color="grey", linestyle="--")
        ax.set_xticks(x, markers, rotation=60, ha="right")
        ax.set(ylim=(0, 1), title=task)
    axes[0].set_ylabel("AUC, impaired vs HC")
    axes[-1].legend()
    save_figure(fig, path)


def insertion_kind(hyp: list[str], j: int, vocab: Vocab) -> str:
    word = hyp[j]
    if word == "um":
        return "filler"
    if j > 0 and hyp[j - 1] == word:
        return "repeat"
    if not vocab.has_vector(word):
        return "non_word"
    return "other_word"


def insertion_counts(ingest: pd.DataFrame, vocab: Vocab) -> pd.DataFrame:
    """Manual words and inserted words by kind per ASR model and ingest row (keys kept in memory only)."""
    keys = list(ingest["participant_id"] + "__" + ingest["task"])
    manual = transcripts.condition_texts(ingest, "manual")
    rows = []
    for condition in transcripts.ASR_DIRS:
        hypotheses = transcripts.condition_texts(ingest, condition)
        for key, task in zip(keys, ingest["task"]):
            ref, hyp = manual[key].split(), hypotheses[key].split()
            inserted = [j for operation, _, j in wer.align(ref, hyp) if operation == "insertion"]
            kinds = Counter(insertion_kind(hyp, j, vocab) for j in inserted)
            rows.append({"model": condition, "task": task, "key": key, "manual_words": len(ref),
                         "insertions": len(inserted), **{kind: kinds[kind] for kind in INSERTION_KINDS}})
    return pd.DataFrame(rows)


def check_wer(counts: pd.DataFrame) -> None:
    """Insertion totals per model and task over all ingest rows must equal results/A2_wer.csv."""
    name = wer.OUT_PATH.relative_to(ROOT).as_posix()
    assert wer.OUT_PATH.exists(), f"{name} not found; run src/wer.py first"
    table = pd.read_csv(wer.OUT_PATH)
    expected = table[table["group_type"] == "task"].set_index(["model", "group"])["insertions"]
    for (condition, task), total in counts.groupby(["model", "task"])["insertions"].sum().items():
        model = transcripts.ASR_DIRS[condition].name
        assert total == expected[(model, task)], \
            f"{condition} {task}: {total} insertions, {expected[(model, task)]} in {wer.OUT_PATH.name}"


def insertions(counts: pd.DataFrame, data: pd.DataFrame) -> pd.DataFrame:
    """Training rows only, summed per model, task and diagnosis (and all diagnoses)."""
    diagnosis = (data["participant_id"] + "__" + data["task"]).to_frame("key").assign(
        diagnosis=data["label_3class"].map(dict(enumerate(DIAGNOSES)))
    )
    train = counts.merge(diagnosis, on="key", how="inner", validate="m:1").drop(columns="key")
    assert len(train) == len(data) * len(transcripts.ASR_DIRS), "training rows missing from the counts"
    both = pd.concat([train, train.assign(diagnosis="all")], ignore_index=True)
    both = both.assign(
        model=pd.Categorical(both["model"], list(transcripts.ASR_DIRS)),
        task=pd.Categorical(both["task"], TASKS),
        diagnosis=pd.Categorical(both["diagnosis"], [*DIAGNOSES, "all"]),
    )
    summed = ["manual_words", "insertions", *INSERTION_KINDS]
    return (both.groupby(["model", "task", "diagnosis"], observed=True)
            .agg(n_transcripts=("insertions", "size"), **{c: (c, "sum") for c in summed})
            .reset_index())


def main() -> None:
    ingest, data = load_training()

    table = survival(marker_tables(ingest, data)).round(3)
    SURVIVAL_PATH.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(SURVIVAL_PATH, index=False)
    print(table.to_string(index=False))
    print(f"\nSaved {SURVIVAL_PATH.relative_to(ROOT).as_posix()}")
    auc_png(table, FIGURE_PATH)
    print(f"Saved {FIGURE_PATH.relative_to(ROOT).as_posix()}\n")

    counts = insertion_counts(ingest, spacy.load("en_core_web_md").vocab)
    check_wer(counts)
    summary = insertions(counts, data)
    summary.to_csv(INSERTIONS_PATH, index=False)
    print(summary.to_string(index=False))
    print(f"\nSaved {INSERTIONS_PATH.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()
