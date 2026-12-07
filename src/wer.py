"""Word error rate of the speech-to-text transcripts against the manual transcripts.

Both sides are normalised with transcripts.model_text. WER for a group is the
ratio of sums, (S + D + I) / reference words, not a mean of per-transcript WERs.

Usage (from the repo root):
    python src/wer.py
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

import transcripts

ROOT = Path(__file__).resolve().parent.parent
INGEST_PATH = ROOT / "cache" / "ingest.csv"
ASR_DIRS = {
    "whisper_large_v3": ROOT / "cache" / "asr" / "whisper_large_v3",
    "crisperwhisper2_turbo": ROOT / "cache" / "asr" / "crisperwhisper2_turbo",
}
OUT_PATH = ROOT / "results" / "A2_wer.csv"
INGEST_COLUMNS = ["participant_id", "task", "transcript_path", "diagnosis"]
GROUP_TYPES = ["task", "diagnosis", "style", "other_speaker"]
COUNT_COLUMNS = ["ref_words", "substitutions", "deletions", "insertions", "ref_um", "hyp_um"]


def align_counts(ref: list[str], hyp: list[str]) -> tuple[int, int, int]:
    """Substitutions, deletions and insertions of a minimum-cost word alignment."""
    n, m = len(ref), len(hyp)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = i
    for j in range(m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        prev, row, word = d[i - 1], d[i], ref[i - 1]
        for j in range(1, m + 1):
            row[j] = min(prev[j - 1] + (word != hyp[j - 1]), prev[j] + 1, row[j - 1] + 1)

    substitutions = deletions = insertions = 0
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i][j] == d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            substitutions += ref[i - 1] != hyp[j - 1]
            i, j = i - 1, j - 1
        elif i > 0 and d[i][j] == d[i - 1][j] + 1:
            deletions += 1
            i -= 1
        else:
            insertions += 1
            j -= 1
    return substitutions, deletions, insertions


def load_hypotheses(asr_dir: Path, keys: set[str]) -> dict[str, str]:
    """ASR text per recording key; asserts exactly one JSON per ingest row."""
    paths = {p.stem: p for p in asr_dir.glob("*.json")}
    missing, extra = keys - paths.keys(), paths.keys() - keys
    assert not missing and not extra, \
        f"{asr_dir.name}: {len(missing)} recordings without JSON, {len(extra)} unexpected JSON files"
    return {key: json.loads(path.read_text(encoding="utf-8"))["text"] for key, path in paths.items()}


def manual_references(ingest: pd.DataFrame) -> pd.DataFrame:
    """Reference tokens and group columns per transcript."""
    raw = [transcripts.read_transcript(ROOT / p) for p in ingest["transcript_path"]]
    return ingest.assign(
        key=ingest["participant_id"] + "__" + ingest["task"],
        ref=[transcripts.model_text(r).split() for r in raw],
        style=["labelled" if transcripts.has_labels(r) else "unlabelled" for r in raw],
        other_speaker=[
            None if any(t.speaker == "OTH" for t in transcripts.parse_transcript(r)) else "no_oth"
            for r in raw
        ],
    )


def score(refs: pd.DataFrame, model: str, hypotheses: dict[str, str]) -> pd.DataFrame:
    """Per-transcript error counts for one model."""
    rows = []
    for row in refs.itertuples(index=False):
        hyp = transcripts.model_text(hypotheses[row.key]).split()
        substitutions, deletions, insertions = align_counts(row.ref, hyp)
        rows.append({
            "model": model,
            "task": row.task,
            "diagnosis": row.diagnosis,
            "style": row.style,
            "other_speaker": row.other_speaker,
            "ref_words": len(row.ref),
            "substitutions": substitutions,
            "deletions": deletions,
            "insertions": insertions,
            "ref_um": row.ref.count("um"),
            "hyp_um": hyp.count("um"),
        })
    return pd.DataFrame(rows)


def summarise(counts: pd.DataFrame) -> pd.DataFrame:
    """Summed counts and WER per model and group."""
    tables = [counts.assign(group_type="all", group="all")]
    tables += [
        counts.dropna(subset=[group_type]).assign(group_type=group_type, group=counts[group_type])
        for group_type in GROUP_TYPES
    ]
    summary = (
        pd.concat(tables, ignore_index=True)
        .groupby(["model", "group_type", "group"], sort=False)
        .agg(n_transcripts=("ref_words", "size"), **{c: (c, "sum") for c in COUNT_COLUMNS})
        .reset_index()
    )
    errors = summary["substitutions"] + summary["deletions"] + summary["insertions"]
    summary["wer"] = (errors / summary["ref_words"].where(summary["ref_words"] > 0)).fillna(0.0)
    return summary[["model", "group_type", "group", "n_transcripts", "ref_words", "substitutions",
                    "deletions", "insertions", "wer", "ref_um", "hyp_um"]]


def main() -> None:
    ingest = pd.read_csv(INGEST_PATH, usecols=INGEST_COLUMNS)
    refs = manual_references(ingest)
    keys = set(refs["key"])
    assert len(keys) == len(refs), "duplicate (participant_id, task) rows in ingest"

    counts = pd.concat(
        [score(refs, model, load_hypotheses(asr_dir, keys)) for model, asr_dir in ASR_DIRS.items()],
        ignore_index=True,
    )
    summary = summarise(counts)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    summary.round({"wer": 4}).to_csv(OUT_PATH, index=False)
    print(summary.round({"wer": 4}).to_string(index=False))
    print(f"\nSaved {OUT_PATH.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()
