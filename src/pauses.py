"""Pause features per recording from the Whisper word timings.

Reads participant_id and task from cache/ingest.csv and only the start and end times in the
"words" list of each Whisper JSON file; writes cache/pauses.csv. Word text is never written or
printed, and no labels or other metadata are read or written.
Thresholds (pause 0.5 s, long pause 1.5 s) follow arXiv 2106.15684 (dementia recognition, pause features).

Usage (from the repo root):
    python src/pauses.py
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

import transcripts
from evaluation import INGEST_PATH, ROOT, TASKS

OUT_PATH = ROOT / "cache" / "pauses.csv"
KEY_COLUMNS = ["participant_id", "task"]
PAUSE_MIN_S = 0.5
LONG_PAUSE_MIN_S = 1.5
PAUSE_COLUMNS = ["pause_per_min", "pause_mean_s", "pause_ratio", "long_pause_per_min"]


def pause_features(words: list[dict]) -> dict[str, float]:
    """Gaps between consecutive words by start time; all 0 with fewer than 2 words or zero span."""
    words = sorted(words, key=lambda w: w["start"])
    span = words[-1]["end"] - words[0]["start"] if len(words) >= 2 else 0.0
    if span <= 0:
        return dict.fromkeys(PAUSE_COLUMNS, 0.0)
    gaps = np.array([max(b["start"] - a["end"], 0.0) for a, b in zip(words, words[1:])])
    pauses = gaps[gaps >= PAUSE_MIN_S]
    minutes = span / 60
    return {
        "pause_per_min": len(pauses) / minutes,
        "pause_mean_s": float(pauses.mean()) if len(pauses) else 0.0,
        "pause_ratio": float(pauses.sum()) / span,
        "long_pause_per_min": int((gaps >= LONG_PAUSE_MIN_S).sum()) / minutes,
    }


def main() -> None:
    ingest = pd.read_csv(INGEST_PATH, usecols=KEY_COLUMNS)[KEY_COLUMNS]
    word_lists = [json.loads(path.read_text(encoding="utf-8"))["words"]
                  for path in transcripts.asr_paths(ingest, "whisper").values()]
    features = pd.DataFrame([pause_features(words) for words in word_lists], columns=PAUSE_COLUMNS)
    pauses = pd.concat([ingest.reset_index(drop=True), features], axis=1)

    assert len(pauses) == len(ingest), f"{len(pauses)} rows, expected {len(ingest)}"
    assert not pauses.isna().any().any(), "missing values in pauses"

    pauses.to_csv(OUT_PATH, index=False)
    print(f"Saved {OUT_PATH.relative_to(ROOT).as_posix()}: {len(pauses):,} rows")
    print(f"Recordings with fewer than 2 words: {sum(len(words) < 2 for words in word_lists)}")
    print("Median per task:")
    print(pauses.groupby("task")[PAUSE_COLUMNS].median().reindex(TASKS).round(3).to_string())


if __name__ == "__main__":
    main()
