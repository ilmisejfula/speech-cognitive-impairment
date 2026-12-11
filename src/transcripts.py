"""Helpers for parsing PROCESS-2 transcripts into clean text and aggregate features.

Two transcript formats exist:
- labelled: lines start with "PAT:" (participant) or "OTH:" (anyone else);
  unlabelled lines continue the previous speaker. These transcripts also carry
  annotations such as "(2 seconds)", "(laughs)", "<laugh>", "[?]".
- unlabelled: plain text, treated entirely as PAT.

The format is fixed per participant and linked to diagnosis, so anything that
depends on it is a transcription artefact. Features are split accordingly:
- speech_*: computed from clean PAT text only; safe for models.
- format_*: describe the transcription format; for leakage checks only,
  never model features.

Nothing here prints transcript content. Only the standard library is imported at
runtime, so src/transcribe.py can use this module in whisper_env.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
ASR_DIRS = {
    "whisper": ROOT / "cache" / "asr" / "whisper_large_v3",
    "crisperwhisper": ROOT / "cache" / "asr" / "crisperwhisper2_turbo",
}
CONDITIONS = ["manual", *ASR_DIRS]

SPEAKERS = ("PAT", "OTH")

_LABEL_RE = re.compile(r"^\s*(PAT|OTH)\s*\d*\s*:\s*(.*)$", re.IGNORECASE)
# [^)] also matches newlines, so "(1\nsecond)" is found.
_PAUSE_RE = re.compile(r"\(\s*(\d+(?:\.\d+)?)\s*seconds?\s*\)", re.IGNORECASE)
_BRACKET_RE = re.compile(r"\([^)]*\)|\[[^\]]*\]|<[^>]*>")
_UNCLEAR_RE = re.compile(r"\(\s*\?\s*\)|\[\s*\?\s*\]")
_WORD_RE = re.compile(r"[a-z]+(?:'[a-z]+)*")
_APOSTROPHES = str.maketrans({c: "'" for c in "’‘ʼ`´"})
# um, umm..., uh, uhh..., er, err..., erm, ermm..., hm, hmm..., mm, mmm...
_FILLER_RE = re.compile(r"um+|uh+|er+m*|hm+|m{2,}", re.IGNORECASE)
_SPELLINGS = {"okay": "ok", "aah": "ah", "ahh": "ah"}

# Matched against the inside of each bracketed annotation.
EVENT_PATTERNS = {
    "sighs": re.compile(r"\bsigh", re.IGNORECASE),
    "laughs": re.compile(r"\blaugh", re.IGNORECASE),
    "tuts": re.compile(r"\btut", re.IGNORECASE),
    "clears_throat": re.compile(r"\bthroat\b", re.IGNORECASE),
    "sniffs": re.compile(r"\bsniff", re.IGNORECASE),
    "buzzer": re.compile(r"\bbuzz", re.IGNORECASE),
}
EVENT_COLUMNS = [f"format_{name}_n" for name in EVENT_PATTERNS]

SPEECH_COLUMNS = ["speech_pat_words", "speech_fillers_n", "speech_fillers_per_100w"]
FORMAT_COLUMNS = [
    "format_has_labels", "format_oth_lines", "format_pauses_n", "format_pauses_total_s",
    *EVENT_COLUMNS, "format_events_n", "format_unclear_n",
]


@dataclass(frozen=True)
class Turn:
    speaker: str
    text: str


def read_transcript(path: str | Path) -> str:
    """Read a transcript as UTF-8; undecodable bytes are replaced, not fatal."""
    return Path(path).read_text(encoding="utf-8", errors="replace").lstrip("﻿")


def has_labels(text: str) -> bool:
    return any(_LABEL_RE.match(line) for line in text.splitlines())


def parse_transcript(text: str) -> list[Turn]:
    """Split a transcript into speaker turns.

    Without any label the whole text is one PAT turn. With labels, a labelled
    line starts a new turn, unlabelled lines join the current turn (with a
    newline, so annotations broken across lines survive) and text before the
    first label is PAT.
    """
    turns: list[tuple[str, list[str]]] = []
    for line in text.splitlines():
        match = _LABEL_RE.match(line)
        if match:
            turns.append((match.group(1).upper(), [match.group(2)]))
        elif line.strip():
            if not turns:
                turns.append(("PAT", []))
            turns[-1][1].append(line.strip())
    return [Turn(speaker, "\n".join(parts).strip()) for speaker, parts in turns]


def has_other_speaker(text: str) -> bool:
    """True if any turn is not the participant's, numbered labels such as Oth1 included."""
    return any(t.speaker != "PAT" for t in parse_transcript(text))


def pat_text(text: str) -> str:
    """Raw PAT text (labels removed, annotations kept)."""
    return "\n".join(t.text for t in parse_transcript(text) if t.speaker == "PAT")


def clean_pat_text(text: str) -> str:
    """PAT speech with labels and bracketed annotations removed, whitespace normalised.

    Models use model_text instead.
    """
    return " ".join(_BRACKET_RE.sub(" ", pat_text(text)).split())


def tokenize(clean_text: str) -> list[str]:
    """Lower-cased word tokens of letters and apostrophes; anything else splits words."""
    return _WORD_RE.findall(clean_text.translate(_APOSTROPHES).lower())


def model_text(text: str) -> str:
    """Normalised PAT tokens joined by spaces. This is the only text models may use."""
    words = ["um" if _FILLER_RE.fullmatch(word) else word for word in tokenize(clean_pat_text(text))]
    return " ".join(_SPELLINGS.get(word, word) for word in words)


def count_fillers(words: list[str]) -> int:
    return sum(bool(_FILLER_RE.fullmatch(word)) for word in words)


def extract_pauses(text: str) -> tuple[int, float]:
    """Return (count, total seconds) of pause annotations like "(2 seconds)"."""
    seconds = [float(m.group(1)) for m in _PAUSE_RE.finditer(text)]
    return len(seconds), sum(seconds)


def count_events(text: str) -> dict[str, int]:
    """Count non-verbal event annotations and unclear markers."""
    counts = {f"format_{name}_n": 0 for name in EVENT_PATTERNS}
    for annotation in _BRACKET_RE.findall(text):
        inner = annotation[1:-1]
        for name, pattern in EVENT_PATTERNS.items():
            if pattern.search(inner):
                counts[f"format_{name}_n"] += 1
    counts["format_events_n"] = sum(counts.values())
    counts["format_unclear_n"] = len(_UNCLEAR_RE.findall(text))
    return counts


def speech_features(text: str) -> dict[str, float]:
    """Features from clean PAT text only."""
    words = tokenize(clean_pat_text(text))
    fillers_n = count_fillers(words)
    return {
        "speech_pat_words": len(words),
        "speech_fillers_n": fillers_n,
        "speech_fillers_per_100w": 100 * fillers_n / len(words) if words else math.nan,
    }


def format_features(text: str) -> dict[str, float]:
    """Transcription-format markers over the whole transcript (leakage check only)."""
    pauses_n, pauses_total_s = extract_pauses(text)
    return {
        "format_has_labels": has_labels(text),
        "format_oth_lines": sum(t.speaker == "OTH" for t in parse_transcript(text)),
        "format_pauses_n": pauses_n,
        "format_pauses_total_s": pauses_total_s,
        **count_events(text),
    }


def summarize(text: str) -> dict[str, float]:
    """One dict per transcript: speech_* features and format_* markers."""
    return {**speech_features(text), **format_features(text)}


def asr_paths(ingest: pd.DataFrame, condition: str) -> dict[str, Path]:
    """JSON path per recording key (participant_id__task) in ingest order; asserts one JSON per ingest row."""
    keys = list(ingest["participant_id"] + "__" + ingest["task"])
    asr_dir = ASR_DIRS[condition]
    paths = {p.stem: p for p in asr_dir.glob("*.json")}
    missing, extra = set(keys) - paths.keys(), paths.keys() - set(keys)
    assert not missing and not extra, \
        f"{asr_dir.name}: {len(missing)} recordings without JSON, {len(extra)} unexpected JSON files"
    return {key: paths[key] for key in keys}


def condition_texts(ingest: pd.DataFrame, condition: str) -> dict[str, str]:
    """model_text per recording key (participant_id__task) for one transcript condition.

    ASR conditions assert exactly one JSON per ingest row.
    """
    if condition not in CONDITIONS:
        raise ValueError(f"unknown condition {condition!r}, expected one of {CONDITIONS}")
    if condition == "manual":
        keys = ingest["participant_id"] + "__" + ingest["task"]
        return {key: model_text(read_transcript(ROOT / path))
                for key, path in zip(keys, ingest["transcript_path"])}
    return {key: model_text(json.loads(path.read_text(encoding="utf-8"))["text"])
            for key, path in asr_paths(ingest, condition).items()}


if __name__ == "__main__":
    # Made-up samples for checking by eye; not real data.
    samples = {
        "labelled": (
            "OTH: Name as many animals as you can.\n"
            "PAT: Umm, cat, dog (2\nseconds) er horse (laughs)\n"
            "lion <laugh> (?) (1 second)\n"
            "OTH: Keep going.\n"
            "PAT: (sighs) Hmmm don't know [clears throat]"
        ),
        "unlabelled": "Erm the boy is uh reaching for the cookie jar and the stool is tipping",
        "leading unlabelled": (
            "Well apple, um, banana\n"
            "OTH: Anything else?\n"
            "PAT: Grape (3 seconds) uhh pear"
        ),
    }
    for name, sample in samples.items():
        print(f"\n[{name}]")
        print(f"  clean PAT text: {clean_pat_text(sample)!r}")
        for key, value in summarize(sample).items():
            print(f"  {key:>26}: {value}")
