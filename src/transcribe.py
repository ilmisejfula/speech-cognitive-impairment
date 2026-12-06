"""Speech-to-text for every recording with faster-whisper large-v3 or CrisperWhisper turbo.

Runs in the separate whisper_env (torch, faster-whisper, crisperwhisper, soundfile;
no pandas). Writes one JSON per recording to
cache/asr/<model_dir>/<participant_id>__<task>.json right after it is transcribed,
and skips recordings that already have one.

Usage (from the repo root):
    python src/transcribe.py --model whisper
    python src/transcribe.py --model crisper --limit 20
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import site
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parent.parent
INGEST_PATH = ROOT / "cache" / "ingest.csv"
ASR_DIR = ROOT / "cache" / "asr"
SUBSET_SEED = 0

WHISPER_ID = "Systran/faster-whisper-large-v3"
WHISPER_SETTINGS = {"language": "en", "word_timestamps": True, "beam_size": 5}
CRISPER_ID = "turbo"
CRISPER_SETTINGS = {"mode": "verbatim"}
_FILLER_TAG_RE = re.compile(r"\[(um|uh)\]", re.IGNORECASE)

Words = list[dict[str, float | str | None]]


@dataclass(frozen=True)
class Engine:
    model_id: str
    engine: str
    out_dir: Path
    settings: dict
    run: Callable[[Path], tuple[str, str, Words]]


def add_nvidia_dll_dirs() -> None:
    """Make pip-installed cuBLAS/cuDNN DLLs findable on Windows."""
    for packages in [*site.getsitepackages(), site.getusersitepackages()]:
        for bin_dir in Path(packages).glob("nvidia/*/bin"):
            if hasattr(os, "add_dll_directory"):
                os.add_dll_directory(str(bin_dir))
            os.environ["PATH"] = f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}"


def whisper_engine() -> Engine:
    from faster_whisper import WhisperModel

    model = WhisperModel(WHISPER_ID, device="cuda", compute_type="float16")

    def run(path: Path) -> tuple[str, str, Words]:
        segments, _ = model.transcribe(str(path), **WHISPER_SETTINGS)
        segments = list(segments)
        text = " ".join(s.text.strip() for s in segments)
        words = [
            {"word": w.word.strip(), "start": w.start, "end": w.end}
            for s in segments for w in (s.words or [])
        ]
        return text, text, words

    return Engine(WHISPER_ID, "faster-whisper", ASR_DIR / "whisper_large_v3", WHISPER_SETTINGS, run)


def untag_fillers(text: str) -> str:
    """[um] and [uh] become plain um and uh; other bracketed tags are kept."""
    return _FILLER_TAG_RE.sub(lambda m: m.group(1).lower(), text)


def crisper_engine() -> Engine:
    from crisperwhisper import CrisperWhisperModel

    model = CrisperWhisperModel(CRISPER_ID, backend="transformers")

    def run(path: Path) -> tuple[str, str, Words]:
        text_raw = model.transcribe(str(path), **CRISPER_SETTINGS).text
        return untag_fillers(text_raw), text_raw, []

    return Engine(CRISPER_ID, "crisperwhisper-transformers", ASR_DIR / "crisperwhisper2_turbo",
                  CRISPER_SETTINGS, run)


ENGINES = {"whisper": whisper_engine, "crisper": crisper_engine}


def load_recordings(limit: int | None) -> list[dict[str, str]]:
    """Rows of ingest.csv; with a limit, the first N of a fixed seeded shuffle."""
    with INGEST_PATH.open(newline="", encoding="utf-8") as f:
        rows = [
            {"participant_id": r["participant_id"], "task": r["task"], "audio_path": r["audio_path"]}
            for r in csv.DictReader(f)
        ]
    if limit is None:
        return rows
    random.Random(SUBSET_SEED).shuffle(rows)
    return rows[:limit]


def transcribe(engine: Engine, row: dict[str, str]) -> dict:
    """Transcribe one recording; returns the JSON record."""
    audio_path = ROOT / row["audio_path"]
    audio_s = sf.info(str(audio_path)).duration
    start = time.perf_counter()
    text, text_raw, words = engine.run(audio_path)
    compute_s = time.perf_counter() - start
    return {
        "participant_id": row["participant_id"],
        "task": row["task"],
        "model_id": engine.model_id,
        "engine": engine.engine,
        "settings": engine.settings,
        "text": text,
        "text_raw": text_raw,
        "words": words,
        "audio_s": audio_s,
        "compute_s": compute_s,
    }


def save_json(record: dict, path: Path) -> None:
    """Write via a temporary file so an interrupted write never looks complete."""
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", choices=list(ENGINES), required=True)
    parser.add_argument("--limit", type=int, help="first N recordings of a fixed seeded subset")
    args = parser.parse_args()

    assert torch.cuda.is_available(), "CUDA is required"
    add_nvidia_dll_dirs()
    engine = ENGINES[args.model]()
    engine.out_dir.mkdir(parents=True, exist_ok=True)
    recordings = load_recordings(args.limit)

    done = skipped = errors = 0
    audio_total = compute_total = 0.0
    for i, row in enumerate(recordings, start=1):
        key = f"{row['participant_id']}__{row['task']}"
        out_path = engine.out_dir / f"{key}.json"
        if out_path.exists():
            skipped += 1
            continue
        try:
            record = transcribe(engine, row)
        except Exception as error:
            errors += 1
            print(f"[{i}/{len(recordings)}] ERROR {key}: {type(error).__name__}")
            continue
        save_json(record, out_path)
        done += 1
        audio_total += record["audio_s"]
        compute_total += record["compute_s"]
        print(f"[{i}/{len(recordings)}] {key}: {record['audio_s']:.1f} s audio, "
              f"{record['compute_s']:.1f} s compute")

    rtf = compute_total / audio_total if audio_total else 0.0
    print(f"\nModel: {engine.model_id} ({engine.engine})")
    print(f"Done this run: {done}; skipped (already present): {skipped}; errors: {errors}")
    print(f"Audio: {audio_total:.1f} s; compute: {compute_total:.1f} s; real-time factor: {rtf:.3f}")
    print(f"Peak GPU memory (torch): {torch.cuda.max_memory_allocated() / 1024**2:.0f} MB")


if __name__ == "__main__":
    main()
