"""WavLM Base Plus embedding per recording: time-mean of the last hidden state.

Runs in ml_env_2 on the GPU. The model is used as given (eval mode, no gradients, no
fine-tuning). Every ingest row is embedded, test rows included, because nothing is fitted.
Audio is split into 30-second pieces so nothing is cut; the pieces' time-means are combined
as a mean weighted by piece length. Each recording is saved to
cache/audio/wavlm_base_plus/<participant_id>__<task>.npy right away and skipped on a restart;
once all are present, cache/audio/wavlm_base_plus.csv is written in ingest order.

Usage (from the repo root):
    python src/audio_embed.py --limit 20
    python src/audio_embed.py
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path
from typing import TYPE_CHECKING

os.environ["USE_HUB_KERNELS"] = "NO"

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from dotenv import load_dotenv
from transformers import AutoFeatureExtractor, AutoModel

from evaluation import INGEST_PATH, ROOT

if TYPE_CHECKING:
    from transformers import SequenceFeatureExtractor

MODEL_NAME = "microsoft/wavlm-base-plus"
EMBED_DIR = ROOT / "cache" / "audio" / "wavlm_base_plus"
OUT_PATH = ROOT / "cache" / "audio" / "wavlm_base_plus.csv"
KEY_COLUMNS = ["participant_id", "task"]
SAMPLE_RATE = 16_000
PIECE_S = 30
MIN_PIECE_S = 1
N_DIMS = 768
EMBED_COLUMNS = [f"wavlm_{i}" for i in range(N_DIMS)]
DEVICE = torch.device("cuda")


def piece_bounds(n_samples: int) -> list[tuple[int, int]]:
    """30-second pieces covering every sample; a last piece under 1 second joins the one before."""
    starts = list(range(0, n_samples, PIECE_S * SAMPLE_RATE))
    if len(starts) > 1 and n_samples - starts[-1] < MIN_PIECE_S * SAMPLE_RATE:
        starts.pop()
    return list(zip(starts, [*starts[1:], n_samples]))


@torch.no_grad()
def embed(model: torch.nn.Module, extractor: SequenceFeatureExtractor, audio: np.ndarray) -> np.ndarray:
    """Mean over the pieces, weighted by piece length, of each piece's time-mean last hidden state."""
    means, lengths = [], []
    for begin, end in piece_bounds(len(audio)):
        inputs = extractor(audio[begin:end], sampling_rate=SAMPLE_RATE, return_tensors="pt").to(DEVICE)
        means.append(model(**inputs).last_hidden_state[0].mean(dim=0).cpu().numpy())
        lengths.append(end - begin)
    return np.average(means, axis=0, weights=lengths)


def save_npy(vector: np.ndarray, path: Path) -> None:
    """Write via a temporary file so an interrupted write never looks complete."""
    tmp = path.with_suffix(".npy.tmp")
    with tmp.open("wb") as f:
        np.save(f, vector)
    os.replace(tmp, path)


def write_csv(ingest: pd.DataFrame) -> None:
    """All embeddings in ingest order; asserts exactly one file per ingest row."""
    keys = list(ingest["participant_id"] + "__" + ingest["task"])
    paths = {p.stem: p for p in EMBED_DIR.glob("*.npy")}
    missing, extra = set(keys) - paths.keys(), paths.keys() - set(keys)
    assert not missing and not extra, \
        f"{EMBED_DIR.name}: {len(missing)} recordings without .npy, {len(extra)} unexpected .npy files"
    vectors = np.stack([np.load(paths[key]) for key in keys])
    assert vectors.shape == (len(keys), N_DIMS) and np.isfinite(vectors).all(), "invalid embeddings"
    embeddings = pd.DataFrame(vectors, columns=EMBED_COLUMNS)
    pd.concat([ingest[KEY_COLUMNS].reset_index(drop=True), embeddings], axis=1).to_csv(OUT_PATH, index=False)
    print(f"Saved {OUT_PATH.relative_to(ROOT).as_posix()}: {len(keys):,} rows, {N_DIMS} dimensions")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--limit", type=int, help="process only the first N recordings (for timing)")
    args = parser.parse_args()
    assert torch.cuda.is_available(), "CUDA is required"

    start = time.perf_counter()
    load_dotenv(ROOT / ".env", override=True)
    token = os.getenv("HF_TOKEN")
    extractor = AutoFeatureExtractor.from_pretrained(MODEL_NAME, token=token)
    model = AutoModel.from_pretrained(MODEL_NAME, token=token).to(DEVICE).eval()
    EMBED_DIR.mkdir(parents=True, exist_ok=True)

    ingest = pd.read_csv(INGEST_PATH, usecols=[*KEY_COLUMNS, "audio_path"])
    rows = ingest if args.limit is None else ingest.head(args.limit)
    done = skipped = 0
    audio_total = 0.0
    for i, row in enumerate(rows.itertuples(), start=1):
        key = f"{row.participant_id}__{row.task}"
        out_path = EMBED_DIR / f"{key}.npy"
        if out_path.exists():
            skipped += 1
            continue
        audio, rate = sf.read(ROOT / row.audio_path, dtype="float32")
        assert rate == SAMPLE_RATE and audio.ndim == 1, \
            f"{key}: expected 16 kHz mono, got {rate} Hz with shape {audio.shape}"
        vector = embed(model, extractor, audio)
        assert vector.shape == (N_DIMS,) and np.isfinite(vector).all(), f"{key}: invalid embedding"
        save_npy(vector, out_path)
        done += 1
        audio_total += len(audio) / SAMPLE_RATE
        print(f"[{i}/{len(rows)}] {key}: {len(audio) / SAMPLE_RATE:.1f} s audio")

    print(f"\nModel: {MODEL_NAME}")
    print(f"Done this run: {done}; skipped (already present): {skipped}")
    print(f"Audio: {audio_total:.1f} s; run: {time.perf_counter() - start:.1f} s")
    print(f"Peak GPU memory (torch): {torch.cuda.max_memory_allocated() / 1024**2:.0f} MB")
    if args.limit is None:
        write_csv(ingest)


if __name__ == "__main__":
    main()
