"""Hand-made text features per transcript, computed from transcripts.model_text only.

Reads participant_id, task and transcript_path from cache/ingest.csv, takes the text of one
transcript condition from transcripts.condition_texts and writes cache/features_<text>.csv.
No labels or other metadata are read or written.

Usage (from the repo root):
    python src/features.py
    python src/features.py --text whisper
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import spacy
from spacy.tokens import Doc, Token
from spacy.vocab import Vocab

import transcripts

ROOT = Path(__file__).resolve().parent.parent
INGEST_PATH = ROOT / "cache" / "ingest.csv"
INPUT_COLUMNS = ["participant_id", "task", "transcript_path"]
KEY_COLUMNS = ["participant_id", "task"]

POS_GROUPS = {
    "noun": {"NOUN", "PROPN"},
    "verb": {"VERB", "AUX"},
    "pron": {"PRON"},
    "adj": {"ADJ"},
    "adv": {"ADV"},
    "det": {"DET"},
}
FEATURE_COLUMNS = [
    "speech_pat_words",
    "speech_fillers_per_100w",
    "speech_repetitions_per_100w",
    "speech_ttr",
    *[f"speech_pos_{name}" for name in POS_GROUPS],
    "speech_dep_dist_mean",
    "speech_tree_depth_mean",
]
SFT_COLUMNS = [
    "speech_sft_items",
    "speech_sft_switches",
    "speech_sft_cluster_size_mean",
    "speech_sft_similarity_mean",
]
FEATURE_COLUMNS += SFT_COLUMNS


def ratio(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def is_filler(word: str) -> bool:
    return transcripts.count_fillers([word]) > 0


def count_repetitions(words: list[str]) -> int:
    """Adjacent identical tokens, ignoring fillers."""
    return sum(
        cur == prev and not is_filler(cur) and not is_filler(prev)
        for prev, cur in zip(words, words[1:])
    )


def lexical_features(words: list[str]) -> dict[str, float]:
    n = len(words)
    return {
        "speech_pat_words": n,
        "speech_fillers_per_100w": 100 * ratio(transcripts.count_fillers(words), n),
        "speech_repetitions_per_100w": 100 * ratio(count_repetitions(words), n),
        "speech_ttr": ratio(len(set(words)), n),
    }


def pos_features(doc: Doc) -> dict[str, float]:
    tokens = [t for t in doc if not t.is_space]
    return {
        f"speech_pos_{name}": ratio(sum(t.pos_ in tags for t in tokens), len(tokens))
        for name, tags in POS_GROUPS.items()
    }


def token_depth(token: Token) -> int:
    depth = 0
    while token.head.i != token.i:
        token = token.head
        depth += 1
    return depth


def syntax_features(doc: Doc) -> dict[str, float]:
    distances = [abs(t.i - t.head.i) for t in doc if t.head.i != t.i]
    depths = [max(token_depth(t) for t in sent) for sent in doc.sents if len(sent)]
    return {
        "speech_dep_dist_mean": ratio(sum(distances), len(distances)),
        "speech_tree_depth_mean": ratio(sum(depths), len(depths)),
    }


def sft_candidates(doc: Doc) -> list[str]:
    """Lower-cased NOUN/PROPN tokens in order, without "um" and immediate repeats."""
    words = [t.text.lower() for t in doc if t.pos_ in POS_GROUPS["noun"]]
    words = [w for w in words if w != "um"]
    return [w for i, w in enumerate(words) if i == 0 or w != words[i - 1]]


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return ratio(float(np.dot(a, b)), float(np.linalg.norm(a) * np.linalg.norm(b)))


def count_switches(similarities: list[float]) -> int:
    """Local minima of neighbouring-item similarity; first and last pairs excluded."""
    s = similarities
    return sum(s[k] < s[k - 1] and s[k] < s[k + 1] for k in range(1, len(s) - 1))


def sft_features(items: list[str], vocab: Vocab) -> dict[str, float]:
    vectors = [vocab.get_vector(w) for w in items]
    similarities = [cosine(a, b) for a, b in zip(vectors, vectors[1:])]
    switches = count_switches(similarities)
    return {
        "speech_sft_items": len(items),
        "speech_sft_switches": switches,
        "speech_sft_cluster_size_mean": ratio(len(items), switches + 1),
        "speech_sft_similarity_mean": ratio(sum(similarities), len(similarities)),
    }


def features_path(text: str) -> Path:
    return ROOT / "cache" / f"features_{text}.csv"


def build_features(ingest: pd.DataFrame, text: str) -> tuple[pd.DataFrame, int, int]:
    """One row of features per (participant_id, task), plus SFT noun and no-vector counts."""
    nlp = spacy.load("en_core_web_sm", disable=["ner", "lemmatizer"])
    vocab = spacy.load("en_core_web_md").vocab
    by_key = transcripts.condition_texts(ingest, text)
    texts = [by_key[key] for key in ingest["participant_id"] + "__" + ingest["task"]]
    rows = []
    nouns_total = nouns_no_vector = 0
    for task, text, doc in zip(ingest["task"], texts, nlp.pipe(texts, batch_size=64)):
        sft = dict.fromkeys(SFT_COLUMNS, 0.0)
        if task == "SFT":
            candidates = sft_candidates(doc)
            items = [w for w in candidates if vocab.has_vector(w)]
            nouns_total += len(candidates)
            nouns_no_vector += len(candidates) - len(items)
            sft = sft_features(items, vocab)
        rows.append({
            **lexical_features(transcripts.tokenize(text)),
            **pos_features(doc),
            **syntax_features(doc),
            **sft,
        })
    features = pd.DataFrame(rows, columns=FEATURE_COLUMNS)
    features = pd.concat([ingest[KEY_COLUMNS].reset_index(drop=True), features], axis=1)
    return features, nouns_total, nouns_no_vector


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--text", choices=transcripts.CONDITIONS, default="manual",
                        help="transcript condition the features are computed from")
    args = parser.parse_args()
    out_path = features_path(args.text)

    start = time.perf_counter()
    ingest = pd.read_csv(INGEST_PATH, usecols=INPUT_COLUMNS)[INPUT_COLUMNS]
    features, nouns_total, nouns_no_vector = build_features(ingest, args.text)

    assert len(features) == len(ingest), f"{len(features)} rows, expected {len(ingest)}"
    assert not features.duplicated(KEY_COLUMNS).any(), "duplicate (participant_id, task) pairs"
    assert not features.isna().any().any(), "missing values in features"

    features.to_csv(out_path, index=False)
    print(f"Saved {out_path.relative_to(ROOT).as_posix()}: "
          f"{len(features):,} rows, {features.shape[1]} columns, "
          f"{time.perf_counter() - start:.1f} s")
    print(f"SFT noun tokens: {nouns_total:,}; share dropped for no vector: "
          f"{ratio(nouns_no_vector, nouns_total):.3f}")


if __name__ == "__main__":
    main()
