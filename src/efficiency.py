"""Efficiency table (Table D): time each pipeline stage on a fixed subset of 10 training recordings.

The subset is drawn from the training rows of cache/ingest.csv with random_state 42, stratified
by task; test recordings are never used. Every stage runs in its own process (the speech-to-text
stages in whisper_env, the rest in this environment), so peak RAM (peak working set) and peak GPU
memory belong to that stage alone. Stages use the existing functions:

    transcript cleaning   transcripts.model_text on the manual transcripts
    Whisper               transcribe.whisper_engine (faster-whisper large-v3)
    CrisperWhisper        transcribe.crisper_engine (CrisperWhisper 2.0 turbo)
    hand-made features    the per-transcript feature functions of features.py (spaCy)
    pause features        pauses.pause_features on this run's Whisper word timings
    WavLM embeddings      audio_embed.embed
    System A predict      system_a.make_model, binary setting per task as chosen by cross-validation
    System B predict      system_b.tokenize_task / predict_windows / mean_by_owner with one model per
                          task, trained beforehand with system_b.train_full (binary, seed 42)
    audio model predict   system_c.make_model, binary C per task as chosen by cross-validation
    System C fusion       system_c.FUSION_WEIGHT applied to the two predictions above

The models of System A, System B and the audio model are trained on the training split without
the subset's participants. Model stages first run one warm-up item (the subset's first
recording), which is left out of the timing; then all 10 recordings are timed one at a time.
Model loading is timed separately. System B training time comes from the existing logs (the
A3 grid run and the A4 test runs); the fits made here are reported as well.

All intermediate outputs go to a temporary folder outside the repository, deleted at the end;
nothing is written to cache/. Writes results/A4_efficiency.csv (aggregate only),
figures/A4_efficiency.png and a run folder, and logs one W&B run tagged efficiency.

Usage (from the repo root, on an idle PC):
    python src/efficiency.py
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = Path(__file__).resolve()
RESULTS_PATH = ROOT / "results" / "A4_efficiency.csv"
FIGURE_PATH = ROOT / "figures" / "A4_efficiency.png"
SUBSET_SIZE = 10
SUBSET_SEED = 42
B_SEED = 42
LABEL_SET = "binary"
WANDB_TAG = "efficiency"
PROTECTED = ["cache/asr", "cache/audio", "cache/system_b", "cache/features_*.csv"]

# (stage, label, environment, device); in pipeline order.
STAGES = [
    ("cleaning", "transcript cleaning", "ml", "CPU"),
    ("whisper", "Whisper large-v3 (faster-whisper)", "whisper", "GPU"),
    ("crisper", "CrisperWhisper 2.0 turbo", "whisper", "GPU"),
    ("features", "hand-made features", "ml", "CPU"),
    ("pauses", "pause features", "ml", "CPU"),
    ("wavlm", "WavLM embeddings", "ml", "GPU"),
    ("system_a", "System A predict", "ml", "CPU"),
    ("system_b_train", None, "ml", "GPU"),
    ("system_b", "System B predict", "ml", "GPU"),
    ("audio", "audio model predict", "ml", "CPU"),
    ("system_c", "System C fusion", "ml", "CPU"),
]
PACKAGES = {
    "ml": ["torch", "transformers", "scikit-learn", "spacy", "en_core_web_sm", "en_core_web_md", "numpy",
           "pandas", "soundfile", "psutil"],
    "whisper": ["torch", "faster-whisper", "ctranslate2", "crisperwhisper", "transformers", "soundfile",
                "psutil"],
}
COLUMNS = ["kind", "item", "device", "env", "n_recordings", "audio_s", "load_s", "total_s", "s_per_recording",
           "rtf", "recordings_per_min", "peak_gpu_mb_torch", "peak_gpu_mb_device", "peak_ram_mb", "n_models",
           "s_per_model", "source", "notes"]


# ---------------------------------------------------------------- stage workers (one process each)

def read_json(path: Path) -> object:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(obj: object, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj), encoding="utf-8")


def time_items(run: Callable[[dict], object], items: list[dict], warmup: bool) -> tuple[float, list]:
    """Runs every item once, timed; with warmup the first item is run once more beforehand, untimed."""
    if warmup:
        run(items[0])
    outputs = []
    start = time.perf_counter()
    for item in items:
        outputs.append(run(item))
    return time.perf_counter() - start, outputs


def versions(env: str) -> dict[str, str]:
    found = {"python": platform.python_version()}
    for name in PACKAGES[env]:
        try:
            found[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            found[name] = "not installed"
    return found


def torch_peak_mb() -> float | None:
    import torch
    return torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_initialized() else None


def stage_cleaning(work: Path, items: list[dict]) -> dict:
    import transcripts
    total, texts = time_items(
        lambda r: transcripts.model_text(transcripts.read_transcript(ROOT / r["transcript_path"])), items, False)
    write_json(texts, work / "texts.json")
    return {"total_s": total, "warmup": False, "notes": "manual transcripts, read and cleaned to model_text"}


def stage_asr(work: Path, items: list[dict], model: str) -> dict:
    import torch
    import transcribe
    assert torch.cuda.is_available(), "CUDA is required"
    transcribe.add_nvidia_dll_dirs()
    start = time.perf_counter()
    engine = transcribe.ENGINES[model]()
    load_s = time.perf_counter() - start
    total, records = time_items(lambda r: transcribe.transcribe(engine, r), items, True)
    for i, record in enumerate(records):
        write_json({"text": record["text"], "words": record["words"]}, work / "asr" / model / f"{i}.json")
    notes = {"whisper": "faster-whisper (CTranslate2) float16, beam 5, word timestamps; torch peak does not "
                        "include CTranslate2 memory, see peak_gpu_mb_device",
             "crisper": "transformers backend, verbatim mode"}[model]
    return {"load_s": load_s, "total_s": total, "warmup": True, "model_id": engine.model_id, "notes": notes,
            "torch_cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0)}


def stage_features(work: Path, items: list[dict]) -> dict:
    import numpy as np
    import pandas as pd
    import spacy

    import features
    import transcripts
    start = time.perf_counter()
    nlp = spacy.load("en_core_web_sm", disable=["ner", "lemmatizer"])
    vocab = spacy.load("en_core_web_md").vocab
    load_s = time.perf_counter() - start
    texts = read_json(work / "texts.json")
    jobs = [{"task": r["task"], "text": t} for r, t in zip(items, texts)]

    def run(job: dict) -> dict:
        doc = nlp(job["text"])
        sft = dict.fromkeys(features.SFT_COLUMNS, 0.0)
        if job["task"] == "SFT":
            sft = features.sft_features([w for w in features.sft_candidates(doc) if vocab.has_vector(w)], vocab)
        return {**features.lexical_features(transcripts.tokenize(job["text"])), **features.pos_features(doc),
                **features.syntax_features(doc), **sft}

    total, rows = time_items(run, jobs, True)
    write_json(rows, work / "features.json")
    fresh = pd.DataFrame(rows, columns=features.FEATURE_COLUMNS)
    cached = pd.read_csv(features.features_path("manual"))
    keys = [f"{r['participant_id']}__{r['task']}" for r in items]
    cached = cached.set_index(cached["participant_id"] + "__" + cached["task"]).loc[keys, features.FEATURE_COLUMNS]
    diff = float(np.abs(fresh.to_numpy(float) - cached.to_numpy(float)).max())
    return {"load_s": load_s, "total_s": total, "warmup": True, "check_max_abs_diff_vs_cache": diff,
            "notes": "spaCy en_core_web_sm (parser, tagger) and en_core_web_md vectors, manual model_text"}


def stage_pauses(work: Path, items: list[dict]) -> dict:
    import pauses
    total, rows = time_items(
        lambda r: pauses.pause_features(read_json(work / "asr" / "whisper" / f"{r['index']}.json")["words"]),
        items, False)
    write_json(rows, work / "pauses.json")
    return {"total_s": total, "warmup": False, "notes": "from this run's Whisper word timings, JSON read included"}


def stage_wavlm(work: Path, items: list[dict]) -> dict:
    import os

    import numpy as np
    import pandas as pd
    import soundfile as sf
    import torch
    from dotenv import load_dotenv
    from transformers import AutoFeatureExtractor, AutoModel

    import audio_embed
    assert torch.cuda.is_available(), "CUDA is required"
    start = time.perf_counter()
    load_dotenv(ROOT / ".env", override=True)
    token = os.getenv("HF_TOKEN")
    extractor = AutoFeatureExtractor.from_pretrained(audio_embed.MODEL_NAME, token=token)
    model = AutoModel.from_pretrained(audio_embed.MODEL_NAME, token=token).to(audio_embed.DEVICE).eval()
    load_s = time.perf_counter() - start

    def run(row: dict) -> np.ndarray:
        audio, rate = sf.read(ROOT / row["audio_path"], dtype="float32")
        assert rate == audio_embed.SAMPLE_RATE and audio.ndim == 1, "expected 16 kHz mono"
        return audio_embed.embed(model, extractor, audio)

    total, vectors = time_items(run, items, True)
    vectors = np.stack(vectors)
    np.save(work / "wavlm.npy", vectors)
    cached = pd.read_csv(audio_embed.OUT_PATH)
    keys = [f"{r['participant_id']}__{r['task']}" for r in items]
    cached = cached.set_index(cached["participant_id"] + "__" + cached["task"]).loc[keys, audio_embed.EMBED_COLUMNS]
    diff = float(np.abs(vectors - cached.to_numpy()).max())
    return {"load_s": load_s, "total_s": total, "warmup": True, "check_max_abs_diff_vs_cache": diff,
            "notes": f"{audio_embed.MODEL_NAME}, 30 s pieces, audio read included"}


def training_without_subset(items: list[dict]):
    """Training rows (cache/folds.csv participants) without the subset's participants."""
    from evaluation import load_training
    ingest, train = load_training()
    subset_ids = {r["participant_id"] for r in items}
    return ingest, train[~train["participant_id"].isin(subset_ids)].reset_index(drop=True)


def chosen_rows(path: Path):
    """Setting columns of the binary, all-styles rows per task (chosen by cross-validation)."""
    import pandas as pd

    from evaluation import TASKS
    table = pd.read_csv(path)
    rows = table[(table["label_set"] == LABEL_SET) & (table["style"] == "all") & table["task"].isin(TASKS)]
    assert sorted(rows["task"]) == sorted(TASKS), f"{path.name}: expected one binary row per task"
    return rows.set_index("task")


def stage_system_a(work: Path, items: list[dict]) -> dict:
    import numpy as np
    import pandas as pd

    import system_a
    from evaluation import RESULTS_DIR, TASKS, task_frame
    ingest, train = training_without_subset(items)
    train, speech_cols = system_a.add_inputs(train, ingest, "clean", False)
    chosen = chosen_rows(RESULTS_DIR / "A4_test_system_a_manual.csv")
    start = time.perf_counter()
    models = {}
    for task in TASKS:
        r = chosen.loc[task]
        setting = system_a.Setting(float(r["C"]), tuple(int(x) for x in str(r["ngram_range"]).split(",")),
                                   int(float(r["min_df"])))
        frame = task_frame(train, task)
        X = frame[["text", *speech_cols]]
        system_a.check_features(X)
        models[task] = system_a.make_model(setting, speech_cols).fit(X, frame[system_a.LABEL_SETS[LABEL_SET]])
    fit_s = time.perf_counter() - start
    texts, feats = read_json(work / "texts.json"), read_json(work / "features.json")
    jobs = [{"task": r["task"], "X": pd.DataFrame([{"text": t, **f}])[["text", *speech_cols]]}
            for r, t, f in zip(items, texts, feats)]
    total, probas = time_items(lambda j: models[j["task"]].predict_proba(j["X"])[0], jobs, True)
    write_json([p.tolist() for p in probas], work / "system_a.json")
    assert all(np.isfinite(p).all() for p in probas)
    return {"total_s": total, "warmup": True, "fit_s": fit_s, "n_models": len(models),
            "n_train_transcripts": len(train),
            "notes": "TF-IDF + speech_* features + logistic regression, binary, settings chosen by "
                     "cross-validation (as in A4_test_system_a_manual.csv), manual text"}


def stage_system_b_train(work: Path, items: list[dict]) -> dict:
    """One binary model per task with system_b.train_full; its final predict call saves the weights."""
    import numpy as np
    import pandas as pd
    import torch
    from transformers import AutoTokenizer, DataCollatorWithPadding
    from transformers.utils import logging as hf_logging

    import system_b
    import transcripts
    from evaluation import LABEL_SETS, TASKS, task_frame
    assert torch.cuda.is_available(), "System B needs a CUDA GPU"
    hf_logging.set_verbosity_error()
    _, train = training_without_subset(items)
    train["text"] = [transcripts.model_text(transcripts.read_transcript(ROOT / p)) for p in train["transcript_path"]]
    subset = pd.DataFrame(items)
    subset["text"] = read_json(work / "texts.json")
    chosen = system_b.read_chosen()
    tokenizer = AutoTokenizer.from_pretrained(system_b.MODEL_NAME)
    collator = DataCollatorWithPadding(tokenizer)
    classes = np.array(sorted(train[LABEL_SETS[LABEL_SET]].unique()))
    original = system_b.predict_windows
    seconds, n_windows = {}, 0
    try:
        for task in TASKS:
            out_dir = work / "system_b" / task

            def predict_and_save(model, data, collator_, out_dir=out_dir):
                model.save_pretrained(out_dir)
                return original(model, data, collator_)

            system_b.predict_windows = predict_and_save
            train_tw = system_b.tokenize_task(tokenizer, task_frame(train, task))
            subset_tw = system_b.tokenize_task(tokenizer, subset[subset["task"] == task].reset_index(drop=True))
            labels = np.searchsorted(classes, train_tw.frame[LABEL_SETS[LABEL_SET]].to_numpy())
            start = time.perf_counter()
            system_b.train_full(train_tw, subset_tw, labels, classes, chosen[f"{LABEL_SET}/{task}"], B_SEED, collator)
            seconds[task] = time.perf_counter() - start
            n_windows += len(train_tw.windows)
            assert (out_dir / "config.json").exists(), f"{task}: weights not saved"
    finally:
        system_b.predict_windows = original
    tokenizer.save_pretrained(work / "system_b" / "tokenizer")
    return {"total_s": sum(seconds.values()), "n_models": len(seconds), "n_train_transcripts": len(train),
            "n_train_windows": n_windows, "warmup": False,
            "settings": {task: system_b.setting_text(chosen[f"{LABEL_SET}/{task}"]) for task in TASKS}}


def stage_system_b(work: Path, items: list[dict]) -> dict:
    import numpy as np
    import pandas as pd
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding
    from transformers.utils import logging as hf_logging

    import system_b
    from evaluation import TASKS
    assert torch.cuda.is_available(), "System B needs a CUDA GPU"
    hf_logging.set_verbosity_error()
    start = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(str(work / "system_b" / "tokenizer"))
    collator = DataCollatorWithPadding(tokenizer)
    models = {task: AutoModelForSequenceClassification.from_pretrained(str(work / "system_b" / task))
              .to(system_b.DEVICE).eval() for task in TASKS}
    load_s = time.perf_counter() - start
    texts = read_json(work / "texts.json")
    jobs = [{"task": r["task"], "frame": pd.DataFrame({"text": [t]})} for r, t in zip(items, texts)]
    n_windows = []

    def run(job: dict) -> np.ndarray:
        tw = system_b.tokenize_task(tokenizer, job["frame"])
        n_windows.append(len(tw.windows))
        return system_b.mean_by_owner(system_b.predict_windows(models[job["task"]], tw.windows, collator),
                                      tw.owner, 1)[0]

    total, probas = time_items(run, jobs, True)
    write_json([p.tolist() for p in probas], work / "system_b.json")
    return {"load_s": load_s, "total_s": total, "warmup": True,
            "notes": f"{system_b.MODEL_NAME}, one binary model per task (seed {B_SEED}), fp16 autocast, "
                     f"{sum(n_windows[1:])} windows of at most {system_b.MAX_LENGTH} tokens, tokenization included"}


def stage_audio(work: Path, items: list[dict]) -> dict:
    import numpy as np

    import audio_embed
    import system_c
    from evaluation import LABEL_SETS, RESULTS_DIR, TASKS, task_frame
    ingest, train = training_without_subset(items)
    train = system_c.add_embeddings(train, system_c.load_embeddings(ingest))
    chosen = chosen_rows(RESULTS_DIR / "A4_test_audio_manual.csv")
    start = time.perf_counter()
    models = {}
    for task in TASKS:
        frame = task_frame(train, task)
        models[task] = system_c.make_model(float(chosen.loc[task, "C"])).fit(
            frame[audio_embed.EMBED_COLUMNS].to_numpy(), frame[LABEL_SETS[LABEL_SET]].to_numpy())
    fit_s = time.perf_counter() - start
    vectors = np.load(work / "wavlm.npy")
    jobs = [{"task": r["task"], "x": vectors[i:i + 1]} for i, r in enumerate(items)]
    total, probas = time_items(lambda j: models[j["task"]].predict_proba(j["x"])[0], jobs, True)
    write_json([p.tolist() for p in probas], work / "audio.json")
    return {"total_s": total, "warmup": True, "fit_s": fit_s, "n_models": len(models),
            "n_train_transcripts": len(train),
            "notes": "StandardScaler + logistic regression on this run's WavLM embeddings, binary, C chosen by "
                     "cross-validation (as in A4_test_audio_manual.csv)"}


def stage_system_c(work: Path, items: list[dict]) -> dict:
    import numpy as np

    from system_c import FUSION_WEIGHT
    b, audio = np.array(read_json(work / "system_b.json")), np.array(read_json(work / "audio.json"))
    jobs = [{"b": b[i], "a": audio[i]} for i in range(len(items))]
    total, fused = time_items(lambda j: FUSION_WEIGHT * j["b"] + (1 - FUSION_WEIGHT) * j["a"], jobs, False)
    assert np.allclose(np.sum(fused, axis=1), 1)
    return {"total_s": total, "warmup": False, "notes": f"{FUSION_WEIGHT} x System B + {1 - FUSION_WEIGHT} x audio"}


WORKERS = {
    "cleaning": stage_cleaning,
    "whisper": lambda work, items: stage_asr(work, items, "whisper"),
    "crisper": lambda work, items: stage_asr(work, items, "crisper"),
    "features": stage_features,
    "pauses": stage_pauses,
    "wavlm": stage_wavlm,
    "system_a": stage_system_a,
    "system_b_train": stage_system_b_train,
    "system_b": stage_system_b,
    "audio": stage_audio,
    "system_c": stage_system_c,
}


def run_worker(stage: str, work: Path, env: str) -> None:
    items = read_json(work / "subset.json")
    result = WORKERS[stage](work, items)
    result["peak_ram_mb"] = psutil.Process().memory_info().peak_wset / 2**20
    if "torch" in sys.modules:
        import torch
        result["peak_gpu_mb_torch"] = torch_peak_mb()
        result["torch_cuda"] = torch.version.cuda
    result["versions"] = versions(env)
    write_json(result, work / f"result_{stage}.json")


# ---------------------------------------------------------------- orchestration

class GpuMonitor:
    """Device memory in use (nvidia-smi, every 100 ms) while a stage runs, above the reading just before."""

    def __enter__(self) -> GpuMonitor:
        self.baseline = gpu_query()["memory_used_mb"]
        self.samples: list[float] = []
        self.proc = subprocess.Popen(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-lms", "100"],
            stdout=subprocess.PIPE, text=True)
        self.thread = threading.Thread(target=self._read, daemon=True)
        self.thread.start()
        return self

    def _read(self) -> None:
        for line in self.proc.stdout:
            if line.strip():
                self.samples.append(float(line))

    def __exit__(self, *exc: object) -> None:
        self.proc.terminate()
        self.proc.wait()
        self.thread.join(timeout=5)

    @property
    def peak_mb(self) -> float:
        return max(self.samples, default=self.baseline) - self.baseline


def gpu_query() -> dict:
    fields = ["name", "memory.total", "memory.used", "utilization.gpu", "driver_version"]
    out = subprocess.run(["nvidia-smi", f"--query-gpu={','.join(fields)}", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, check=True).stdout.splitlines()[0]
    name, total, used, util, driver = (s.strip() for s in out.split(","))
    return {"name": name, "memory_total_mb": float(total), "memory_used_mb": float(used),
            "utilization_pct": float(util), "driver": driver}


def cpu_name() -> str:
    try:
        import winreg
        key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
        return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    except OSError:
        return platform.processor()


def protected_state() -> dict[str, tuple[int, int]]:
    """Name, size and modification time of every file under the folders this script must not write to."""
    state = {}
    for pattern in PROTECTED:
        base = ROOT / pattern
        paths = sorted(base.parent.glob(base.name)) if "*" in pattern else [base]
        for path in paths:
            files = path.rglob("*") if path.is_dir() else [path]
            for f in files:
                if f.is_file():
                    st = f.stat()
                    state[f.relative_to(ROOT).as_posix()] = (st.st_size, st.st_mtime_ns)
    return state


def select_subset() -> tuple[list[dict], dict[str, int]]:
    """10 training recordings, stratified by task, random_state 42."""
    import soundfile as sf
    from sklearn.model_selection import train_test_split

    from evaluation import load_training
    ingest, train = load_training()
    test_ids = set(ingest.loc[ingest["split"].str.strip().str.lower() != "train", "participant_id"])
    subset, _ = train_test_split(train, train_size=SUBSET_SIZE, stratify=train["task"], random_state=SUBSET_SEED)
    assert len(subset) == SUBSET_SIZE and not set(subset["participant_id"]) & test_ids, "subset not all training"
    assert (subset["split"].str.strip().str.lower() == "train").all(), "subset not all training"
    items = [{"index": i, "participant_id": r.participant_id, "task": r.task, "audio_path": r.audio_path,
              "transcript_path": r.transcript_path,
              "audio_s": sf.info(str(ROOT / r.audio_path)).duration}
             for i, r in enumerate(subset.merge(ingest_paths(), on=["participant_id", "task"]).itertuples())]
    return items, subset["task"].value_counts().to_dict()


def ingest_paths():
    import pandas as pd

    from evaluation import INGEST_PATH
    return pd.read_csv(INGEST_PATH, usecols=["participant_id", "task", "audio_path"])


def run_stage(stage: str, env: str, work: Path, pythons: dict[str, Path]) -> tuple[dict, float]:
    with GpuMonitor() as monitor:
        start = time.perf_counter()
        done = subprocess.run([str(pythons[env]), str(SCRIPT), "--stage", stage, "--work", str(work)],
                              cwd=ROOT, stdout=subprocess.DEVNULL)
        wall = time.perf_counter() - start
    assert done.returncode == 0, f"stage {stage} failed with exit code {done.returncode}"
    result = read_json(work / f"result_{stage}.json")
    result["peak_gpu_mb_device"] = monitor.peak_mb
    return result, wall


def training_from_logs() -> list[dict]:
    """System B training time from the A3 grid run and the A4 test runs (fresh runs only)."""
    from evaluation import N_FOLDS, RUNS_DIR
    rows = []
    groups: dict[str, list[tuple[float, int, int]]] = {}
    for run_dir in sorted(RUNS_DIR.glob("SpeechCI_SystemB_*")):
        config, metrics = run_dir / "config.json", run_dir / "metrics.json"
        if not (config.exists() and metrics.exists() and (run_dir / "log.txt").exists()):
            continue
        config, metrics = read_json(config), read_json(metrics)
        lines = (run_dir / "log.txt").read_text(encoding="utf-8").splitlines()
        trained = [line for line in lines if re.search(r"seed \d+: .*macro F1", line)]
        if any("from progress file" in line for line in trained):
            continue
        if config.get("mode") == "grid":
            group, per_item = "A3 grid (manual, seed 42, 5 folds, 256 training participants per fold)", N_FOLDS
        elif config.get("split") == "test":
            n_train = config["n_participants"]["train"]
            group, per_item = f"A4 test runs ({n_train} training participants, seeds 42 to 46)", 1
        else:
            continue
        groups.setdefault(group, []).append((metrics["elapsed_s"], len(trained) * per_item, 1))
    for group, entries in groups.items():
        total, models = sum(e[0] for e in entries), sum(e[1] for e in entries)
        rows.append({"kind": "training", "item": f"System B training, {group}", "device": "GPU", "env": "ml_env_2",
                     "total_s": total, "n_models": models, "s_per_model": total / models, "source": "logs",
                     "notes": f"{len(entries)} run(s), elapsed_s from metrics.json; includes tokenization, "
                              "data loading and scoring" + (", per-epoch validation" if "grid" in group else "")})
    return rows


def mb(x: float | None) -> int | None:
    return None if x is None else round(x)


def sig(x: float | None, digits: int = 4) -> float | None:
    return None if x is None else float(f"{x:.{digits}g}")


def stage_rows(results: dict[str, dict], items: list[dict]) -> list[dict]:
    audio_total = sum(r["audio_s"] for r in items)
    rows = []
    for stage, label, env, device in STAGES:
        if label is None:
            continue
        r = results[stage]
        total, n = r["total_s"], len(items)
        uses_audio = stage in {"whisper", "crisper", "wavlm"}
        rows.append({
            "kind": "stage", "item": label, "device": device, "env": "whisper_env" if env == "whisper" else "ml_env_2",
            "n_recordings": n, "audio_s": sig(audio_total) if uses_audio else None, "load_s": sig(r.get("load_s")),
            "total_s": sig(total), "s_per_recording": sig(total / n),
            "rtf": sig(total / audio_total) if uses_audio else None, "recordings_per_min": sig(60 * n / total),
            "peak_gpu_mb_torch": mb(r.get("peak_gpu_mb_torch")) if device == "GPU" else None,
            "peak_gpu_mb_device": mb(r["peak_gpu_mb_device"]) if device == "GPU" else None,
            "peak_ram_mb": mb(r["peak_ram_mb"]), "source": "measured",
            "notes": ("warm-up item excluded; " if r["warmup"] else "no model, no warm-up; ") + r.get("notes", ""),
        })
    return rows


def measured_training_rows(results: dict[str, dict]) -> list[dict]:
    rows = []
    for stage, item, device, key in [("system_a", "System A fit", "CPU", "fit_s"),
                                     ("system_b_train", "System B training", "GPU", "total_s"),
                                     ("audio", "audio model fit", "CPU", "fit_s")]:
        r = results[stage]
        notes = f"binary, {r['n_train_transcripts']} training transcripts (subset's participants left out)"
        if stage == "system_b_train":
            notes += f", seed {B_SEED}, chosen settings {r['settings']}, {r['n_train_windows']} windows"
        rows.append({"kind": "training", "item": f"{item}, one model per task (this run)", "device": device,
                     "env": "ml_env_2", "total_s": sig(r[key]), "n_models": r["n_models"],
                     "s_per_model": sig(r[key] / r["n_models"]),
                     "peak_gpu_mb_torch": mb(r.get("peak_gpu_mb_torch")) if device == "GPU" else None,
                     "peak_gpu_mb_device": mb(r["peak_gpu_mb_device"]) if device == "GPU" else None,
                     "peak_ram_mb": mb(r["peak_ram_mb"]) if stage == "system_b_train" else None,
                     "source": "measured", "notes": notes})
    return rows


def environment_rows(env: dict) -> list[dict]:
    return [{"kind": "environment", "item": key, "notes": value} for key, value in env.items()]


def efficiency_png(stages, path: Path) -> None:
    from matplotlib.figure import Figure

    from evaluation import save_figure
    colors = {"GPU": "#257de0", "CPU": "#f47230"}
    fig = Figure(figsize=(7.5, 4.6))
    ax = fig.add_subplot()
    y = list(range(len(stages)))[::-1]
    for yi, (_, r) in zip(y, stages.iterrows()):
        ax.barh(yi, r["s_per_recording"], height=0.6, color=colors[r["device"]])
        ax.text(r["s_per_recording"] * 1.15, yi, f"{r['s_per_recording']:.3g} s", va="center", fontsize=8,
                color="#191919")
    ax.set_yticks(y, stages["item"], fontsize=9)
    ax.set_xscale("log")
    low, high = stages["s_per_recording"].min(), stages["s_per_recording"].max()
    ax.set_xlim(low / 3, high * 8)
    ax.set_xlabel("Seconds per recording (log scale)", color="#666666")
    ax.set_title(f"Compute time per recording by stage ({SUBSET_SIZE} training recordings)", fontsize=10)
    ax.grid(axis="x", which="major", color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors="#666666")
    from matplotlib.patches import Patch
    handles = [Patch(color=c, label=d) for d, c in colors.items()]
    ax.legend(handles=handles, frameon=False, loc="lower right", fontsize=8)
    save_figure(fig, path)


def main() -> None:
    import pandas as pd
    import wandb

    from evaluation import RUNS_DIR, start_wandb, to_json_records
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--whisper-python", type=Path,
                        default=Path(sys.executable).resolve().parent.parent / "whisper_env" / "python.exe",
                        help="python of whisper_env, for the speech-to-text stages")
    parser.add_argument("--no-wandb", action="store_true", help="disable Weights & Biases logging")
    args = parser.parse_args()
    assert args.whisper_python.exists(), f"{args.whisper_python} not found"
    pythons = {"ml": Path(sys.executable), "whisper": args.whisper_python}
    start = time.perf_counter()
    before = protected_state()

    idle_cpu = psutil.cpu_percent(interval=3)
    gpu_before = gpu_query()
    items, task_counts = select_subset()
    audio_total = sum(r["audio_s"] for r in items)
    print(f"Subset: {len(items)} training recordings {task_counts}, {audio_total:.1f} s audio")
    print(f"Before: CPU {idle_cpu:.0f}% busy, GPU {gpu_before['utilization_pct']:.0f}% busy, "
          f"{gpu_before['memory_used_mb']:.0f} MB GPU memory in use")

    work = Path(tempfile.mkdtemp(prefix="speechci_efficiency_"))
    results, walls = {}, {}
    try:
        write_json(items, work / "subset.json")
        for stage, label, env, _ in STAGES:
            results[stage], walls[stage] = run_stage(stage, env, work, pythons)
            r = results[stage]
            print(f"{label or 'System B training (for prediction)'}: {r['total_s']:.3f} s "
                  f"(process {walls[stage]:.1f} s)")
    finally:
        shutil.rmtree(work, ignore_errors=True)
    assert not work.exists(), f"temporary folder {work} not deleted"
    assert protected_state() == before, "files under cache/asr, cache/audio, cache/system_b or features changed"
    gpu_after = gpu_query()

    env_ml, env_whisper = results["cleaning"]["versions"], results["whisper"]["versions"]
    environment = {
        "CPU": f"{cpu_name()} ({psutil.cpu_count(logical=False)} cores, {psutil.cpu_count()} threads)",
        "GPU": f"{gpu_before['name']}, {gpu_before['memory_total_mb']:.0f} MB, driver {gpu_before['driver']}, "
               f"CUDA {results['wavlm']['torch_cuda']} (torch, ml_env_2), {results['whisper']['torch_cuda']} "
               f"(torch, whisper_env)",
        "RAM": f"{psutil.virtual_memory().total / 2**30:.1f} GB",
        "OS": platform.platform(),
        "ml_env_2 packages": ", ".join(f"{k} {v}" for k, v in env_ml.items()),
        "whisper_env packages": ", ".join(f"{k} {v}" for k, v in env_whisper.items()),
        "conditions": f"idle PC (no other jobs), one stage at a time, each in its own process; before the run "
                      f"CPU {idle_cpu:.0f}% busy over 3 s, GPU {gpu_before['utilization_pct']:.0f}% busy with "
                      f"{gpu_before['memory_used_mb']:.0f} MB in use; after the run GPU "
                      f"{gpu_after['utilization_pct']:.0f}% busy",
        "subset": f"{len(items)} training recordings, random_state {SUBSET_SEED}, stratified by task "
                  f"({', '.join(f'{t} {n}' for t, n in sorted(task_counts.items()))}), {audio_total:.1f} s audio",
        "timing": "time.perf_counter around the per-recording calls, one recording at a time; model stages "
                  "run one warm-up item first (left out); load_s is model loading, not included in total_s; "
                  "peak_gpu_mb_torch is torch.cuda.max_memory_allocated of the stage process; "
                  "peak_gpu_mb_device is nvidia-smi device memory above the reading before the stage "
                  "(includes the CUDA context); peak_ram_mb is the stage process's peak working set",
        "checks": f"hand-made features vs cache/features_manual.csv max |difference| "
                  f"{results['features']['check_max_abs_diff_vs_cache']:.3g}; WavLM vs cache max |difference| "
                  f"{results['wavlm']['check_max_abs_diff_vs_cache']:.3g}",
    }
    rows = stage_rows(results, items) + measured_training_rows(results) + training_from_logs()
    table = pd.DataFrame(rows + environment_rows(environment), columns=COLUMNS)
    for col in ["n_recordings", "peak_gpu_mb_torch", "peak_gpu_mb_device", "peak_ram_mb", "n_models"]:
        table[col] = table[col].astype("Int64")
    for col in ["total_s", "s_per_model"]:
        table[col] = table[col].map(lambda x: sig(x) if pd.notna(x) else x)
    table.to_csv(RESULTS_PATH, index=False)
    stages = table[table["kind"] == "stage"].reset_index(drop=True)
    efficiency_png(stages, FIGURE_PATH)
    elapsed = time.perf_counter() - start

    run_dir = RUNS_DIR / f"SpeechCI_Efficiency_{datetime.now():%Y%m%d_%H%M%S}"
    run_dir.mkdir(parents=True)
    efficiency_png(stages, run_dir / "plots" / FIGURE_PATH.name)
    config = {"subset_size": SUBSET_SIZE, "subset_seed": SUBSET_SEED, "subset_tasks": task_counts,
              "subset_audio_s": round(audio_total, 1), "label_set": LABEL_SET, "system_b_seed": B_SEED,
              "environment": environment, "stage_process_wall_s": {k: round(v, 1) for k, v in walls.items()},
              "outputs": [p.relative_to(ROOT).as_posix() for p in (RESULTS_PATH, FIGURE_PATH)]}
    (run_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    numeric = table[table["kind"] != "environment"]
    (run_dir / "metrics.json").write_text(json.dumps({"results": to_json_records(numeric),
                                                      "elapsed_s": round(elapsed, 1)}, indent=2), encoding="utf-8")
    log = [f"Run folder: {run_dir.relative_to(ROOT).as_posix()}", numeric.drop(columns="notes").to_string(index=False),
           *[f"{k}: {v}" for k, v in environment.items()],
           f"Saved {RESULTS_PATH.relative_to(ROOT).as_posix()} and {FIGURE_PATH.relative_to(ROOT).as_posix()}; "
           f"total elapsed {elapsed:.1f} s"]
    (run_dir / "log.txt").write_text("\n".join(log) + "\n", encoding="utf-8")
    print("\n".join(log))
    if not args.no_wandb:
        wandb_run = start_wandb(run_dir.name, config, tags=[WANDB_TAG])
        wandb_run.log({"efficiency": wandb.Table(dataframe=table.astype(str)),
                       "figure": wandb.Image(str(FIGURE_PATH))})
        wandb_run.finish()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(add_help=False)
    cli.add_argument("--stage", choices=list(WORKERS))
    cli.add_argument("--work", type=Path)
    known, _ = cli.parse_known_args()
    if known.stage:
        run_worker(known.stage, known.work, next(e for s, _, e, _ in STAGES if s == known.stage))
    else:
        main()
