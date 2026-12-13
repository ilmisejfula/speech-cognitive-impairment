"""Read-only audit of the project: data, cleaning, folds, inputs, cross-validation, test, leakage, git.

Recomputes the stored aggregate results from the saved probabilities with sklearn directly (not
through the project's evaluation helpers), scans the code for every place the test split or all
recordings are read, and writes only results/A4_audit.csv (check, expected, found, pass/fail;
aggregate values only, no participant IDs). Nothing else is written or changed.

Usage (from the repo root):
    python src/audit.py
"""

from __future__ import annotations

import ast
import json
import re
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

import transcripts

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
CACHE = ROOT / "cache"
RESULTS = ROOT / "results"
RUNS = ROOT / "runs"
OUT_PATH = RESULTS / "A4_audit.csv"
AUDIT_FILES = {"src/audit.py", "results/A4_audit.csv"}
BASE_COMMIT = "865ff74"

TASKS = ["SFT", "PFT", "CTD"]
TEXTS = ["manual", "whisper", "crisperwhisper"]
NOOTHS = ["", "_nooth"]
SYSTEMS = ["system_a", "system_b", "audio", "system_c"]
SEEDS = [42, 43, 44, 45, 46]
LABEL_SETS = {"binary": "label_binary", "3class": "label_3class"}
N_CLASSES = {"binary": 2, "3class": 3}
DIAGNOSES = ["HC", "MCI", "Dementia"]
TARGET_SHARES = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
TOL = 0.0005 + 1e-9  # results files store 3 decimals
ASR_DIRS = {"whisper": CACHE / "asr" / "whisper_large_v3", "crisperwhisper": CACHE / "asr" / "crisperwhisper2_turbo"}

# Every function that reads the test split or all recordings, with the reviewed reason it is not leakage.
REVIEWED_SITES = {
    "evaluation.py:<module>": "defines the cache/test_probs path; no read",
    "evaluation.py:load_training": "reads all ingest rows; test IDs used only to assert they are not in the folds",
    "evaluation.py:load_test": "the single reader of the test split; asserts the split before any scoring",
    "evaluation.py:test_probs_path": "builds the output path for --test probabilities; no read",
    "system_a.py:load_test_data": "--test only; test rows get the same label-free inputs, used for scoring",
    "system_a.py:main_test": "--test only; settings chosen by CV on training, refit on training, test scored once",
    "system_a.py:main": "cross-validation: ingest path only listed in config.json inputs",
    "system_b.py:load_test_data": "--test only; test text tokenised for scoring after training",
    "system_b.py:main_test": "--test only; chosen settings from the manual CV grid; test scored after the last epoch",
    "system_b.py:main": "--test guard (output files must not exist) and ingest path listed in config.json",
    "system_c.py:load_test_data": "--test only; test embeddings for scoring",
    "system_c.py:main_test": "--test only; audio C chosen by CV on training; fixed 0.5 fusion with System B test output",
    "system_c.py:main": "cross-validation: ingest path only listed in config.json inputs",
    "referral.py:load_test_probs": "reads saved test probabilities; checked against results, nothing fitted",
    "referral.py:main": "thresholds from training out-of-fold confidence, then applied to test; test rows for logs",
    "referral.py:curves_png": "plots the test rows of the referral results",
    "error_analysis.py:main": "descriptive analysis of saved test probabilities; nothing fitted or tuned",
    "error_analysis.py:participant_info": "age band and gender of all participants for descriptive tables",
    "error_analysis.py:referral_thresholds": "reads thresholds fixed on training from the referral results",
    "features.py:main": "label-free per-recording text features (pretrained spaCy, nothing fitted on labels)",
    "pauses.py:main": "label-free per-recording pause features from Whisper timings",
    "audio_embed.py:main": "frozen pretrained WavLM embedding per recording; nothing fitted",
    "transcribe.py:load_recordings": "speech-to-text of every recording with pretrained models; no labels read",
    "wer.py:main": "descriptive word error rate over all recordings (results/A2_wer.csv); no model uses it",
    "leakage_check.py:load_data": "inner join with the training folds; asserts no test participant",
    "folds.py:main": "assigns folds to training participants only; asserts no test participant gets a fold",
    "ingest.py:load_metadata": "reads the metadata to build cache/ingest.csv; no model",
    "backup_azure.py:<module>": "backup file patterns only; no model",
}
TEST_CALLS = {"load_test", "load_test_probs", "test_probs_path"}
TEST_NAMES = {"TEST_PROBS_DIR", "INGEST_PATH", "META_PATH"}
TEST_STRINGS = ("progress_test", "test_probs")
FIT_CALLS = {"fit", "full_run", "audio_run", "oof_proba", "tune", "final_runs", "run_item", "train_fold",
             "run_seed", "quantile", "percentile"}
TEST_WORD = re.compile(r"\btest\w*")

checks: list[dict] = []


def record(cid: str, check: str, expected: object, found: object, ok: bool | None = None) -> bool:
    ok = (str(expected) == str(found)) if ok is None else bool(ok)
    checks.append({"id": f"{cid}.{sum(c['id'].startswith(cid + '.') for c in checks) + 1:02d}",
                   "check": check, "expected": str(expected), "found": str(found),
                   "result": "pass" if ok else "fail"})
    return ok


def scores(y: np.ndarray, proba: np.ndarray) -> tuple[float, float]:
    """Macro F1 over the classes present and ROC AUC (macro one-vs-rest for 3 classes), via sklearn."""
    pred = proba.argmax(axis=1)
    f1 = f1_score(y, pred, labels=np.unique(y), average="macro", zero_division=0)
    if len(np.unique(y)) < proba.shape[1]:
        return f1, np.nan
    if proba.shape[1] == 2:
        return f1, roc_auc_score(y, proba[:, 1])
    return f1, roc_auc_score(y, proba, multi_class="ovr", average="macro", labels=np.arange(proba.shape[1]))


def close(a: float, b: float) -> bool:
    return (np.isnan(a) and np.isnan(b)) or abs(a - b) <= TOL


def compare(cid: str, what: str, found: tuple[float, float], reference: pd.Series) -> None:
    ref = (float(reference["macro_f1"]), float(reference["auc"]))
    record(cid, f"{what}: macro F1 / AUC", f"{ref[0]:.3f} / {ref[1]:.3f}", f"{found[0]:.4f} / {found[1]:.4f}",
           close(found[0], ref[0]) and close(found[1], ref[1]))


def result_row(path: Path, label_set: str, task: str = "all", style: str = "all") -> pd.Series:
    table = pd.read_csv(path)
    return table[(table["label_set"] == label_set) & (table["task"] == task) & (table["style"] == style)].iloc[0]


def newest_run(prefix: str) -> Path:
    runs = sorted(p for p in RUNS.glob(f"{prefix}_2*") if p.is_dir())
    assert runs, f"no run folder {prefix}_<timestamp>"
    return runs[-1]


def all_rows(path: Path, label_set: str, seed: str | None = None) -> pd.DataFrame:
    """All-tasks rows of a predictions or test_probs file, one per participant, sorted by participant."""
    table = pd.read_csv(path, dtype={"seed": str} if seed is not None else None)
    rows = table[(table["task"] == "all") & (table["label_set"] == label_set)]
    if seed is not None:
        rows = rows[rows["seed"] == seed]
    return rows.sort_values("participant_id").reset_index(drop=True)


def proba_of(rows: pd.DataFrame, label_set: str) -> np.ndarray:
    return rows[[f"proba_{c}" for c in range(N_CLASSES[label_set])]].to_numpy(dtype=float)


# ----------------------------------------------------------------------------------------- data


def audit_data(ingest: pd.DataFrame) -> dict:
    split = ingest["split"].astype(str).str.strip().str.lower()
    people = ingest.assign(split=split).drop_duplicates("participant_id")
    diagnosis = people["label_3class"].map(dict(enumerate(DIAGNOSES)))
    counts = lambda mask: "/".join(str(int((diagnosis[mask] == d).sum())) for d in DIAGNOSES)  # noqa: E731
    record("A1", "cache/ingest.csv rows", 1200, len(ingest))
    record("A1", "participants", 400, ingest["participant_id"].nunique())
    record("A1", "participants HC/MCI/Dementia", "200/150/50", counts(np.ones(len(people), dtype=bool)))
    train_ids = set(people.loc[people["split"] == "train", "participant_id"])
    test_ids = set(people.loc[people["split"] == "test", "participant_id"])
    record("A1", "split values", "test, train", ", ".join(sorted(set(split))))
    record("A1", "train participants (HC/MCI/Dementia)", "320 (160/120/40)",
           f"{len(train_ids)} ({counts((people['split'] == 'train').to_numpy())})")
    record("A1", "test participants (HC/MCI/Dementia)", "80 (40/30/10)",
           f"{len(test_ids)} ({counts((people['split'] == 'test').to_numpy())})")
    record("A1", "participants in both splits", 0, len(train_ids & test_ids))
    per_person = ingest.groupby("participant_id")["task"].apply(lambda t: sorted(t) == sorted(TASKS))
    record("A1", "participants without exactly SFT, PFT and CTD once", 0, int((~per_person).sum()))
    record("A1", "participants with inconsistent split or label across tasks", 0,
           int((ingest.assign(split=split).groupby("participant_id")[["split", "label_3class", "label_binary"]]
                .nunique() > 1).any(axis=1).sum()))
    missing_audio = sum(not (ROOT / p).is_file() for p in ingest["audio_path"])
    missing_text = sum(not (ROOT / p).is_file() for p in ingest["transcript_path"])
    record("A1", "audio paths that do not exist", 0, missing_audio)
    record("A1", "transcript paths that do not exist", 0, missing_text)
    return {"train": train_ids, "test": test_ids}


def audit_cleaning(ingest: pd.DataFrame, split_ids: dict) -> None:
    raw = [transcripts.read_transcript(ROOT / p) for p in ingest["transcript_path"]]
    texts = [transcripts.model_text(r) for r in raw]
    record("A2", "model_text outputs", 1200, len(texts))
    record("A2", "model_text outputs with characters other than a-z, apostrophe, space", 0,
           sum(not re.fullmatch(r"[a-z' ]*", t) for t in texts))
    record("A2", "empty model_text outputs", 0, sum(not t.strip() for t in texts))
    label_re = re.compile(r"^\s*(PAT|OTH)\s*\d*\s*:\s*", re.IGNORECASE)
    bracket_re = re.compile(r"\([^)]*\)|\[[^\]]*\]|<[^>]*>")
    label_leaks = annotation_leaks = 0
    for r, t in zip(raw, texts):
        stripped = "\n".join(label_re.sub("", line) for line in r.splitlines())
        words = t.split()
        spoken = transcripts.tokenize(bracket_re.sub(" ", stripped))
        for token in ("pat", "oth"):
            label_leaks += words.count(token) > spoken.count(token)
        bracket_only = set(transcripts.tokenize(" ".join(bracket_re.findall(stripped)))) - set(spoken)
        annotation_leaks += any(w in bracket_only for w in words)
    record("A2", "transcripts where a speaker label (PAT/OTH) survives in model_text", 0, label_leaks)
    record("A2", "transcripts where a word found only inside an annotation survives in model_text", 0,
           annotation_leaks)

    folds = pd.read_csv(CACHE / "folds.csv")
    record("A2", "cache/folds.csv rows", 320, len(folds))
    record("A2", "fold participants that are not training participants", 0,
           len(set(folds["participant_id"]) - split_ids["train"]))
    record("A2", "training participants without a fold", 0, len(split_ids["train"] - set(folds["participant_id"])))
    record("A2", "test participants in cache/folds.csv", 0, len(set(folds["participant_id"]) & split_ids["test"]))
    record("A2", "participants with more than one fold row", 0, int(folds["participant_id"].duplicated().sum()))
    per_fold = folds["fold"].value_counts().sort_index()
    record("A2", "participants per fold 0-4", "64/64/64/64/64", "/".join(str(n) for n in per_fold))

    keys = set(ingest["participant_id"] + "__" + ingest["task"])
    for path in sorted(CACHE.glob("features_*.csv")):
        table = pd.read_csv(path)
        name = path.relative_to(ROOT).as_posix()
        record("A2", f"{name} rows matching ingest one to one", 1200,
               len(table) if set(table["participant_id"] + "__" + table["task"]) == keys else "mismatch")
        forbidden = [c for c in table.columns if re.search(r"label|diagnosis|mmse|^split$|^age$|^gender$", c, re.I)]
        record("A2", f"{name} label, diagnosis, MMSE, split, age or gender columns", "none",
               ", ".join(forbidden) or "none")

    for condition, folder in ASR_DIRS.items():
        stems = [p.stem for p in folder.glob("*.json")]
        record("A2/A3", f"{condition} JSON files, one per recording", "1200, all match ingest",
               f"{len(stems)}, " + ("all match ingest" if set(stems) == keys and len(stems) == len(set(stems))
                                    else f"{len(keys - set(stems))} missing, {len(set(stems) - keys)} extra"))
    emb = pd.read_csv(CACHE / "audio" / "wavlm_base_plus.csv", usecols=["participant_id", "task"])
    record("A2/A3", "WavLM embedding rows, one per recording", "1200, all match ingest",
           f"{len(emb)}, " + ("all match ingest" if set(emb["participant_id"] + "__" + emb["task"]) == keys
                              and len(emb) == 1200 else "mismatch"))


# ------------------------------------------------------------------------------ cross-validation


def chosen_settings() -> dict[str, str]:
    grid = pd.read_csv(RESULTS / "A3_system_b_grid_manual.csv")
    rows = grid[grid["chosen"]]
    return {f"{r.label_set}/{r.task}": f"lr={float(r.lr):g}, epochs={int(r.epochs)}, batch_size={int(r.batch_size)}"
            for r in rows.itertuples()}


def b_seed_all(path: Path, label_set: str, settings: dict) -> tuple[np.ndarray, np.ndarray]:
    """System B all-tasks probabilities per seed (seeds x participants x classes), sorted by participant."""
    items = json.loads(path.read_text(encoding="utf-8"))
    per_task = []
    ids = None
    for task in TASKS:
        seeds = []
        for seed in SEEDS:
            record_ = items[f"{label_set}/{task}/{settings[f'{label_set}/{task}']}/seed={seed}"]
            frame = pd.DataFrame(np.array(record_["proba"]), index=record_["participant_ids"]).sort_index()
            ids = frame.index if ids is None else ids
            assert frame.index.equals(ids), f"{path.name}: participants differ between runs"
            seeds.append(frame.to_numpy())
        per_task.append(seeds)
    return np.array(ids), np.mean(np.array(per_task), axis=0)


def audit_cv(labels: dict, splits: dict, settings: dict) -> dict:
    """A3 recomputation; returns training out-of-fold all-tasks ensembles for the referral audit."""
    oof = {}
    for text in TEXTS:
        for nooth in NOOTHS:
            train_ids = splits[f"train{nooth}"]
            name = f"{text}{nooth}"
            b_path = CACHE / "system_b" / f"progress_final_{name}.json"
            items = json.loads(b_path.read_text(encoding="utf-8"))
            bad = sum(set(r["participant_ids"]) != train_ids for r in items.values())
            leaked = sum(bool(set(r["participant_ids"]) & splits["test"]) for r in items.values())
            record("A3", f"{b_path.name}: runs whose participants differ from the {len(train_ids)} training "
                         f"participants / runs with a test participant", "0 / 0", f"{bad} / {leaked}")
            a_dir = newest_run(f"SpeechCI_SystemA_all_{name}")
            c_dir = newest_run(f"SpeechCI_SystemC_all_{name}")
            a_ref = RESULTS / ("A2_system_a_cv.csv" if name == "manual" else f"A3_system_a_cv_{name}.csv")
            for label_set, col in LABEL_SETS.items():
                a = all_rows(a_dir / "predictions.csv", label_set)
                audio = all_rows(c_dir / "predictions_audio.csv", label_set)
                c_ens = all_rows(c_dir / "predictions.csv", label_set)
                ids, b_seeds = b_seed_all(b_path, label_set, settings)
                y = labels[col].loc[ids].to_numpy()
                for what, rows in [("System A", a), ("audio", audio), ("System C ensemble", c_ens)]:
                    record("A3", f"{what} {name} {label_set}: out-of-fold participants and labels match training",
                           "match", "match" if (np.array_equal(rows["participant_id"], ids)
                                                and np.array_equal(rows["y_true"], y)) else "mismatch")
                compare("A3", f"System A {name} {label_set} out-of-fold vs {a_ref.name}",
                        scores(y, proba_of(a, label_set)), result_row(a_ref, label_set))
                compare("A3", f"audio {name} {label_set} out-of-fold vs A3_system_c_audio_cv{nooth}.csv",
                        scores(y, proba_of(audio, label_set)),
                        result_row(RESULTS / f"A3_system_c_audio_cv{nooth}.csv", label_set))
                b_scores = [scores(y, p) for p in b_seeds]
                compare("A3", f"System B {name} {label_set} out-of-fold, mean over seeds vs "
                              f"A3_system_b_cv_{name}.csv", tuple(np.mean(b_scores, axis=0)),
                        result_row(RESULTS / f"A3_system_b_cv_{name}.csv", label_set))
                fused = 0.5 * b_seeds + 0.5 * proba_of(audio, label_set)
                compare("A3", f"System C {name} {label_set} out-of-fold (0.5 B + 0.5 audio per seed), mean over "
                              f"seeds vs A3_system_c_cv_{name}.csv", tuple(np.mean([scores(y, p) for p in fused],
                                                                                    axis=0)),
                        result_row(RESULTS / f"A3_system_c_cv_{name}.csv", label_set))
                record("A3", f"System C {name} {label_set}: saved ensemble equals 0.5 B ensemble + 0.5 audio",
                       "max |difference| < 1e-6",
                       f"max |difference| {np.abs(proba_of(c_ens, label_set) - fused.mean(axis=0)).max():.1e}",
                       np.allclose(proba_of(c_ens, label_set), fused.mean(axis=0), atol=1e-6))
                oof[(name, label_set)] = {"ids": ids, "y": y, "system_a": proba_of(a, label_set),
                                          "audio": proba_of(audio, label_set), "system_b": b_seeds.mean(axis=0),
                                          "system_c": fused.mean(axis=0)}
    return oof


# ------------------------------------------------------------------------------------------ test


def test_probabilities(name: str, system: str, label_set: str) -> tuple[pd.DataFrame, np.ndarray, list]:
    """All-tasks test rows (ensemble or single) and per-seed probabilities for B and C."""
    path = CACHE / "test_probs" / f"{system}_{name}.csv"
    if system in ("system_b", "system_c"):
        seeds = [all_rows(path, label_set, str(s)) for s in SEEDS]
        rows = all_rows(path, label_set, "ensemble")
        return rows, proba_of(rows, label_set), [proba_of(s, label_set) for s in seeds]
    rows = all_rows(path, label_set)
    return rows, proba_of(rows, label_set), []


def audit_test(labels: dict, splits: dict) -> dict:
    test = {}
    for name in [f"{t}{n}" for t in TEXTS for n in NOOTHS]:
        test_ids = splits["test_nooth" if name.endswith("_nooth") else "test"]
        for system in SYSTEMS:
            path = CACHE / "test_probs" / f"{system}_{name}.csv"
            table = pd.read_csv(path, usecols=["participant_id"])
            ids = set(table["participant_id"])
            record("A4", f"{path.name}: test participants / training participants",
                   f"{len(test_ids)} (all expected) / 0",
                   f"{len(ids)} ({'all expected' if ids == test_ids else 'mismatch'}) / {len(ids & splits['train'])}")
            for label_set, col in LABEL_SETS.items():
                rows, proba, seeds = test_probabilities(name, system, label_set)
                y = labels[col].loc[rows["participant_id"]].to_numpy()
                ok = np.array_equal(rows["y_true"], y) and all(
                    np.array_equal(all_rows(path, label_set, str(s))["participant_id"], rows["participant_id"])
                    for s in (SEEDS if seeds else []))
                record("A4", f"{path.name} {label_set}: all-tasks rows match the test labels", "match",
                       "match" if ok else "mismatch")
                found = tuple(np.mean([scores(y, p) for p in seeds], axis=0)) if seeds else scores(y, proba)
                compare("A4", f"{system} {name} {label_set} test" + (", mean over seeds" if seeds else "")
                        + f" vs A4_test_{system}_{name}.csv", found,
                        result_row(RESULTS / f"A4_test_{system}_{name}.csv", label_set))
                if seeds:
                    record("A4", f"{path.name} {label_set}: ensemble rows equal the mean of the seeds",
                           "max |difference| < 1e-9", "ok" if np.allclose(proba, np.mean(seeds, axis=0), atol=1e-9)
                           else "mismatch", np.allclose(proba, np.mean(seeds, axis=0), atol=1e-9))
                test[(name, label_set, system)] = (y, proba)
    return test


def kept(y: np.ndarray, proba: np.ndarray, referred: np.ndarray) -> dict:
    keep = ~referred
    pred = proba.argmax(axis=1)
    return {"n_referred": int(referred.sum()), "n_kept": int(keep.sum()),
            "share_referred": referred.mean(), "accuracy_kept": float((pred[keep] == y[keep]).mean()),
            "macro_f1_kept": f1_score(y[keep], pred[keep], labels=np.unique(y[keep]), average="macro",
                                      zero_division=0)}


def audit_referral(oof: dict, test: dict) -> None:
    for name in [f"{t}{n}" for t in TEXTS for n in NOOTHS]:
        for system in SYSTEMS:
            path = RESULTS / f"A4_referral_{system}_{name}.csv"
            table = pd.read_csv(path)
            table = table[table["style"] == "all"]
            mismatches, values = [], 0
            for label_set in LABEL_SETS:
                train = oof[(name, label_set)]
                y_test, p_test = test[(name, label_set, system)]
                confidence = train[system].max(axis=1)
                for share in TARGET_SHARES:
                    threshold = np.quantile(confidence, share)
                    for split, y, proba in [("train_oof", train["y"], train[system]), ("test", y_test, p_test)]:
                        found = kept(y, proba, proba.max(axis=1) < threshold)
                        row = table[(table["label_set"] == label_set) & (table["target_share"] == share)
                                    & (table["split"] == split)].iloc[0]
                        for key, value in found.items():
                            values += 1
                            exact = key in ("n_referred", "n_kept")
                            if (value != row[key]) if exact else not close(value, row[key]):
                                mismatches.append(f"{label_set} {share} {split} {key}: {row[key]} vs {value:.4f}")
            record("A4", f"{path.name}: n referred, n kept, share referred, accuracy and macro F1 on kept "
                         "(style all) recomputed from training out-of-fold thresholds", f"0 of {values} differ",
                   f"{len(mismatches)} of {values} differ" + (": " + "; ".join(mismatches[:5]) if mismatches else ""))


def audit_error_summary(oof: dict, test: dict, labels: dict) -> None:
    y, proba = test[("manual", "binary", "system_c")]
    ids = all_rows(CACHE / "test_probs" / "system_c_manual.csv", "binary", "ensemble")["participant_id"]
    diagnosis = labels["label_3class"].loc[ids].map(dict(enumerate(DIAGNOSES))).to_numpy()
    pred = proba.argmax(axis=1)
    wrong = pred != y
    confidence = proba.max(axis=1)
    train_conf = oof[("manual", "binary")]["system_c"].max(axis=1)
    expected = {"n_participants": (wrong.sum(), (~wrong).sum())}
    for d in DIAGNOSES:
        expected[f"n_diagnosis_{d}"] = (((diagnosis == d) & wrong).sum(), ((diagnosis == d) & ~wrong).sum())
    expected["n_false_impaired (HC predicted MCI/Dementia)"] = (((y == 0) & (pred == 1)).sum(), 0)
    expected["n_false_healthy (MCI/Dementia predicted HC)"] = (((y == 1) & (pred == 0)).sum(), 0)
    expected["median_confidence"] = (np.median(confidence[wrong]), np.median(confidence[~wrong]))
    for share in (0.2, 0.4):
        referred = confidence < np.quantile(train_conf, share)
        expected[f"share_referred_at_{share}"] = (referred[wrong].mean(), referred[~wrong].mean())
    for name, (system, text) in {"system_a_manual": ("system_a", "manual"), "system_b_manual": ("system_b", "manual"),
                                 "audio": ("audio", "manual"), "system_c_whisper": ("system_c", "whisper"),
                                 "system_c_crisperwhisper": ("system_c", "crisperwhisper")}.items():
        y_o, p_o = test[(text, "binary", system)]
        other_wrong = p_o.argmax(axis=1) != y_o
        expected[f"n_also_wrong_{name}"] = ((other_wrong & wrong).sum(), (other_wrong & ~wrong).sum())
    summary = pd.read_csv(RESULTS / "A4_error_summary.csv").set_index("measure")
    mismatches = []
    for measure, (mis, cor) in expected.items():
        stored = summary.loc[measure]
        for group, value in [("misclassified", mis), ("correct", cor)]:
            if not close(float(value), float(stored[group])):
                mismatches.append(f"{measure} {group}: {stored[group]} vs {float(value):.4f}")
    record("A4", "A4_error_summary.csv totals (counts, error direction, median confidence, shares referred, "
                 "shared errors) recomputed from test probabilities", f"0 of {2 * len(expected)} differ",
           f"{len(mismatches)} of {2 * len(expected)} differ" + (": " + "; ".join(mismatches) if mismatches else ""))


# --------------------------------------------------------------------------------------- leakage


def enclosing_sites(tree: ast.Module, module: str) -> dict[str, list[int]]:
    """Function (or <module>) -> lines where the test split, test outputs or all ingest rows are read."""
    sites: dict[str, list[int]] = {}

    def hit(node: ast.AST) -> bool:
        if isinstance(node, ast.Call):
            func = node.func
            name = func.id if isinstance(func, ast.Name) else func.attr if isinstance(func, ast.Attribute) else ""
            return name in TEST_CALLS
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            return node.id in TEST_NAMES
        if isinstance(node, ast.Compare):
            return any(isinstance(n, ast.Constant) and n.value == "test" for n in [node.left, *node.comparators])
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return any(s in node.value for s in TEST_STRINGS) and len(node.value) < 80
        return False

    def visit(node: ast.AST, scope: str) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                visit(child, child.name)
                continue
            if isinstance(child, ast.Expr) and isinstance(child.value, ast.Constant):
                continue  # docstrings
            if hit(child):
                sites.setdefault(f"{module}:{scope}", []).append(child.lineno)
            visit(child, scope)

    visit(tree, "<module>")
    return sites


def audit_leakage() -> None:
    sources = {p.name: p.read_text(encoding="utf-8") for p in sorted(SRC.glob("*.py"))}
    trees = {name: ast.parse(text) for name, text in sources.items()}
    sites = {}
    for name, tree in trees.items():
        if name != "audit.py":  # the audit itself only reads
            sites |= enclosing_sites(tree, name)
    unreviewed = sorted(set(sites) - set(REVIEWED_SITES))
    stale = sorted(set(REVIEWED_SITES) - set(sites))
    record("Leak", "places reading the test split, saved test outputs or all ingest rows that are not in the "
                   "reviewed list", "none", ", ".join(unreviewed) or "none")
    record("Leak", "reviewed places no longer found in the code", "none", ", ".join(stale) or "none")
    record("Leak", "every place reading the test split, test outputs or all recordings (reviewed)",
           f"{len(REVIEWED_SITES)} reviewed", "; ".join(f"{k} (lines {','.join(map(str, sorted(set(v))))})"
                                                       for k, v in sorted(sites.items())),
           not unreviewed and not stale)

    offending = []
    for name, tree in trees.items():
        if name == "audit.py":
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                func = node.func
                fname = func.id if isinstance(func, ast.Name) else func.attr if isinstance(func, ast.Attribute) else ""
                if fname in FIT_CALLS:
                    args = " ".join(ast.unparse(a) for a in [*node.args, *[k.value for k in node.keywords]])
                    if TEST_WORD.search(args):
                        offending.append(f"{name}:{node.lineno} {fname}({args[:60]})")
    record("Leak", "fit, model-selection, cross-validation or threshold-quantile calls whose arguments "
                   "reference test data", "none", "; ".join(offending) or "none")

    quantiles = [ast.unparse(n) for n in ast.walk(trees["referral.py"])
                 if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "quantile"]
    record("Leak", "referral thresholds: every quantile is taken over training out-of-fold confidence",
           "all use train_oof", "all use train_oof" if quantiles and all("train_oof" in q for q in quantiles)
           else "; ".join(quantiles))
    error_quantiles = [n for n in ast.walk(trees["error_analysis.py"])
                       if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                       and n.func.attr in ("quantile", "percentile")]
    record("Leak", "error analysis: no threshold chosen (thresholds read from the referral results)",
           "0 quantile calls", f"{len(error_quantiles)} quantile calls")

    weights = [n for n in ast.walk(trees["system_c.py"]) if isinstance(n, ast.Assign)
               and any(isinstance(t, ast.Name) and t.id == "FUSION_WEIGHT" for t in n.targets)]
    record("Leak", "System C fusion weight is one fixed constant (never fitted)", "1 assignment(s), 0.5",
           f"{len(weights)} assignment(s), " + ", ".join(ast.unparse(w.value) for w in weights))

    train_full = next(n for n in ast.walk(trees["system_b.py"])
                      if isinstance(n, ast.FunctionDef) and n.name == "train_full")
    loop_end = max(n.end_lineno for n in train_full.body if isinstance(n, ast.For))
    early = [n.lineno for n in ast.walk(train_full) if isinstance(n, ast.Name) and n.id == "test_tw"
             and n.lineno < loop_end]
    record("Leak", "System B test training: test windows used only after the last training epoch",
           "no use before the epoch loop ends", "no use before the epoch loop ends" if not early
           else f"used at lines {early}")
    for module, function, selector in [("system_a.py", "test_run", "full_run"),
                                       ("system_c.py", "audio_test", "audio_run"),
                                       ("system_b.py", "main_test", "read_chosen")]:
        fn = next(n for n in ast.walk(trees[module]) if isinstance(n, ast.FunctionDef) and n.name == function)
        calls = [ast.unparse(n) for n in ast.walk(fn) if isinstance(n, ast.Call)
                 and isinstance(n.func, ast.Name) and n.func.id == selector]
        record("Leak", f"{module}:{function} chooses settings with {selector} on training data only",
               "called without test data", "called without test data" if calls and not any(
                   TEST_WORD.search(c) for c in calls) else "; ".join(calls) or "not called")


# ------------------------------------------------------------------------------------------- git


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout


def git_status() -> list[str]:
    lines = [line for line in git("status", "--porcelain", "--untracked-files=all").splitlines() if line]
    return [line for line in lines if line[3:].strip() not in AUDIT_FILES]


def main() -> None:
    before = git_status()
    ingest = pd.read_csv(CACHE / "ingest.csv")
    people = ingest.drop_duplicates("participant_id").set_index("participant_id")
    labels = {col: people[col].astype(int) for col in LABEL_SETS.values()}

    split_ids = audit_data(ingest)
    audit_cleaning(ingest, split_ids)
    other = ingest.groupby("participant_id")["transcript_path"].apply(
        lambda paths: any(transcripts.has_other_speaker(transcripts.read_transcript(ROOT / p)) for p in paths))
    helped = set(other[other].index)
    splits = {"train": split_ids["train"], "test": split_ids["test"],
              "train_nooth": split_ids["train"] - helped, "test_nooth": split_ids["test"] - helped}
    record("A4", "participants left after excluding another speaker (train / test)", "281 / 68",
           f"{len(splits['train_nooth'])} / {len(splits['test_nooth'])}")

    oof = audit_cv(labels, splits, chosen_settings())
    test = audit_test(labels, splits)
    audit_referral(oof, test)
    audit_error_summary(oof, test, labels)
    audit_leakage()

    after = git_status()
    record("Git", "git status before the audit (except the audit files)", "clean", "; ".join(before) or "clean")
    record("Git", "git status after the audit (except the audit files)", "clean", "; ".join(after) or "clean")
    commits = git("log", "--format=%h", f"{BASE_COMMIT}..HEAD").split()
    record("Git", f"commits since {BASE_COMMIT}", "listed", f"{len(commits)}: {' '.join(commits)}", True)

    table = pd.DataFrame(checks)
    table.to_csv(OUT_PATH, index=False)
    print(f"Saved {OUT_PATH.relative_to(ROOT).as_posix()}: {(table['result'] == 'pass').sum()} passed, "
          f"{(table['result'] == 'fail').sum()} failed of {len(table)}")


if __name__ == "__main__":
    main()
