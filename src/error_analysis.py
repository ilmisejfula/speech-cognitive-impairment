"""Error analysis on the test split (protocol item 9) and the open SFT question for System B.

No retraining and no new scoring: reads the saved test probabilities in cache/test_probs/
(through referral.load_test_probs, which checks them against results/A4_test_*.csv) and System B's
out-of-fold probabilities in cache/system_b/progress_final_<text>.json.

Part 1, test split: System C, manual text, binary, all tasks, seed ensemble. Every misclassified
test participant (padded with the lowest-confidence correct ones to at least 10) gets an anonymous
label (E01 = most confident) and a row of metadata, per-task features, word error rates, the other
systems' outcome and the referral decision at the 0.2 and 0.4 thresholds of
results/A4_referral_system_c_manual.csv. The per-participant table and the label key go to
cache/error_analysis/; results/A4_error_summary.csv holds aggregates only.

Part 2, training split only: System B, binary, SFT, seed ensemble of the out-of-fold probabilities,
manual against Whisper and against CrisperWhisper text; aggregate counts to results/A4_sft_b_compare.csv.

--table (template section 7) reads only the saved case table and the training features: each
misclassified case gets categories by the fixed rules in CATEGORY_RULES, compared with medians per
class (HC, impaired) over the training split only. A task is used for a measure only when those
medians separate the classes in the expected direction by at least 5% of the healthy median.
Writes cache/error_analysis/A4_error_table.csv (per case, no participant ID, git-ignored),
results/A4_error_categories.csv (counts per category and error direction) and
results/A4_error_reference_medians.csv (training medians and usable pairs). No retraining and no
scoring.

Usage (from the repo root):
    python src/error_analysis.py
    python src/error_analysis.py --table
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime

import numpy as np
import pandas as pd
import wandb

import pauses
import referral
import system_b
import transcripts
import wer
from evaluation import (
    CLASS_NAMES,
    INGEST_PATH,
    RESULTS_DIR,
    ROOT,
    RUNS_DIR,
    TASKS,
    RunLog,
    compute_metrics,
    load_recording_csv,
    load_test,
    load_training,
    start_wandb,
    to_json_records,
    transcript_styles,
)

OUT_DIR = ROOT / "cache" / "error_analysis"
ERRORS_PATH = OUT_DIR / "A4_errors_system_c_manual.csv"
KEY_PATH = OUT_DIR / "A4_error_ids.csv"
SUMMARY_PATH = RESULTS_DIR / "A4_error_summary.csv"
SFT_PATH = RESULTS_DIR / "A4_sft_b_compare.csv"
FEATURES_PATH = ROOT / "cache" / "features_manual.csv"
REFERRAL_PATH = RESULTS_DIR / "A4_referral_system_c_manual.csv"
LABEL_SET = "binary"
MIN_CASES = 10
REFERRAL_SHARES = [0.2, 0.4]
ASR = list(transcripts.ASR_DIRS)
DIAGNOSES = CLASS_NAMES["3class"]
OTHER_SYSTEMS = {  # column suffix: (system, text) in cache/test_probs/
    "system_a_manual": ("system_a", "manual"), "system_b_manual": ("system_b", "manual"),
    "audio": ("audio", "manual"), "system_c_whisper": ("system_c", "whisper"),
    "system_c_crisperwhisper": ("system_c", "crisperwhisper"),
}
FEATURES = {  # output name: (source column, tasks)
    "words": ("speech_pat_words", TASKS),
    "fillers_per_100w": ("speech_fillers_per_100w", TASKS),
    "repetitions_per_100w": ("speech_repetitions_per_100w", TASKS),
    "animals": ("speech_sft_items", ["SFT"]),
    "switches": ("speech_sft_switches", ["SFT"]),
    "pause_mean_s": ("pause_mean_s", TASKS),
    "pause_ratio": ("pause_ratio", TASKS),
}
ERROR_TAG = "error_analysis"
TABLE_PATH = OUT_DIR / "A4_error_table.csv"
CATEGORIES_PATH = RESULTS_DIR / "A4_error_categories.csv"
MEDIANS_PATH = RESULTS_DIR / "A4_error_reference_medians.csv"
MIN_SEPARATION = 0.05  # share of the healthy median by which the impaired median must differ
EXPECTED = {"words": "lower", "pause_mean_s": "higher", "pause_ratio": "higher"}  # impaired against healthy
IMPAIRED = CLASS_NAMES[LABEL_SET][1]
MIN_TASKS = 2
CATEGORY_RULES = {  # category: rule, as applied in error_categories
    "slow or hesitant healthy speaker": "HC predicted impaired; mean pause length or pause ratio above the "
                                        "training impaired median in at least 2 usable task-measure pairs",
    "fluent impaired speaker": "impaired predicted HC; SFT animals and CTD word count at or above the training "
                               "HC median",
    "short responses": "word count below the training impaired median in at least 2 usable tasks (all usable "
                       "tasks if fewer than 2)",
    "plain-style healthy participant": "HC with unlabelled transcripts",
    "other speaker present": "another speaker in a manual transcript",
    "text and audio disagree": "System B alone and the audio model alone predict different classes",
    "low confidence": "referred at the 0.2 threshold",
    "no clear cause": "none of the above",
}
PHRASES = {
    "slow or hesitant healthy speaker": "long or frequent pauses made a healthy speaker look impaired",
    "fluent impaired speaker": "fluent output in SFT and CTD made an impaired speaker look healthy",
    "short responses": "short responses in several tasks",
    "plain-style healthy participant": "the participant is healthy with plain (unlabelled) transcripts",
    "other speaker present": "another speaker is present in the recordings",
    "text and audio disagree": "the text and audio models disagree",
    "low confidence": "the fused model was unsure (referred at the 0.2 threshold)",
    "no clear cause": "no rule explains this error",
}


def participant_info(ingest: pd.DataFrame, rows: pd.DataFrame) -> pd.DataFrame:
    """Per participant: diagnosis, style, helper flag, age band and gender."""
    meta = pd.read_csv(INGEST_PATH, usecols=["participant_id", "age", "gender"]).drop_duplicates("participant_id")
    helper = pd.Series([transcripts.has_other_speaker(transcripts.read_transcript(ROOT / p))
                        for p in rows["transcript_path"]], index=rows.index)
    info = pd.DataFrame({
        "participant_id": rows["participant_id"],
        "diagnosis": rows["label_3class"].astype(int).map(dict(enumerate(DIAGNOSES))),
        "style": transcript_styles(rows).to_numpy(),
        "helper": helper.groupby(rows["participant_id"]).transform("any").to_numpy(),
    }).drop_duplicates("participant_id").merge(meta, on="participant_id", how="left", validate="1:1")
    band = (info["age"] // 10 * 10)
    info["age_band"] = band.map(lambda b: f"{int(b)}-{int(b) + 9}" if pd.notna(b) else "unknown")
    info["gender"] = info["gender"].fillna("unknown").astype(str)
    return info.drop(columns="age").set_index("participant_id")


def task_features(ingest: pd.DataFrame, ids: set) -> pd.DataFrame:
    """Wide per-participant features: <TASK>_<name> for the manual-text and pause features."""
    features = load_recording_csv(FEATURES_PATH, ingest, "features.py")
    pause_table = load_recording_csv(pauses.OUT_PATH, ingest, "pauses.py")
    table = features.merge(pause_table, on=pauses.KEY_COLUMNS, validate="1:1")
    table = table[table["participant_id"].isin(ids)].set_index(["participant_id", "task"])
    columns = {}
    for name, (source, tasks) in FEATURES.items():
        for task in tasks:
            columns[f"{task}_{name}"] = table[source].xs(task, level="task")
    return pd.DataFrame(columns)


def task_wer(ingest: pd.DataFrame, ids: set, tasks: list[str]) -> pd.DataFrame:
    """Per-transcript word error rate (S + D + I) / reference words, as in src/wer.py; NaN without reference."""
    rows = ingest[ingest["participant_id"].isin(ids) & ingest["task"].isin(tasks)]
    refs = [(pid, task, transcripts.model_text(transcripts.read_transcript(ROOT / path)).split())
            for pid, task, path in zip(rows["participant_id"], rows["task"], rows["transcript_path"])]
    records = []
    for condition in ASR:
        hypotheses = transcripts.condition_texts(ingest, condition)
        for pid, task, ref in refs:
            errors = sum(wer.align_counts(ref, hypotheses[f"{pid}__{task}"].split()))
            records.append({"participant_id": pid, "column": f"{task}_wer_{condition}",
                            "wer": errors / len(ref) if ref else np.nan})
    table = pd.DataFrame(records).pivot(index="participant_id", columns="column", values="wer")
    assert len(table) == len(ids), "word error rates missing for some participants"
    return table[[f"{t}_wer_{c}" for c in ASR for t in tasks]]


def referral_thresholds(c: referral.Probs) -> dict[float, float]:
    """System C manual binary thresholds from the referral results; asserts they reproduce its test shares."""
    table = pd.read_csv(REFERRAL_PATH)
    thresholds = {}
    for share in REFERRAL_SHARES:
        row = table[(table["label_set"] == LABEL_SET) & (table["target_share"] == share)
                    & (table["split"] == "test") & (table["style"] == "all")].iloc[0]
        referred = c.proba.max(axis=1) < row["threshold"]
        assert int(referred.sum()) == int(row["n_referred"]), \
            f"rounded threshold at {share} does not reproduce {REFERRAL_PATH.name}"
        thresholds[share] = float(row["threshold"])
    return thresholds


def error_table(test_probs: dict, other: dict, info: pd.DataFrame, features: pd.DataFrame,
                wers: pd.DataFrame, thresholds: dict[float, float]) -> pd.DataFrame:
    """One row per test participant for System C manual binary (all 80; selection happens later)."""
    c = test_probs["system_c"]
    pred = c.proba.argmax(axis=1)
    names = CLASS_NAMES[LABEL_SET]
    confidence = c.proba.max(axis=1)
    table = pd.DataFrame({
        "participant_id": c.participant_id,
        "misclassified": pred != c.y,
        "true_class": [names[y] for y in c.y],
        "predicted_class": [names[p] for p in pred],
        "confidence": confidence,
    }).set_index("participant_id")
    table = table.join(info)
    for name, p in other.items():
        assert np.array_equal(p.participant_id, c.participant_id), f"{name}: participants differ"
        table[f"wrong_{name}"] = p.proba.argmax(axis=1) != p.y
    for share, threshold in thresholds.items():
        table[f"referred_at_{share}"] = confidence < threshold
    return table.join(features).join(wers)


def select_cases(table: pd.DataFrame) -> pd.DataFrame:
    """Every misclassified participant, padded to MIN_CASES with the lowest-confidence correct ones."""
    cases = table[table["misclassified"]]
    if len(cases) < MIN_CASES:
        extra = table[~table["misclassified"]].nsmallest(MIN_CASES - len(cases), "confidence")
        cases = pd.concat([cases, extra])
    cases = cases.sort_values("confidence", ascending=False)
    labels = [f"E{i:02d}" for i in range(1, len(cases) + 1)]
    return cases.assign(case=labels, status=np.where(cases["misclassified"], "misclassified", "correct"))


def summary_table(table: pd.DataFrame) -> pd.DataFrame:
    """Aggregates for misclassified against correctly classified test participants."""
    groups = {"misclassified": table[table["misclassified"]], "correct": table[~table["misclassified"]]}
    rows = [("n_participants", {g: len(t) for g, t in groups.items()})]
    for column, values in [("diagnosis", DIAGNOSES), ("style", ["labelled", "unlabelled"]),
                           ("helper", [True, False]), ("gender", sorted(table["gender"].unique()))]:
        for value in values:
            rows.append((f"n_{column}_{value}", {g: int((t[column] == value).sum()) for g, t in groups.items()}))
    rows.append(("n_false_impaired (HC predicted MCI/Dementia)",
                 {g: int(((t["true_class"] == "HC") & (t["predicted_class"] != "HC")).sum()) for g, t in groups.items()}))
    rows.append(("n_false_healthy (MCI/Dementia predicted HC)",
                 {g: int(((t["true_class"] != "HC") & (t["predicted_class"] == "HC")).sum()) for g, t in groups.items()}))
    rows.append(("median_confidence", {g: t["confidence"].median() for g, t in groups.items()}))
    for share in REFERRAL_SHARES:
        rows.append((f"share_referred_at_{share}", {g: t[f"referred_at_{share}"].mean() for g, t in groups.items()}))
    feature_columns = [c for c in table.columns if c.split("_", 1)[0] in TASKS]
    for column in feature_columns:
        rows.append((f"median_{column}", {g: t[column].median() for g, t in groups.items()}))
    for name in OTHER_SYSTEMS:
        rows.append((f"n_also_wrong_{name}", {g: int(t[f"wrong_{name}"].sum()) for g, t in groups.items()}))
    return pd.DataFrame([{"measure": m, **{g: tidy(v) for g, v in values.items()}} for m, values in rows],
                        dtype=object)


def tidy(value: object) -> object:
    """Counts stay integers, other values are rounded to 4 decimals; NaN stays empty."""
    if isinstance(value, (bool, np.bool_)):
        return int(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    return round(float(value), 4) if pd.notna(value) else None


def sft_b_ensemble(text: str, labels: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """System B binary SFT out-of-fold seed ensemble; asserts the per-seed mean matches results/."""
    path = system_b.PROGRESS_DIR / f"progress_final_{text}.json"
    items = json.loads(path.read_text(encoding="utf-8"))
    setting = system_b.setting_text(system_b.read_chosen()[f"{LABEL_SET}/SFT"])
    records = [items[f"{LABEL_SET}/SFT/{setting}/seed={seed}"] for seed in system_b.FINAL_SEEDS]
    ids = records[0]["participant_ids"]
    assert all(r["participant_ids"] == ids for r in records), f"{path.name}: participants differ between seeds"
    seeds = np.array([r["proba"] for r in records])
    y = labels.loc[ids].to_numpy(dtype=int)
    classes = np.arange(len(CLASS_NAMES[LABEL_SET]))
    scores = [compute_metrics(y, p, classes) for p in seeds]
    cv = pd.read_csv(RESULTS_DIR / f"A3_system_b_cv_{text}.csv")
    reference = cv[(cv["label_set"] == LABEL_SET) & (cv["task"] == "SFT") & (cv["style"] == "all")].iloc[0]
    referral.check_scores(float(np.mean([s["macro_f1"] for s in scores])),
                          float(np.mean([s["auc"] for s in scores])), reference, f"System B SFT {text}")
    correct = seeds.mean(axis=0).argmax(axis=1) == y
    return np.array(ids), correct


def sft_compare(train_rows: pd.DataFrame, ingest: pd.DataFrame, info: pd.DataFrame) -> pd.DataFrame:
    """Manual against each ASR text for System B binary SFT, aggregate counts and medians only."""
    labels = train_rows.drop_duplicates("participant_id").set_index("participant_id")["label_binary"]
    correct = {}
    for text in transcripts.CONDITIONS:
        ids, ok = sft_b_ensemble(text, labels)
        correct[text] = pd.Series(ok, index=ids).sort_index()
    for text in ASR:
        assert correct[text].index.equals(correct["manual"].index), f"{text}: SFT participants differ"
    ids = set(correct["manual"].index)
    features = task_features(ingest, ids)
    wers = task_wer(ingest, ids, ["SFT"])
    data = info.loc[sorted(ids)].join(features).join(wers)
    rows = []
    for asr in ASR:
        manual_ok, asr_ok = correct["manual"], correct[asr]
        categories = {
            "correct_only_manual": manual_ok & ~asr_ok,
            "correct_only_automatic": ~manual_ok & asr_ok,
            "correct_both": manual_ok & asr_ok,
            "correct_neither": ~manual_ok & ~asr_ok,
        }
        for category, mask in categories.items():
            group = data.loc[mask[mask].index]
            measures = {"n_participants": len(group)}
            if category == "correct_only_automatic":
                measures |= {f"n_diagnosis_{d}": int((group["diagnosis"] == d).sum()) for d in DIAGNOSES}
                measures |= {f"n_style_{s}": int((group["style"] == s).sum()) for s in ["labelled", "unlabelled"]}
                measures |= {f"n_helper_{h}": int((group["helper"] == h).sum()) for h in [True, False]}
            measures |= {
                "median_manual_SFT_words": group["SFT_words"].median(),
                "median_manual_SFT_fillers_per_100w": group["SFT_fillers_per_100w"].median(),
                "median_manual_SFT_animals": group["SFT_animals"].median(),
                **{f"median_SFT_wer_{c}": group[f"SFT_wer_{c}"].median() for c in ASR},
            }
            rows += [{"comparison": f"manual_vs_{asr}", "category": category, "measure": m, "value": tidy(v)}
                     for m, v in measures.items()]
    return pd.DataFrame(rows, dtype=object)


def training_medians() -> pd.DataFrame:
    """Median per class (HC, impaired) and task of words, pause length, pause ratio and SFT animals.

    Training split only; index (class, task), columns words, pause_mean_s, pause_ratio, animals.
    """
    ingest, train = load_training()
    features = load_recording_csv(FEATURES_PATH, ingest, "features.py")
    pause_table = load_recording_csv(pauses.OUT_PATH, ingest, "pauses.py")
    data = (train[["participant_id", "task", "label_binary"]]
            .merge(features, on=pauses.KEY_COLUMNS, how="left", validate="1:1")
            .merge(pause_table, on=pauses.KEY_COLUMNS, how="left", validate="1:1"))
    assert len(data) == len(train) and data[["speech_pat_words", "pause_mean_s"]].notna().all().all(), \
        "training features or pauses missing"
    data["class"] = data["label_binary"].map(dict(enumerate(CLASS_NAMES[LABEL_SET])))
    columns = {"speech_pat_words": "words", "pause_mean_s": "pause_mean_s", "pause_ratio": "pause_ratio",
               "speech_sft_items": "animals"}
    return data.groupby(["class", "task"])[list(columns)].median().rename(columns=columns)


def reference_table(medians: pd.DataFrame) -> pd.DataFrame:
    """Per measure and task: training medians per class and whether the pair is usable in a rule.

    A pair is usable when the impaired median differs from the healthy one in the expected direction
    (EXPECTED) by at least MIN_SEPARATION of the healthy median. SFT animals is used only by the fluent
    impaired speaker rule, against the healthy median, and is not tested for usability.
    """
    rows = []
    for measure in [*EXPECTED, "animals"]:
        for task in (TASKS if measure in EXPECTED else ["SFT"]):
            hc, imp = medians.loc[("HC", task), measure], medians.loc[(IMPAIRED, task), measure]
            row = {"measure": measure, "task": task, "median_HC": hc, f"median_{IMPAIRED}": imp,
                   "expected_impaired": EXPECTED.get(measure, ""), "separation_share": None, "usable": None}
            if measure in EXPECTED:
                gap = (hc - imp) if EXPECTED[measure] == "lower" else (imp - hc)
                row["separation_share"] = gap / hc if hc else np.nan
                row["usable"] = bool(hc and gap >= MIN_SEPARATION * hc)
            rows.append(row)
    return pd.DataFrame(rows)


def usable_pairs(reference: pd.DataFrame) -> set[tuple[str, str]]:
    return {(r.measure, r.task) for r in reference.itertuples() if r.usable is True}


def error_categories(case: pd.Series, medians: pd.DataFrame,
                     usable: set[tuple[str, str]]) -> tuple[list[str], list[str]]:
    """Categories by the fixed rules, and short summaries of the values that triggered them."""
    impaired = medians.xs(IMPAIRED, level="class")
    healthy = medians.xs("HC", level="class")
    true_hc, pred_hc = case["true_class"] == "HC", case["predicted_class"] == "HC"
    categories, evidence = [], []

    pause_pairs = [(m, t) for t in TASKS for m in ("pause_mean_s", "pause_ratio") if (m, t) in usable]
    slow = [(m, t) for m, t in pause_pairs if case[f"{t}_{m}"] > impaired.loc[t, m]]
    if true_hc and not pred_hc and len(slow) >= MIN_TASKS:
        categories.append("slow or hesitant healthy speaker")
        names = {"pause_mean_s": "mean pause {:.2f} s", "pause_ratio": "pause ratio {:.2f}"}
        evidence.append("pauses above the impaired median: " + ", ".join(
            f"{t} {names[m].format(case[f'{t}_{m}'])}" for m, t in slow))
    if (not true_hc and pred_hc and case["SFT_animals"] >= healthy.loc["SFT", "animals"]
            and case["CTD_words"] >= healthy.loc["CTD", "words"]):
        categories.append("fluent impaired speaker")
        evidence.append(f"{case['SFT_animals']:.0f} SFT animals and {case['CTD_words']:.0f} CTD words, at or "
                        "above the HC median")
    word_tasks = [t for t in TASKS if ("words", t) in usable]
    short = [t for t in word_tasks if case[f"{t}_words"] < impaired.loc[t, "words"]]
    if word_tasks and len(short) >= min(MIN_TASKS, len(word_tasks)):
        categories.append("short responses")
        evidence.append("word count below the impaired median in " + ", ".join(
            f"{t} ({case[f'{t}_words']:.0f})" for t in short))
    if case["diagnosis"] == "HC" and case["style"] == "unlabelled":
        categories.append("plain-style healthy participant")
    if bool(case["helper"]):
        categories.append("other speaker present")
    if bool(case["wrong_system_b_manual"]) != bool(case["wrong_audio"]):
        categories.append("text and audio disagree")
        right = "audio" if bool(case["wrong_system_b_manual"]) else "System B"
        evidence.append(f"only {right} alone was right")
    if bool(case["referred_at_0.2"]):
        categories.append("low confidence")
        evidence.append(f"confidence {case['confidence']:.2f}")
    if not categories:
        categories.append("no clear cause")
    return categories, evidence


def describe(case: pd.Series, evidence: list[str]) -> str:
    who = {"HC": "Healthy control", "MCI": "Participant with MCI", "Dementia": "Participant with dementia"}
    gender = {"male": "man", "female": "woman", "M": "man", "F": "woman"}.get(case["gender"], case["gender"])
    text = (f"{who[case['diagnosis']]}, {case['style']} transcripts, age {case['age_band']}, {gender}"
            + ("; another speaker present" if bool(case["helper"]) else ""))
    return text + ("; " + "; ".join(evidence) if evidence else "")


def explain(categories: list[str]) -> str:
    phrases = [PHRASES[c] for c in categories]
    joined = phrases[0] if len(phrases) == 1 else ", ".join(phrases[:-1]) + " and " + phrases[-1]
    return joined[0].upper() + joined[1:] + "."


def main_table() -> None:
    """--table: categories per misclassified case from the saved case table; no retraining or scoring."""
    assert ERRORS_PATH.exists(), f"{ERRORS_PATH.relative_to(ROOT).as_posix()} not found; run without --table first"
    cases = pd.read_csv(ERRORS_PATH)
    assert "participant_id" not in cases.columns, "case table holds participant IDs"
    errors = cases[cases["status"] == "misclassified"].reset_index(drop=True)
    medians = training_medians()
    reference = reference_table(medians)
    usable = usable_pairs(reference)
    rows, counts = [], []
    for _, case in errors.iterrows():
        categories, evidence = error_categories(case, medians, usable)
        direction = "HC predicted impaired" if case["true_class"] == "HC" else "impaired predicted HC"
        rows.append({"label": case["case"], "case": describe(case, evidence), "gold": case["true_class"],
                     "predicted": case["predicted_class"], "confidence": round(float(case["confidence"]), 3),
                     "categories": "; ".join(categories), "explanation": explain(categories)})
        counts += [{"category": c, "direction": direction} for c in categories]
    table = pd.DataFrame(rows)
    table.to_csv(TABLE_PATH, index=False)

    directions = ["HC predicted impaired", "impaired predicted HC"]
    tally = pd.crosstab(pd.Categorical([c["category"] for c in counts], categories=list(CATEGORY_RULES)),
                        pd.Categorical([c["direction"] for c in counts], categories=directions), dropna=False)
    error_directions = ["HC predicted impaired" if g == "HC" else "impaired predicted HC" for g in table["gold"]]
    totals = pd.Series(error_directions).value_counts().reindex(directions, fill_value=0)
    categories = pd.DataFrame({"category": ["all errors", *CATEGORY_RULES],
                               "rule": ["misclassified test participants, System C manual binary",
                                        *CATEGORY_RULES.values()]})
    for direction in directions:
        categories[direction] = [int(totals[direction]), *tally[direction].astype(int).tolist()]
    categories["total"] = categories[directions].sum(axis=1)
    categories.to_csv(CATEGORIES_PATH, index=False)
    reference.round(4).to_csv(MEDIANS_PATH, index=False)
    print(f"{len(table)} misclassified cases ({', '.join(table['label'].iloc[[0, -1]])}) of {len(cases)} in "
          f"{ERRORS_PATH.name}; categories overlap")
    print(f"Saved {TABLE_PATH.relative_to(ROOT).as_posix()}, {CATEGORIES_PATH.relative_to(ROOT).as_posix()} "
          f"and {MEDIANS_PATH.relative_to(ROOT).as_posix()}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--no-wandb", action="store_true", help="disable Weights & Biases logging")
    parser.add_argument("--table", action="store_true",
                        help="categorise the saved misclassified cases (template section 7); writes "
                             "cache/error_analysis/A4_error_table.csv and results/A4_error_categories.csv")
    args = parser.parse_args()
    if args.table:
        main_table()
        return

    start = time.perf_counter()
    ingest_all = pd.read_csv(INGEST_PATH)
    ingest, train = load_training()
    test = load_test(ingest, train)
    info = participant_info(ingest, pd.concat([train, test], ignore_index=True))

    by_text = {text: referral.load_test_probs(text, "")[LABEL_SET] for text in transcripts.CONDITIONS}
    test_probs = by_text["manual"]
    other = {name: by_text[text][system] for name, (system, text) in OTHER_SYSTEMS.items()}
    test_ids = set(test["participant_id"])
    assert set(test_probs["system_c"].participant_id) == test_ids, "System C test participants differ"
    features = task_features(ingest_all, test_ids)
    wers = task_wer(ingest_all, test_ids, TASKS)
    table = error_table(test_probs, other, info, features, wers, referral_thresholds(test_probs["system_c"]))
    cases = select_cases(table)
    summary = summary_table(table)
    sft = sft_compare(train, ingest_all, info)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cases.reset_index()[["case", "participant_id"]].to_csv(KEY_PATH, index=False)
    ordered = ["case", "status", *[c for c in cases.columns if c not in ("case", "status", "misclassified")]]
    cases[ordered].round(4).to_csv(ERRORS_PATH, index=False)
    summary.round(4).to_csv(SUMMARY_PATH, index=False)
    sft.round(4).to_csv(SFT_PATH, index=False)
    elapsed = time.perf_counter() - start

    run_dir = RUNS_DIR / f"SpeechCI_ErrorAnalysis_system_c_manual_{datetime.now():%Y%m%d_%H%M%S}"
    run_dir.mkdir(parents=True)
    log = RunLog()
    log(f"Run folder: {run_dir.relative_to(ROOT).as_posix()}")
    log(f"System C manual binary test: {int(table['misclassified'].sum())} misclassified of {len(table)}; "
        f"{len(cases)} cases in {ERRORS_PATH.relative_to(ROOT).as_posix()}")
    log(f"Saved {SUMMARY_PATH.relative_to(ROOT).as_posix()} and {SFT_PATH.relative_to(ROOT).as_posix()}")
    log(f"Total elapsed: {elapsed:.1f} s")
    config = {
        "main_system": "System C, manual text, binary, all tasks, seed ensemble (cache/test_probs/system_c_manual.csv)",
        "cases": f"every misclassified test participant, padded to {MIN_CASES} with the lowest-confidence "
                 "correct ones; labels E01... in descending confidence",
        "other_systems": {k: f"cache/test_probs/{s}_{t}.csv" for k, (s, t) in OTHER_SYSTEMS.items()},
        "features": {k: v[0] for k, v in FEATURES.items()},
        "wer": "per transcript (S + D + I) / reference words on transcripts.model_text, alignment of src/wer.py",
        "referral": f"thresholds at {REFERRAL_SHARES} from {REFERRAL_PATH.name}",
        "sft_compare": "System B binary SFT out-of-fold seed ensemble, training split only; categories per "
                       "manual-vs-ASR pair",
        "outputs": [p.relative_to(ROOT).as_posix() for p in (SUMMARY_PATH, SFT_PATH, ERRORS_PATH, KEY_PATH)],
    }
    (run_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    metrics = {"error_summary": to_json_records(summary.round(4)), "sft_b_compare": to_json_records(sft.round(4)),
               "elapsed_s": round(elapsed, 1)}
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (run_dir / "log.txt").write_text("\n".join(log.lines) + "\n", encoding="utf-8")

    if not args.no_wandb:
        wandb_run = start_wandb(run_dir.name, config, tags=[ERROR_TAG])
        wandb_run.log({"error_summary": wandb.Table(dataframe=summary.round(4).astype({"measure": str})),
                       "sft_b_compare": wandb.Table(dataframe=sft.round(4))})
        wandb_run.finish()


if __name__ == "__main__":
    main()
