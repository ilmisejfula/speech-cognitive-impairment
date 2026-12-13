"""Confidence-based referral (RQ3) for System A, System B, the audio model and System C.

At the all-tasks level (per-participant mean of the three task probabilities; System B and
System C use the seed ensemble, the mean of seeds 42 to 46), confidence is the highest class
probability. For each target referral share (0 to 0.5) the threshold is the quantile of the
training participants' out-of-fold confidence at that share, so the least confident are
referred first. Each fixed threshold is then applied to the test probabilities in
cache/test_probs/; nothing is chosen on test results. Metrics on the kept (not referred)
participants are reported for the training out-of-fold and the test probabilities, for all
participants and per transcript style.

Out-of-fold probabilities come from the cross-validation outputs:
    System A   runs/SpeechCI_SystemA_all_<text>[_nooth]_<ts>/predictions.csv (newest)
    System B   cache/system_b/progress_final_<text>[_nooth].json (per seed)
    audio      runs/SpeechCI_SystemC_all_<text>[_nooth]_<ts>/predictions_audio.csv (newest)
    System C   runs/SpeechCI_SystemC_all_<text>[_nooth]_<ts>/predictions.csv (newest, seed ensemble)
Each is checked against the aggregate cross-validation and test results in results/ before use.

Usage (from the repo root):
    python src/referral.py
    python src/referral.py --exclude-other-speaker
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import wandb
from matplotlib.figure import Figure

import system_b
import transcripts
from evaluation import (
    CLASS_NAMES,
    LABEL_SETS,
    RESULTS_DIR,
    ROOT,
    RUNS_DIR,
    STYLES,
    TASKS,
    TEST_PROBS_DIR,
    RunLog,
    compute_metrics,
    exclude_other_speaker_split,
    load_test,
    load_training,
    log_split_exclusion,
    save_figure,
    start_wandb,
    to_json_records,
    transcript_styles,
)

SYSTEMS = {"system_a": "System A", "system_b": "System B", "audio": "Audio", "system_c": "System C"}
SEEDED = {"system_b", "system_c"}
TEXTS = transcripts.CONDITIONS
TARGET_SHARES = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
FIGURES_DIR = ROOT / "figures"
REFERRAL_TAG = "referral"
TOLERANCE = 0.0005 + 1e-9  # results/ files are rounded to 3 decimals
# Categorical slots 1-4 of the validated default palette (light surface); marker shapes and
# direct end labels carry identity as well, because three slots sit below 3:1 contrast.
COLORS = {"system_a": "#257de0", "system_b": "#f47230", "audio": "#00b894", "system_c": "#f2a600"}
MARKERS = {"system_a": "o", "system_b": "s", "audio": "^", "system_c": "D"}
TEXT_INK, MUTED_INK, GRID_INK = "#1f1f1f", "#6b6b6b", "#e6e6e6"


@dataclass(frozen=True)
class Probs:
    """All-tasks probabilities for one label set, sorted by participant; classes 0..k-1."""
    participant_id: np.ndarray
    y: np.ndarray
    proba: np.ndarray


def newest_run(prefix: str) -> Path:
    """Newest run folder named <prefix>_<timestamp>."""
    runs = sorted(p for p in RUNS_DIR.glob(f"{prefix}_2*") if p.is_dir())
    assert runs, f"no run folder runs/{prefix}_<timestamp>"
    return runs[-1]


def from_predictions(path: Path, label_set: str, seed: str | None = None) -> Probs:
    """The all-tasks rows of a predictions.csv or cache/test_probs/ file for one label set.

    seed selects the rows of that seed in a cache/test_probs/ file ("ensemble" for B and C).
    """
    assert path.exists(), f"{path.relative_to(ROOT).as_posix()} not found"
    table = pd.read_csv(path, dtype={"seed": str} if seed is not None else None)
    rows = table[(table["task"] == "all") & (table["label_set"] == label_set)]
    if seed is not None:
        rows = rows[rows["seed"] == seed]
    rows = rows.sort_values("participant_id")
    assert rows["participant_id"].is_unique and len(rows), f"{path.name}: {label_set} rows not one per participant"
    proba = rows[[f"proba_{c}" for c in range(len(CLASS_NAMES[label_set]))]].to_numpy(dtype=float)
    assert np.isfinite(proba).all(), f"{path.name}: missing probabilities"
    return Probs(rows["participant_id"].to_numpy(), rows["y_true"].to_numpy(dtype=int), proba)


def system_b_seeds(path: Path, label_set: str, labels: pd.Series) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """System B's out-of-fold all-tasks probabilities per seed (seeds x participants x classes)."""
    assert path.exists(), f"{path.relative_to(ROOT).as_posix()} not found"
    items = json.loads(path.read_text(encoding="utf-8"))
    chosen = system_b.read_chosen()
    ids, per_task = None, []
    for task in TASKS:
        setting = system_b.setting_text(chosen[f"{label_set}/{task}"])
        seeds = []
        for seed in system_b.FINAL_SEEDS:
            record = items[f"{label_set}/{task}/{setting}/seed={seed}"]
            ids = record["participant_ids"] if ids is None else ids
            assert record["participant_ids"] == ids, f"{path.name}: participants differ between runs"
            seeds.append(np.array(record["proba"]))
        per_task.append(np.array(seeds))
    order = np.argsort(ids)
    seed_probas = np.mean(per_task, axis=0)[:, order]
    pids = np.array(ids)[order]
    return pids, labels.loc[pids].to_numpy(dtype=int), seed_probas


def cv_reference(path: Path, label_set: str) -> pd.Series:
    table = pd.read_csv(path)
    return table[(table["label_set"] == label_set) & (table["task"] == "all") & (table["style"] == "all")].iloc[0]


def check_scores(macro_f1: float, auc: float, reference: pd.Series, what: str) -> None:
    assert abs(macro_f1 - reference["macro_f1"]) <= TOLERANCE and abs(auc - reference["auc"]) <= TOLERANCE, \
        f"{what}: macro F1 {macro_f1:.4f} / AUC {auc:.4f} do not match {reference['macro_f1']} / {reference['auc']}"


def seed_mean_scores(y: np.ndarray, seed_probas: np.ndarray, classes: np.ndarray) -> tuple[float, float]:
    scores = [compute_metrics(y, proba, classes) for proba in seed_probas]
    return float(np.mean([s["macro_f1"] for s in scores])), float(np.mean([s["auc"] for s in scores]))


def load_training_probs(text: str, nooth: str, labels: dict[str, pd.Series], log: RunLog) -> dict:
    """Out-of-fold all-tasks probabilities per system and label set, checked against results/."""
    a_dir = newest_run(f"SpeechCI_SystemA_all_{text}{nooth}")
    c_dir = newest_run(f"SpeechCI_SystemC_all_{text}{nooth}")
    b_path = system_b.PROGRESS_DIR / f"progress_final_{text}{nooth}.json"
    a_cv = RESULTS_DIR / ("A2_system_a_cv.csv" if text == "manual" and not nooth
                          else f"A3_system_a_cv_{text}{nooth}.csv")
    sources = {"system_a": a_dir / "predictions.csv", "system_b": b_path,
               "audio": c_dir / "predictions_audio.csv", "system_c": c_dir / "predictions.csv"}
    log(f"{text}{nooth} out-of-fold sources: "
        + ", ".join(f"{k} {p.relative_to(ROOT).as_posix()}" for k, p in sources.items()))
    probs = {}
    for label_set in LABEL_SETS:
        classes = np.arange(len(CLASS_NAMES[label_set]))
        a = from_predictions(sources["system_a"], label_set)
        audio = from_predictions(sources["audio"], label_set)
        c = from_predictions(sources["system_c"], label_set)
        b_ids, b_y, b_seeds = system_b_seeds(b_path, label_set, labels[label_set])
        b = Probs(b_ids, b_y, b_seeds.mean(axis=0))
        for name, p in [("System A", a), ("audio", audio)]:
            s = compute_metrics(p.y, p.proba, classes)
            reference_path = a_cv if name == "System A" else RESULTS_DIR / f"A3_system_c_audio_cv{nooth}.csv"
            check_scores(s["macro_f1"], s["auc"], cv_reference(reference_path, label_set),
                         f"{name} {text}{nooth} {label_set} out-of-fold")
        check_scores(*seed_mean_scores(b_y, b_seeds, classes),
                     cv_reference(RESULTS_DIR / f"A3_system_b_cv_{text}{nooth}.csv", label_set),
                     f"System B {text}{nooth} {label_set} out-of-fold")
        for p in (a, audio, c):
            assert np.array_equal(p.participant_id, b.participant_id), f"{text}{nooth}: participants differ"
        assert np.allclose(c.proba, 0.5 * b.proba + 0.5 * audio.proba, atol=1e-6), \
            f"System C {text}{nooth} {label_set}: out-of-fold probabilities are not the 0.5 fusion of B and audio"
        probs[label_set] = {"system_a": a, "system_b": b, "audio": audio, "system_c": c}
    return probs


def load_test_probs(text: str, nooth: str) -> dict:
    """Test all-tasks probabilities per system and label set, checked against results/A4_test_*.csv."""
    probs = {}
    for label_set in LABEL_SETS:
        classes = np.arange(len(CLASS_NAMES[label_set]))
        probs[label_set] = {}
        for system in SYSTEMS:
            path = TEST_PROBS_DIR / f"{system}_{text}{nooth}.csv"
            reference = cv_reference(RESULTS_DIR / f"A4_test_{system}_{text}{nooth}.csv", label_set)
            if system in SEEDED:
                seeds = [from_predictions(path, label_set, str(s)) for s in system_b.FINAL_SEEDS]
                check_scores(*seed_mean_scores(seeds[0].y, np.array([p.proba for p in seeds]), classes),
                             reference, f"{system} {text}{nooth} {label_set} test")
                p = from_predictions(path, label_set, "ensemble")
                assert np.allclose(p.proba, np.mean([s.proba for s in seeds], axis=0), atol=1e-9), \
                    f"{path.name}: ensemble rows are not the mean of the seeds"
            else:
                p = from_predictions(path, label_set)
                s = compute_metrics(p.y, p.proba, classes)
                check_scores(s["macro_f1"], s["auc"], reference, f"{system} {text}{nooth} {label_set} test")
            probs[label_set][system] = p
    return probs


def check_participants(probs: dict, ids: set, labels: dict[str, pd.Series], what: str) -> None:
    for label_set, by_system in probs.items():
        for system, p in by_system.items():
            assert set(p.participant_id) == ids, f"{what} {system} {label_set}: participants differ from the split"
            assert np.array_equal(p.y, labels[label_set].loc[p.participant_id].to_numpy(dtype=int)), \
                f"{what} {system} {label_set}: labels differ from cache/ingest.csv"


def kept_metrics(p: Probs, referred: np.ndarray, mask: np.ndarray, classes: np.ndarray) -> dict:
    """Share referred and metrics on the kept participants within mask."""
    kept = mask & ~referred
    pred = p.proba.argmax(axis=1)
    out = {"n_participants": int(mask.sum()), "n_referred": int((mask & referred).sum()),
           "share_referred": float((mask & referred).sum() / mask.sum()), "n_kept": int(kept.sum()),
           "accuracy_kept": float((pred[kept] == p.y[kept]).mean()),
           "accuracy_referred": float((pred[mask & referred] == p.y[mask & referred]).mean())
           if (mask & referred).any() else np.nan}
    scores = compute_metrics(p.y[kept], p.proba[kept], classes)
    out |= {"macro_f1_kept": scores["macro_f1"], "auc_kept": scores["auc"],
            **{f"recall_class_{c}_kept": scores[f"recall_class_{c}"] for c in classes}}
    return out


def referral_rows(train: Probs, test: Probs, label_set: str, styles: pd.Series) -> list[dict]:
    """One row per target share, split and style; thresholds from the training confidences only."""
    classes = np.arange(len(CLASS_NAMES[label_set]))
    confidence = {"train_oof": train.proba.max(axis=1), "test": test.proba.max(axis=1)}
    rows = []
    for share in TARGET_SHARES:
        threshold = float(np.quantile(confidence["train_oof"], share))
        for split, p in [("train_oof", train), ("test", test)]:
            referred = confidence[split] < threshold
            style = styles.loc[p.participant_id].to_numpy()
            masks = {"all": np.ones(len(p.y), dtype=bool), **{s: style == s for s in STYLES[1:]}}
            for name, mask in masks.items():
                if mask.any():
                    rows.append({"label_set": label_set, "target_share": share, "threshold": threshold,
                                 "split": split, "style": name, **kept_metrics(p, referred, mask, classes)})
    return rows


def curves_png(results: dict[str, pd.DataFrame], label_set: str, text: str, nooth: str, path: Path) -> None:
    """Test accuracy on kept participants against the share referred, one line per system."""
    fig = Figure(figsize=(6.8, 4.4))
    ax = fig.subplots()
    ends = {}
    for system, frame in results.items():
        rows = frame[(frame["label_set"] == label_set) & (frame["split"] == "test") & (frame["style"] == "all")]
        ax.plot(rows["share_referred"], rows["accuracy_kept"], color=COLORS[system], marker=MARKERS[system],
                markersize=6, linewidth=2, label=SYSTEMS[system],
                markeredgecolor="white", markeredgewidth=1)
        ends[system] = (rows["share_referred"].iloc[-1], rows["accuracy_kept"].iloc[-1])
    # Direct labels in a right-hand gutter, spread so they never overlap, with a thin leader to each end.
    low, high = ax.get_ylim()
    gap = 0.06 * (high - low)
    label_y, previous = {}, -np.inf
    for system, (_, y) in sorted(ends.items(), key=lambda item: item[1][1]):
        label_y[system] = previous = max(y, previous + gap)
    shift = max(0.0, max(label_y.values()) - high + gap / 2)
    gutter_x = max(x for x, _ in ends.values()) + 0.05
    for system, (x, y) in ends.items():
        ax.annotate(SYSTEMS[system], (x, y), xytext=(gutter_x, label_y[system] - shift), textcoords="data",
                    va="center", fontsize=8, color=TEXT_INK,
                    arrowprops={"arrowstyle": "-", "color": MUTED_INK, "linewidth": 0.6, "shrinkA": 0,
                                "shrinkB": 4})
    ax.set_ylim(low, high)
    ax.set_xlim(-0.02, gutter_x + 0.13)
    ax.set_xlabel("Share of test participants referred", color=TEXT_INK)
    ax.set_ylabel("Accuracy on kept test participants", color=TEXT_INK)
    group = "without other-speaker participants" if nooth else "all participants"
    ax.set_title(f"Referral, {label_set}, {text} text, {group}", color=TEXT_INK, fontsize=10)
    ax.grid(color=GRID_INK, linewidth=0.8)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(MUTED_INK)
    ax.tick_params(colors=MUTED_INK)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.text(0.01, -0.03, "Thresholds fixed on training out-of-fold confidence (target shares 0 to 0.5); "
             "B and C: seed ensemble.", fontsize=6.5, color=MUTED_INK)
    save_figure(fig, path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--exclude-other-speaker", action="store_true",
                        help="use the _nooth probabilities on both sides (participants with another speaker "
                             "in any manual transcript excluded from training and test)")
    parser.add_argument("--no-wandb", action="store_true", help="disable Weights & Biases logging")
    args = parser.parse_args()
    nooth = "_nooth" if args.exclude_other_speaker else ""

    start = time.perf_counter()
    ingest, train = load_training()
    test = load_test(ingest, train)
    exclusion = None
    if args.exclude_other_speaker:
        train, test, exclusion = exclude_other_speaker_split(train, test)
    rows = pd.concat([train, test], ignore_index=True)
    participants = rows.drop_duplicates("participant_id").set_index("participant_id")
    labels = {label_set: participants[col] for label_set, col in LABEL_SETS.items()}
    styles = pd.Series(transcript_styles(rows).to_numpy(), index=rows["participant_id"]).groupby(level=0).first()

    run_dir = RUNS_DIR / f"SpeechCI_Referral_all{nooth}_{datetime.now():%Y%m%d_%H%M%S}"
    run_dir.mkdir(parents=True)
    wandb_run = None if args.no_wandb else start_wandb(run_dir.name, {
        "target_shares": TARGET_SHARES, "systems": list(SYSTEMS), "texts": TEXTS,
        "exclude_other_speaker": args.exclude_other_speaker,
    }, tags=[REFERRAL_TAG])
    log = RunLog()
    log(f"Run folder: {run_dir.relative_to(ROOT).as_posix()}")
    log(f"Training: {train['participant_id'].nunique()} participants; test: {test['participant_id'].nunique()}")
    if exclusion:
        log_split_exclusion(exclusion, log)

    outputs, all_results = [], {}
    for text in TEXTS:
        train_probs = load_training_probs(text, nooth, labels, log)
        test_probs = load_test_probs(text, nooth)
        check_participants(train_probs, set(train["participant_id"]), labels, f"{text}{nooth} training")
        check_participants(test_probs, set(test["participant_id"]), labels, f"{text}{nooth} test")
        all_results[text] = {}
        for system in SYSTEMS:
            frame = pd.DataFrame([
                row for label_set in LABEL_SETS
                for row in referral_rows(train_probs[label_set][system], test_probs[label_set][system],
                                         label_set, styles)
            ])
            frame = frame.round({c: 4 for c in ["threshold"]} | {
                c: 3 for c in frame.columns if c.endswith("_kept") or c in ["share_referred", "accuracy_referred"]})
            path = RESULTS_DIR / f"A4_referral_{system}_{text}{nooth}.csv"
            frame.to_csv(path, index=False)
            outputs.append(path)
            all_results[text][system] = frame
            summary = frame[(frame["split"] == "test") & (frame["style"] == "all")]
            for label_set, group in summary.groupby("label_set", sort=False):
                log(f"{SYSTEMS[system]} {text}{nooth} {label_set} test: "
                    + ", ".join(f"{r.target_share:.1f}->{r.share_referred:.2f} acc {r.accuracy_kept:.3f}"
                                for r in group.itertuples()))

    figures = []
    for text in TEXTS:
        for label_set in LABEL_SETS:
            name = f"A4_referral_{label_set}" + ("" if text == "manual" else f"_{text}") + nooth + ".png"
            for path in (FIGURES_DIR / name, run_dir / "plots" / name):
                curves_png(all_results[text], label_set, text, nooth, path)
            figures.append(FIGURES_DIR / name)
    elapsed = time.perf_counter() - start

    config = {
        "inputs": "out-of-fold: runs/SpeechCI_SystemA_all_*, runs/SpeechCI_SystemC_all_* (newest), "
                  "cache/system_b/progress_final_*; test: cache/test_probs/*",
        "level": "all tasks (per-participant mean of the three task probabilities)",
        "seeded_systems": "seed ensemble (mean of seeds 42 to 46) for training and test",
        "confidence": "highest class probability",
        "thresholds": "quantile of the training out-of-fold confidence at each target share; "
                      "a participant is referred if confidence < threshold",
        "target_shares": TARGET_SHARES,
        "test": "fixed thresholds applied to the test probabilities; nothing chosen on test results",
        "exclude_other_speaker": exclusion,
        "outputs": [p.relative_to(ROOT).as_posix() for p in outputs + figures],
    }
    (run_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    combined = pd.concat([f.assign(system=s, text=t) for t, by in all_results.items() for s, f in by.items()],
                         ignore_index=True)
    (run_dir / "metrics.json").write_text(json.dumps({"results": to_json_records(combined),
                                                      "elapsed_s": round(elapsed, 1)}, indent=2),
                                          encoding="utf-8")
    log(f"\nSaved {len(outputs)} results files and {len(figures)} figures; total elapsed: {elapsed:.1f} s")
    (run_dir / "log.txt").write_text("\n".join(log.lines) + "\n", encoding="utf-8")

    if wandb_run:
        for text in TEXTS:
            for label_set in LABEL_SETS:
                curves = [f[(f["label_set"] == label_set) & (f["split"] == "test") & (f["style"] == "all")]
                          for f in all_results[text].values()]
                wandb_run.log({f"{label_set}/{text}/test_accuracy_kept_vs_share_referred": wandb.plot.line_series(
                    xs=[c["share_referred"].tolist() for c in curves],
                    ys=[c["accuracy_kept"].tolist() for c in curves],
                    keys=list(SYSTEMS.values()),
                    title=f"Referral: test accuracy on kept vs share referred, {label_set}, {text}{nooth}",
                    xname="share referred",
                )})
        wandb_run.log({"figures": [wandb.Image(str(p)) for p in figures],
                       "results": wandb.Table(dataframe=combined)})
        wandb_run.finish()


if __name__ == "__main__":
    main()
