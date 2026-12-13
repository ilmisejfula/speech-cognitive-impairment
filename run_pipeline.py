"""Run the whole speech-cognitive-impairment pipeline, or some of its stages, in order.

Every stage runs existing modules in src/ as subprocesses: speech-to-text in whisper_env, the
rest in the environment running this script (ml_env_2). Each command declares the outputs it
writes; a command whose outputs all exist is skipped (and logged), so a stage whose outputs all
exist is skipped as a whole. --force reruns the selected stages anyway, except the test stage:
the test split is scored once, so an existing test results file is never rewritten.

Before the first model stage the train/test split is checked with src/evaluation.py (320
training and 80 test participants, no overlap). The pipeline stops at the first failing command
and exits with its exit code. Each command's start, end, duration and exit code is logged to
runs/SpeechCI_Pipeline_<YYYYMMDD>_<HHMMSS>/log.txt.

Usage (from the repo root, in ml_env_2):
    python run_pipeline.py --list
    python run_pipeline.py --dry-run
    python run_pipeline.py
    python run_pipeline.py --stages features..system_a_cv --force --no-wandb
    python run_pipeline.py --download --stages download,ingest
"""

from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
RESULTS = ROOT / "results"
CACHE = ROOT / "cache"
CONDITIONS = ["manual", "whisper", "crisperwhisper"]
SYSTEM_A_TEXT = {"manual": "clean", "whisper": "whisper", "crisperwhisper": "crisperwhisper"}
REFERRAL_SYSTEMS = ["system_a", "system_b", "audio", "system_c"]
TEST_STAGE = "test"


@dataclass(frozen=True)
class FileCount:
    """A folder holding one file per row of cache/ingest.csv."""
    folder: Path
    pattern: str

    def exists(self) -> bool:
        ingest = CACHE / "ingest.csv"
        if not (self.folder.is_dir() and ingest.exists()):
            return False
        with ingest.open(encoding="utf-8") as f:
            rows = sum(1 for _ in f) - 1
        return sum(1 for _ in self.folder.glob(self.pattern)) == rows

    def __str__(self) -> str:
        return f"{rel(self.folder)}/{self.pattern} (one per ingest row)"


Output = Path | FileCount


@dataclass(frozen=True)
class Command:
    module: str
    args: list[str]
    outputs: list[Output]
    env: str = "ml"
    wandb: bool = False

    def argv(self, pythons: dict[str, Path], no_wandb: bool) -> list[str]:
        extra = ["--no-wandb"] if no_wandb and self.wandb else []
        return [str(pythons[self.env]), f"src/{self.module}", *self.args, *extra]

    def shown(self, no_wandb: bool) -> str:
        extra = ["--no-wandb"] if no_wandb and self.wandb else []
        python = "whisper_env python" if self.env == "whisper" else "python"
        return " ".join([python, f"src/{self.module}", *map(shlex.quote, self.args), *extra])

    def done(self) -> bool:
        return all(out.exists() for out in self.outputs)


@dataclass(frozen=True)
class Stage:
    name: str
    description: str
    commands: list[Command]
    model: bool = False
    optional: bool = False
    inputs: list[str] = field(default_factory=list)


def rel(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def results(*names: str) -> list[Path]:
    return [RESULTS / name for name in names]


def system_a(text: str, *flags: str, outputs: list[Path]) -> Command:
    return Command("system_a.py", ["--text", text, *flags], outputs, wandb=True)


def build_stages() -> list[Stage]:
    nooth_names = [f"{c}_nooth" for c in CONDITIONS]
    test_commands = []
    for nooth in (False, True):
        flag = ["--exclude-other-speaker"] if nooth else []
        for condition in CONDITIONS:
            name = f"{condition}_nooth" if nooth else condition
            test_commands += [
                Command("system_a.py", ["--test", "--text", SYSTEM_A_TEXT[condition], *flag],
                        results(f"A4_test_system_a_{name}.csv"), wandb=True),
                Command("system_b.py", ["--test", "--text", condition, *flag],
                        results(f"A4_test_system_b_{name}.csv"), wandb=True),
                Command("system_c.py", ["--test", "--text", condition, *flag],
                        results(f"A4_test_system_c_{name}.csv", f"A4_test_audio_{name}.csv"), wandb=True),
            ]
    return [
        Stage("download", "download PROCESS-2 from Hugging Face (only with --download)",
              [Command("download_data.py", [], [ROOT / "data" / "raw" / "meta-info.csv"])], optional=True,
              inputs=["HF_TOKEN, accepted PROCESS-2 DUA"]),
        Stage("ingest", "index of recordings, transcripts, labels and split",
              [Command("ingest.py", [], [CACHE / "ingest.csv"])], inputs=["data/raw/"]),
        Stage("folds", "participant-level 5-fold CV, stratified by diagnosis and transcript style",
              [Command("folds.py", [], [CACHE / "folds.csv"])], inputs=["cache/ingest.csv"]),
        Stage("transcribe", "speech-to-text: Whisper large-v3 and CrisperWhisper 2.0 turbo",
              [Command("transcribe.py", ["--model", "whisper"],
                       [FileCount(CACHE / "asr" / "whisper_large_v3", "*.json")], env="whisper"),
               Command("transcribe.py", ["--model", "crisper"],
                       [FileCount(CACHE / "asr" / "crisperwhisper2_turbo", "*.json")], env="whisper")],
              inputs=["cache/ingest.csv", "audio"]),
        Stage("wer", "word error rate of the ASR transcripts against the manual ones",
              [Command("wer.py", [], results("A2_wer.csv"))], inputs=["cache/ingest.csv", "cache/asr/"]),
        Stage("features", "hand-made text features per transcript condition",
              [Command("features.py", ["--text", c], [CACHE / f"features_{c}.csv"]) for c in CONDITIONS],
              inputs=["cache/ingest.csv", "cache/asr/"]),
        Stage("pauses", "pause features from the Whisper word timings",
              [Command("pauses.py", [], [CACHE / "pauses.csv"])], inputs=["cache/asr/whisper_large_v3/"]),
        Stage("wavlm", "WavLM Base Plus audio embeddings",
              [Command("audio_embed.py", [], [CACHE / "audio" / "wavlm_base_plus.csv"])],
              inputs=["cache/ingest.csv", "audio"]),
        Stage("leakage", "leakage checks: format markers and transcript style",
              [Command("leakage_check.py", [], results("A2_leakage_check.csv")),
               *[Command("leakage_check.py", ["--text", c], results(f"A3_leakage_style_{c}.csv"))
                 for c in CONDITIONS[1:]]],
              inputs=["cache/ingest.csv", "cache/folds.csv", "cache/features_*.csv"]),
        Stage("system_a_cv", "System A cross-validation (TF-IDF + features + logistic regression)",
              [system_a("clean", outputs=results("A2_system_a_cv.csv", "A2_system_a_grid.csv")),
               system_a("raw", outputs=results("A2_system_a_cv_raw.csv", "A2_system_a_grid_raw.csv")),
               *[system_a(c, outputs=results(f"A3_system_a_cv_{c}.csv", f"A3_system_a_grid_{c}.csv"))
                 for c in CONDITIONS[1:]],
               *[system_a(SYSTEM_A_TEXT[c], "--with-pauses",
                          outputs=results(f"A3_system_a_cv_{c}_pauses.csv", f"A3_system_a_grid_{c}_pauses.csv"))
                 for c in CONDITIONS]],
              model=True, inputs=["cache/ingest.csv", "cache/folds.csv", "cache/features_*.csv", "cache/pauses.csv"]),
        Stage("system_b_grid", "System B (DistilBERT) tuning grid on manual transcripts, seed 42",
              [Command("system_b.py", [], results("A3_system_b_grid_manual.csv"), wandb=True)],
              model=True, inputs=["cache/ingest.csv", "cache/folds.csv"]),
        Stage("system_b_final", "System B chosen settings, seeds 42 to 46, per transcript condition",
              [Command("system_b.py", ["--final", "--text", c], results(f"A3_system_b_cv_{c}.csv"), wandb=True)
               for c in CONDITIONS],
              model=True, inputs=["results/A3_system_b_grid_manual.csv", "cache/asr/"]),
        Stage("system_c_cv", "audio model and System C fusion (0.5 B + 0.5 audio), cross-validation",
              [Command("system_c.py", ["--text", c],
                       results(f"A3_system_c_cv_{c}.csv", "A3_system_c_audio_cv.csv"), wandb=True)
               for c in CONDITIONS],
              model=True, inputs=["cache/audio/wavlm_base_plus.csv", "cache/system_b/progress_final_*.json"]),
        Stage("helper_check", "System A, B and C cross-validation without participants who had a helper",
              [*[system_a(SYSTEM_A_TEXT[c], "--exclude-other-speaker",
                          outputs=results(f"A3_system_a_cv_{n}.csv", f"A3_system_a_grid_{n}.csv"))
                 for c, n in zip(CONDITIONS, nooth_names)],
               *[Command("system_b.py", ["--final", "--text", c, "--exclude-other-speaker"],
                         results(f"A3_system_b_cv_{n}.csv"), wandb=True) for c, n in zip(CONDITIONS, nooth_names)],
               *[Command("system_c.py", ["--text", c, "--exclude-other-speaker"],
                         results(f"A3_system_c_cv_{n}.csv", "A3_system_c_audio_cv_nooth.csv"), wandb=True)
                 for c, n in zip(CONDITIONS, nooth_names)]],
              model=True, inputs=["as for system_a_cv, system_b_final and system_c_cv"]),
        Stage("marker_survival", "clinical markers across transcript conditions; ASR insertions",
              [Command("marker_survival.py", [],
                       [*results("A3_marker_survival.csv", "A3_asr_insertions.csv"),
                        ROOT / "figures" / "A3_marker_auc.png"])],
              inputs=["cache/features_*.csv", "cache/pauses.csv", "results/A2_wer.csv"]),
        Stage(TEST_STAGE, "official test split, scored once: A, B, C for every condition, with and without "
                          "helper exclusion", test_commands, model=True,
              inputs=["training split, settings chosen by cross-validation"]),
        Stage("referral", "confidence-based referral with thresholds from training out-of-fold confidence",
              [Command("referral.py", flag, results(*[f"A4_referral_{s}_{c}{suffix}.csv"
                                                     for s in REFERRAL_SYSTEMS for c in CONDITIONS]), wandb=True)
               for flag, suffix in [([], ""), (["--exclude-other-speaker"], "_nooth")]],
              model=True, inputs=["cross-validation outputs", "cache/test_probs/"]),
        Stage("error_analysis", "System C test errors; System B SFT manual vs automatic transcripts",
              [Command("error_analysis.py", [],
                       [*results("A4_error_summary.csv", "A4_sft_b_compare.csv"),
                        CACHE / "error_analysis" / "A4_errors_system_c_manual.csv"], wandb=True)],
              model=True, inputs=["cache/test_probs/", "results/A4_referral_*.csv"]),
        Stage("efficiency", "compute time, memory and real-time factor per stage on 10 training recordings",
              [Command("efficiency.py", [], [*results("A4_efficiency.csv"), ROOT / "figures" / "A4_efficiency.png"],
                       wandb=True)],
              model=True, inputs=["training recordings", "results/A3_*, results/A4_test_* settings"]),
        Stage("audit", "read-only audit of data, folds, CV, test results, referral and leakage",
              [Command("audit.py", [], results("A4_audit.csv"))],
              inputs=["everything above"]),
    ]


def select(stages: list[Stage], spec: str | None, download: bool) -> list[Stage]:
    """Stages named in spec (names and first..last ranges, comma-separated) in pipeline order."""
    names = [s.name for s in stages]
    if spec is None:
        return [s for s in stages if not s.optional or download]
    chosen: set[str] = set()
    for part in (p.strip() for p in spec.split(",") if p.strip()):
        first, _, last = part.partition("..")
        for name in filter(None, [first, last]):
            if name not in names:
                raise SystemExit(f"unknown stage {name!r}; stages: {', '.join(names)}")
        if last:
            i, j = names.index(first), names.index(last)
            if i > j:
                raise SystemExit(f"range {part!r} runs backwards")
            chosen.update(names[i:j + 1])
        else:
            chosen.add(first)
    return [s for s in stages if s.name in chosen]


class Log:
    def __init__(self, path: Path | None) -> None:
        self.path = path
        self.lines: list[str] = []

    def __call__(self, line: str = "") -> None:
        print(line, flush=True)
        self.lines.append(line)
        if self.path:
            self.path.write_text("\n".join(self.lines) + "\n", encoding="utf-8")


def now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def check_split(pythons: dict[str, Path], log: Log) -> None:
    """Train/test split check with src/evaluation.py; stops the pipeline when it fails."""
    code = ("import evaluation as e; ingest, train = e.load_training(); test = e.load_test(ingest, train); "
            "print(f'split check passed: {train.participant_id.nunique()} training and '"
            "f'{test.participant_id.nunique()} test participants, no overlap')")
    done = subprocess.run([str(pythons["ml"]), "-c", code], cwd=SRC, capture_output=True, text=True)
    if done.returncode:
        log(f"split check FAILED (exit code {done.returncode}): {done.stderr.strip().splitlines()[-1]}")
        raise SystemExit(done.returncode)
    log(done.stdout.strip())


def plan(stage: Stage, force: bool) -> list[tuple[Command, str | None]]:
    """Each command with its skip reason, or None when it would run."""
    planned = []
    for command in stage.commands:
        if stage.name == TEST_STAGE and command.done():
            planned.append((command, "test split already used"))
        elif command.done() and not force:
            planned.append((command, "outputs exist"))
        else:
            planned.append((command, None))
    return planned


def list_stages(stages: list[Stage], no_wandb: bool) -> None:
    for stage in stages:
        flags = [f for f, on in [("model stage", stage.model), ("only with --download", stage.optional)] if on]
        print(f"{stage.name}: {stage.description}" + (f" [{', '.join(flags)}]" if flags else ""))
        for command in stage.commands:
            print(f"    {command.shown(no_wandb)}")
            print(f"        outputs: {', '.join(rel(o) if isinstance(o, Path) else str(o) for o in command.outputs)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stages", help="comma-separated stage names or first..last ranges (default: all)")
    parser.add_argument("--list", action="store_true", help="print the stages and their commands, then stop")
    parser.add_argument("--dry-run", action="store_true", help="print what would run and what would be skipped")
    parser.add_argument("--force", action="store_true",
                        help="rerun the selected stages even if their outputs exist (never the test stage)")
    parser.add_argument("--no-wandb", action="store_true", help="pass --no-wandb to the modules that log to W&B")
    parser.add_argument("--download", action="store_true", help="include the download stage")
    parser.add_argument("--whisper-python", type=Path,
                        default=Path(sys.executable).resolve().parent.parent / "whisper_env" / "python.exe",
                        help="python of whisper_env, for the speech-to-text stage")
    args = parser.parse_args()

    stages = build_stages()
    if args.list:
        list_stages(stages, args.no_wandb)
        return
    selected = select(stages, args.stages, args.download)
    if args.force and any(s.name == TEST_STAGE for s in selected):
        parser.error("--force is never allowed for the test stage; leave 'test' out of --stages")
    pythons = {"ml": Path(sys.executable), "whisper": args.whisper_python}
    if any(c.env == "whisper" for s in selected for c in s.commands) and not args.whisper_python.exists():
        parser.error(f"{args.whisper_python} not found; pass --whisper-python")

    run_dir = None if args.dry_run else ROOT / "runs" / f"SpeechCI_Pipeline_{datetime.now():%Y%m%d_%H%M%S}"
    if run_dir:
        run_dir.mkdir(parents=True)
    log = Log(run_dir / "log.txt" if run_dir else None)
    log(f"{'Dry run' if args.dry_run else 'Run folder: ' + rel(run_dir)}; stages: "
        f"{', '.join(s.name for s in selected)}; force: {args.force}; no-wandb: {args.no_wandb}")
    not_selected = [s.name for s in stages if s not in selected]
    if not_selected:
        log(f"Not selected: {', '.join(not_selected)}")

    rows, split_checked, start_all = [], False, time.perf_counter()
    for stage in selected:
        planned = plan(stage, args.force)
        to_run = [c for c, reason in planned if reason is None]
        log(f"\n== {stage.name}: {stage.description}")
        if stage.model and not split_checked and (to_run or not args.dry_run):
            if args.dry_run:
                log("would check the train/test split (src/evaluation.py) before this model stage")
            else:
                check_split(pythons, log)
            split_checked = True
        for command, reason in planned:
            if reason:
                log(f"skip ({reason}): {command.shown(args.no_wandb)}")
            elif args.dry_run:
                log(f"would run: {command.shown(args.no_wandb)}")
        if not to_run:
            status = "skipped: test split already used" if stage.name == TEST_STAGE else "skipped: outputs exist"
            log(f"stage {stage.name} {status}")
            rows.append((stage.name, status, 0, len(planned), "", "", None, None))
            continue
        if args.dry_run:
            rows.append((stage.name, f"would run {len(to_run)} of {len(planned)}", len(to_run), len(planned),
                         "", "", None, None))
            continue
        stage_start, stage_t0 = now(), time.perf_counter()
        for command in to_run:
            argv = command.argv(pythons, args.no_wandb)
            begin, t0 = now(), time.perf_counter()
            log(f"command: {command.shown(args.no_wandb)}")
            log(f"  start {begin}")
            code = subprocess.run(argv, cwd=ROOT).returncode
            log(f"  end {now()}, duration {time.perf_counter() - t0:.1f} s, exit code {code}")
            if code:
                rows.append((stage.name, "FAILED", len(to_run), len(planned), stage_start, now(),
                             time.perf_counter() - stage_t0, code))
                log_table(rows, log)
                log(f"\nStopped at stage {stage.name}: exit code {code}")
                raise SystemExit(code)
        rows.append((stage.name, f"ran {len(to_run)} of {len(planned)}", len(to_run), len(planned), stage_start,
                     now(), time.perf_counter() - stage_t0, 0))
    log_table(rows, log)
    log(f"\n{'Dry run finished' if args.dry_run else 'Pipeline finished'} in {time.perf_counter() - start_all:.1f} s")


def log_table(rows: list[tuple], log: Log) -> None:
    log("\nstage            status                             start                end                  "
        "duration_s  exit")
    for name, status, _, _, start, end, duration, code in rows:
        log(f"{name:<16} {status:<34} {start or '-':<20} {end or '-':<20} "
            f"{'-' if duration is None else f'{duration:.1f}':>10}  {'-' if code is None else code}")


if __name__ == "__main__":
    main()
