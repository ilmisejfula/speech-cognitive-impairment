"""Figures for the report from the aggregate results files only.

--figure writes figures/A4_test_macro_f1.png: test macro F1 at the participant level (task all,
style all, all 80 test participants) for System A, System B, the audio model and System C, with
manual, Whisper and CrisperWhisper transcripts side by side; binary and 3-class panels. System B
and System C bars show the mean over seeds 42 to 46 with the seed standard deviation as error
bars. Reads only results/A4_test_*.csv (not the _nooth files).

Usage (from the repo root):
    python src/report_figures.py --figure
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from matplotlib.figure import Figure
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
FIGURE_PATH = ROOT / "figures" / "A4_test_macro_f1.png"
SYSTEMS = {"system_a": "System A", "system_b": "System B", "audio": "Audio model", "system_c": "System C"}
TEXTS = {"manual": "Manual", "whisper": "Whisper", "crisperwhisper": "CrisperWhisper"}
LABEL_SETS = {"binary": "Binary (HC vs MCI/Dementia)", "3class": "3-class (HC, MCI, Dementia)"}
# Categorical slots 1-3 of the reference palette (validated together); neutral grey for audio.
COLORS = {"manual": "#257de0", "whisper": "#f47230", "crisperwhisper": "#00b894", "audio": "#8a8a8a"}
TEXT_INK, MUTED_INK, GRID = "#191919", "#666666", "#e5e5e5"


def load_scores() -> pd.DataFrame:
    """macro F1 and its seed SD (B and C) per system, transcript and label set; task all, style all."""
    rows = []
    for system in SYSTEMS:
        texts = ["manual"] if system == "audio" else list(TEXTS)
        for text in texts:
            path = RESULTS_DIR / f"A4_test_{system}_{text}.csv"
            table = pd.read_csv(path)
            table = table[(table["task"] == "all") & (table["style"] == "all")]
            for label_set in LABEL_SETS:
                row = table[table["label_set"] == label_set]
                assert len(row) == 1, f"{path.name}: expected one {label_set} all/all row"
                row = row.iloc[0]
                assert row["n_participants"] == 80, f"{path.name}: expected 80 test participants"
                sd = row.get("macro_f1_seed_std")
                rows.append({"system": system, "text": "audio" if system == "audio" else text,
                             "label_set": label_set, "macro_f1": float(row["macro_f1"]),
                             "seed_sd": float(sd) if sd is not None and pd.notna(sd) else None})
    return pd.DataFrame(rows)


def macro_f1_png(scores: pd.DataFrame, path: Path) -> None:
    fig = Figure(figsize=(11.5, 4.6), layout="constrained")
    axes = fig.subplots(1, 2, sharey=True)
    width, gap = 0.26, 0.02
    for ax, (label_set, title) in zip(axes, LABEL_SETS.items()):
        part = scores[scores["label_set"] == label_set]
        for i, system in enumerate(SYSTEMS):
            bars = part[part["system"] == system]
            offsets = [0.0] if len(bars) == 1 else [(k - 1) * (width + gap) for k in range(len(bars))]
            for offset, row in zip(offsets, bars.itertuples()):
                x = i + offset
                ax.bar(x, row.macro_f1, width=width, color=COLORS[row.text], zorder=2)
                top = row.macro_f1
                if pd.notna(row.seed_sd):
                    ax.errorbar(x, row.macro_f1, yerr=row.seed_sd, color=TEXT_INK, linewidth=1, capsize=3,
                                zorder=3)
                    top += row.seed_sd
                ax.text(x, top + 0.012, f"{row.macro_f1:.3f}", ha="center", va="bottom", fontsize=8,
                        color=TEXT_INK)
        ax.set_xticks(range(len(SYSTEMS)), SYSTEMS.values(), fontsize=10, color=TEXT_INK)
        ax.set_title(title, fontsize=11, color=TEXT_INK)
        ax.set_ylim(0, 1)
        ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
        ax.tick_params(axis="y", labelsize=9, colors=MUTED_INK)
        ax.tick_params(axis="x", length=0)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.spines["left"].set_color(MUTED_INK)
        ax.spines["bottom"].set_color(MUTED_INK)
    axes[0].set_ylabel("Macro F1 (test, all tasks)", fontsize=10, color=MUTED_INK)
    handles = [Patch(color=COLORS[t], label=name) for t, name in TEXTS.items()]
    handles.append(Patch(color=COLORS["audio"], label="Audio only (no transcript)"))
    fig.legend(handles=handles, loc="outside lower center", ncol=4, frameon=False, fontsize=9.5)
    fig.suptitle("Test macro F1 by system and transcript (80 participants; B and C: mean ± SD over 5 seeds)",
                 fontsize=11, color=TEXT_INK)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--figure", action="store_true", help="write figures/A4_test_macro_f1.png")
    args = parser.parse_args()
    if not args.figure:
        parser.error("nothing to do; pass --figure")
    scores = load_scores()
    macro_f1_png(scores, FIGURE_PATH)
    print(scores.round(3).to_string(index=False))
    print(f"\nSaved {FIGURE_PATH.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()
