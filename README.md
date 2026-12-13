# Detecting cognitive impairment from speech on PROCESS-2

This project compares text, audio and fused models for detecting mild cognitive impairment (MCI) and dementia from three short speech tasks in the PROCESS-2 corpus:
- semantic fluency (SFT)
- phonemic fluency (PFT)
- Cookie Theft picture description (CTD)

Three systems are compared:
- **System A:** TF-IDF on cleaned transcripts plus hand-made speech features, with logistic regression.
- **System B:** a fine-tuned DistilBERT.
- **System C:** a fixed 0.5 / 0.5 fusion of System B with a WavLM audio model.

Each system is run on manual transcripts and on automatic transcripts from Whisper large-v3 and CrisperWhisper 2.0. Models are chosen by participant-level cross-validation on the 320 training participants. The official test split of 80 participants is scored once. The project also includes:
- leakage checks on transcription artefacts
- a sensitivity analysis without participants who had a helper (another speaker in any of their manual transcripts)
- confidence-based referral
- error analysis
- an efficiency table
- a final audit that recomputes every reported number

## Research questions

- RQ1 (systems): How do a feature-based baseline (System A), a fine-tuned text Transformer (System B) and a combined text plus audio system (System C) compare, for impaired vs healthy and for the three classes?
- RQ2 (speech-to-text loss): How much performance is lost when manual transcripts are replaced by Whisper, which clinical markers are lost (fillers, repetitions, pauses, word groups and switches), and does a verbatim speech-to-text model recover them?
- RQ3 (referral): Can model confidence identify cases to refer to a clinician, and what is the trade-off between accuracy on the kept cases and the share referred?

## Data access

PROCESS-2 (`CognoSpeak/PROCESS-2`) is a gated dataset on Hugging Face. To get access, you request it and accept the PROCESS-2 Data Use Agreement. In short, the agreement allows only non-commercial scientific research, teaching and publication. It forbids:
- any attempt to identify participants
- redistributing or publicly hosting the data, or any part of it
- putting identifiable speech excerpts in publications

Data must be stored securely and deleted when the project ends or access is revoked. Publications must cite the dataset paper.

**This repository contains no data and no per-participant outputs.** Audio, transcripts, `cache/` (ingest table, ASR output, features, embeddings, per-participant probabilities) and `runs/` are git-ignored. `results/` and `figures/` hold aggregate numbers only, with no participant IDs, transcript text or audio.

## Environments

| Environment | Used for | Requirements |
|---|---|---|
| `ml_env_2` (Python 3.11) | everything except speech-to-text | `requirements.txt` (PyTorch 2.15 + CUDA 13.2, transformers, scikit-learn, spaCy with `en_core_web_sm` and `en_core_web_md`, pandas, W&B, Azure) |
| `whisper_env` (Python 3.11) | `src/transcribe.py` | `requirements_asr.txt` (faster-whisper, CTranslate2, crisperwhisper, PyTorch 2.15 + CUDA 13.2) |

You need a CUDA GPU for speech-to-text, WavLM and System B. The results here were produced on an NVIDIA GeForce RTX 4060 Ti (8 GB), with an AMD Ryzen 7 5700X3D and 32 GB RAM, on Windows 11.

## `.env` keys

Copy `.env.example` to `.env` and fill in:

| Key | Needed for |
|---|---|
| `HF_TOKEN` | downloading PROCESS-2 and the models (required) |
| `WANDB_API_KEY`, `WANDB_PROJECT`, `WANDB_ENTITY` | Weights & Biases logging (optional: pass `--no-wandb`) |
| `AZURE_STORAGE_CONNECTION_STRING`, `AZURE_CONTAINER_NAME` | backup of derived outputs with `src/backup_azure.py` (optional) |

## How to run

`run_pipeline.py` runs every stage in order. It is run from the repository root, in `ml_env_2`, and starts `whisper_env` itself for speech-to-text.

```
python run_pipeline.py --list                       # stages, their commands and outputs
python run_pipeline.py --dry-run                    # what would run and what would be skipped
python run_pipeline.py                              # full pipeline (download not included)
python run_pipeline.py --download                   # full pipeline, starting with the download
python run_pipeline.py --stages features            # one stage
python run_pipeline.py --stages ingest,folds        # several stages
python run_pipeline.py --stages features..system_a_cv --force --no-wandb   # a range, rerun anyway
```

How it behaves:
- **Skipping:** a command is skipped when all of its declared outputs exist, and a stage is skipped when all of its commands are.
- **`--force`:** reruns the selected stages even when their outputs exist. It is refused for the `test` stage.
- **Test stage:** an existing test results file is never rewritten. It is logged as "test split already used".
- **Split check:** before the first model stage, the train/test split is checked (320 / 80 participants, no overlap).
- **Failures:** the pipeline stops at the first failing command, with that command's exit code.
- **Logging:** every command's start, end, duration and exit code is logged to `runs/SpeechCI_Pipeline_<YYYYMMDD>_<HHMMSS>/log.txt`.

Each module can also be run on its own (see the usage notes at the top of each file in `src/`).

## Stages

| Stage | Module | Inputs | Outputs |
|---|---|---|---|
| download (optional) | `download_data.py` | `HF_TOKEN`, accepted DUA | `data/raw/` |
| ingest | `ingest.py` | `data/raw/` | `cache/ingest.csv` |
| folds | `folds.py` | `cache/ingest.csv` | `cache/folds.csv` |
| transcribe | `transcribe.py` (whisper_env) | audio | `cache/asr/whisper_large_v3/`, `cache/asr/crisperwhisper2_turbo/` |
| wer | `wer.py` | manual and ASR transcripts | `results/A2_wer.csv` |
| features | `features.py` (manual, whisper, crisperwhisper) | transcripts | `cache/features_<text>.csv` |
| pauses | `pauses.py` | Whisper word timings | `cache/pauses.csv` |
| wavlm | `audio_embed.py` | audio | `cache/audio/wavlm_base_plus.csv` |
| leakage | `leakage_check.py` | features, folds | `results/A2_leakage_check.csv`, `results/A3_leakage_style_<text>.csv` |
| system_a_cv | `system_a.py` | features, pauses, folds | `results/A2_system_a_*.csv`, `results/A3_system_a_*.csv` |
| system_b_grid | `system_b.py` | manual transcripts, folds | `results/A3_system_b_grid_manual.csv` |
| system_b_final | `system_b.py --final` | chosen settings, transcripts | `results/A3_system_b_cv_<text>.csv` |
| system_c_cv | `system_c.py` | WavLM embeddings, System B out-of-fold | `results/A3_system_c_cv_<text>.csv`, `results/A3_system_c_audio_*.csv` |
| helper_check | `system_a/b/c.py --exclude-other-speaker` | as above | `results/A3_*_nooth.csv` |
| marker_survival | `marker_survival.py` | features, pauses, WER | `results/A3_marker_survival.csv`, `results/A3_asr_insertions.csv`, `figures/A3_marker_auc.png` |
| test | `system_a/b/c.py --test` (3 transcripts, with and without helper exclusion) | settings chosen by cross-validation | `results/A4_test_*.csv`, `cache/test_probs/` |
| referral | `referral.py` | out-of-fold and test probabilities | `results/A4_referral_*.csv`, `figures/` |
| error_analysis | `error_analysis.py` | test probabilities, referral thresholds | `results/A4_error_summary.csv`, `results/A4_sft_b_compare.csv` |
| efficiency | `efficiency.py` | 10 training recordings | `results/A4_efficiency.csv`, `figures/A4_efficiency.png` |
| audit | `audit.py` | everything above | `results/A4_audit.csv` |

The cohort profile (`results/A1_profile_*.csv`, `figures/A1_*.png`) comes from `notebooks/A1_exploration.ipynb`.

## Leakage safeguards

- **Participant-level split:**
  - The official split (320 training / 80 test participants) is checked before every model stage and in every test run.
  - All three recordings of a participant stay in the same split and the same fold.
- **Style-stratified folds:** cross-validation folds are stratified by diagnosis and transcript style (labelled or unlabelled transcripts). The transcription format is linked to diagnosis, so this keeps it balanced across folds.
- **Cleaned text:**
  - Models read only the participant's speech.
  - Speaker labels, interviewer turns and every bracketed annotation (pauses, laughs, unclear markers) are removed.
  - Format markers are used only in leakage checks (`results/A2_leakage_check.csv`), never as features.
- **Test used once:**
  - Settings are chosen by cross-validation on the training split only.
  - The test split is scored once per system and condition, and the modules refuse to overwrite an existing test results file.
  - Referral thresholds come from training out-of-fold confidence.
- **Audit:** `src/audit.py` recomputes the data counts, folds, cross-validation scores, test scores, referral and error tables from the saved probabilities. It also scans the code for any use of the test split (317 of 317 checks pass, `results/A4_audit.csv`).

## Results (official test split)

Participant level, all three tasks combined (mean of the task probabilities):
- System B and System C are the mean ± SD over seeds 42–46.
- The audio model does not use transcripts, so it has one row per table.
- Copied from `results/A4_test_*.csv`, rows `task = all`, `style = all`.

**All 80 test participants**

| System | Transcript | Binary macro F1 | Binary AUC | 3-class macro F1 | 3-class AUC |
|---|---|---|---|---|---|
| System A (TF-IDF + features, LR) | manual | 0.700 | 0.789 | 0.385 | 0.663 |
| System A (TF-IDF + features, LR) | Whisper | 0.650 | 0.758 | 0.502 | 0.684 |
| System A (TF-IDF + features, LR) | CrisperWhisper | 0.675 | 0.782 | 0.428 | 0.678 |
| System B (DistilBERT) | manual | 0.702 ± 0.018 | 0.814 ± 0.027 | 0.543 ± 0.056 | 0.728 ± 0.009 |
| System B (DistilBERT) | Whisper | 0.712 ± 0.032 | 0.802 ± 0.027 | 0.527 ± 0.051 | 0.738 ± 0.024 |
| System B (DistilBERT) | CrisperWhisper | 0.722 ± 0.024 | 0.814 ± 0.022 | 0.513 ± 0.052 | 0.738 ± 0.013 |
| Audio model (WavLM + LR) | none (audio) | 0.695 | 0.822 | 0.587 | 0.742 |
| System C (0.5 B + 0.5 audio) | manual | 0.754 ± 0.017 | 0.867 ± 0.011 | 0.594 ± 0.011 | 0.772 ± 0.005 |
| System C (0.5 B + 0.5 audio) | Whisper | 0.765 ± 0.010 | 0.870 ± 0.008 | 0.587 ± 0.006 | 0.777 ± 0.008 |
| System C (0.5 B + 0.5 audio) | CrisperWhisper | 0.769 ± 0.007 | 0.873 ± 0.004 | 0.586 ± 0.022 | 0.781 ± 0.006 |

**68 test participants with no other speaker in any manual transcript** (models also trained without such participants)

| System | Transcript | Binary macro F1 | Binary AUC | 3-class macro F1 | 3-class AUC |
|---|---|---|---|---|---|
| System A (TF-IDF + features, LR) | manual | 0.656 | 0.739 | 0.378 | 0.623 |
| System A (TF-IDF + features, LR) | Whisper | 0.639 | 0.705 | 0.419 | 0.632 |
| System A (TF-IDF + features, LR) | CrisperWhisper | 0.719 | 0.773 | 0.372 | 0.711 |
| System B (DistilBERT) | manual | 0.673 ± 0.039 | 0.779 ± 0.021 | 0.439 ± 0.048 | 0.669 ± 0.040 |
| System B (DistilBERT) | Whisper | 0.673 ± 0.029 | 0.740 ± 0.019 | 0.467 ± 0.064 | 0.687 ± 0.019 |
| System B (DistilBERT) | CrisperWhisper | 0.672 ± 0.043 | 0.760 ± 0.023 | 0.434 ± 0.023 | 0.686 ± 0.035 |
| Audio model (WavLM + LR) | none (audio) | 0.720 | 0.811 | 0.511 | 0.761 |
| System C (0.5 B + 0.5 audio) | manual | 0.729 ± 0.018 | 0.826 ± 0.008 | 0.532 ± 0.042 | 0.761 ± 0.009 |
| System C (0.5 B + 0.5 audio) | Whisper | 0.727 ± 0.021 | 0.811 ± 0.005 | 0.534 ± 0.052 | 0.766 ± 0.006 |
| System C (0.5 B + 0.5 audio) | CrisperWhisper | 0.732 ± 0.018 | 0.819 ± 0.006 | 0.527 ± 0.006 | 0.763 ± 0.006 |

## Folder layout

```
run_pipeline.py        entry point: all stages in order
src/                   one module per stage, plus shared helpers (transcripts.py, evaluation.py)
notebooks/             A1 cohort exploration (aggregate output only)
results/               aggregate result tables (A1 profile, A2/A3 cross-validation, A4 test, referral, audit)
figures/               aggregate figures
data/raw/              PROCESS-2 download (git-ignored)
cache/                 per-recording and per-participant intermediate files (git-ignored)
runs/                  one folder per run: config, log, metrics, plots (git-ignored)
```

## Citation and licences

If you use this code with PROCESS-2, cite the dataset paper:

```bibtex
@article{pahar2026PROCESS2,
  title   = {{PROCESS}-2: A Benchmark Speech Corpus for Early Cognitive Impairment Detection},
  author  = {Pahar, Madhurananda and Illingworth, Caitlin H. and Mirheidari, Bahman and Elghazaly, Hend and
             Peters, Fritz and Young, Sophie and Leung, Wing-Zin and Kaur, Labhpreet and Blackburn, Daniel and
             Christensen, Heidi},
  journal = {arXiv preprint arXiv:2605.14888},
  year    = {2026}
}
```

Models used, with the licences stated by their providers:

| Model | Used as | Licence |
|---|---|---|
| Whisper large-v3 (`Systran/faster-whisper-large-v3`, faster-whisper 1.2.1) | speech-to-text | MIT (Hugging Face model page of Systran/faster-whisper-large-v3) |
| CrisperWhisper 2.0 turbo (Nyra Health, `crisperwhisper` package) | verbatim speech-to-text | weights under the Nyra Health Non-Commercial Research License: research and other non-commercial use only; inference code MIT |
| DistilBERT (`distilbert-base-uncased`) | System B | Apache-2.0 |
| WavLM Base Plus (`microsoft/wavlm-base-plus`) | audio embeddings | the model card points to the microsoft/UniSpeech licence (CC BY-SA 3.0) |

Because of the CrisperWhisper licence and the PROCESS-2 DUA, this project is for non-commercial research only.
