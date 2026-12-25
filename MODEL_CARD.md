# EnariLab Fon ASR and Fon↔French MT — Model Card

## Overview

EnariLab builds open speech and translation infrastructure for **Fon** (Fɔngbe), a low-resource language spoken in Benin and Togo. This repository documents two model families and the reproducible training/evaluation code behind them:

1. **Fon ASR** — a FastConformer speech recognition model exported to ONNX (FP32 and INT8).
2. **Fon↔French MT** — NLLB-200 distilled 600M fine-tuned on FFR Fon–French pairs, plus a MADLAD-400 3B LoRA/QLoRA training recipe.

Model weights are not stored in this repository. The repository contains training code, data preparation, evaluation scripts, and aggregate results.

## Intended use

- Research on low-resource African-language speech recognition and machine translation.
- Benchmarking Fon ASR and Fon↔French MT on held-out data.
- Prototyping a voice→French pipeline for Fon speakers, subject to the limitations below.

## Out-of-scope use

- Clinical, legal, immigration, or other high-stakes decisions without human review.
- Surveillance, speaker identification, or biometric use.
- Claims of general-purpose multilingual performance beyond Fon and the evaluated domains.
- Commercial redistribution of NLLB-200 (CC-BY-NC-4.0) or of FFR/JML data without clarified licensing.

## Models and training data

### Fon ASR

- Architecture: FastConformer, exported to ONNX FP32 and INT8.
- Training data: JML Fon speech corpus (not redistributed by this repository).
- Evaluation: 457 held-out human utterances.
- Primary results: ONNX INT8 WER **15.83%** [14.74–16.89], CER **5.44%**, RTF **0.018**; ONNX FP32 WER 15.49% [14.48–16.57], CER 5.43%; PyTorch WER 16.80%.
- Model size (ONNX INT8): 137.6 MB.

### Fon↔French MT

- NLLB-200 distilled 600M, fine-tuned on the FFR Daily Dialogues split (9,634 train / 300 dev / 200 test pairs).
- Test results: fr→fon chrF++ **28.23** / BLEU **12.25**; fon→fr chrF++ **36.19** / BLEU **20.02**.
- NLLB-200 is CC-BY-NC-4.0 and is used only as a benchmark/teacher, not as a commercial release.

### MADLAD-400 3B baseline

- Full fine-tune on 52,428 raw pairs (separate baseline, not the 9,634-pair LoRA/QLoRA recipe in `train.py` / `train_qlora.py`).
- Test results: fr→fon chrF++ 20.45 / BLEU 7.65; fon→fr chrF++ 31.12 / BLEU 16.07.
- MADLAD-400 is Apache 2.0.

### Voice→French chain

- 60 FFR phrases with synthetic MMS-TTS Fon audio, FastConformer ONNX INT8 ASR, and fine-tuned NLLB-200 MT.
- ASR on synthetic audio: WER 45.01% without tones / 72.36% with tones; CER 15.65% without tones.
- Full chain: chrF++ **26.08** / BLEU **7.66**.
- The synthetic audio is out of domain; human ASR WER remains 15.83%.

## Limitations

- **Small evaluation sets.** ASR is evaluated on 457 utterances and MT on 200 pairs. Confidence intervals are wide, especially for BLEU.
- **Domain shift.** The ASR model is trained on human JML speech; synthetic TTS audio degrades WER substantially. Performance on spontaneous speech, noisy environments, and other dialects is not established.
- **Tonal orthography.** Fon uses tone marks and several orthographic variants. Scores with and without tones differ; downstream users should choose a normalization policy explicitly.
- **Data licensing.** The FFR corpus license is being clarified. NLLB-200 is non-commercial. Do not assume the models or data are commercially usable without legal review.
- **No speaker diarization or code-switching handling.** The models operate on single-utterance speech/text and do not identify speakers or handle French–Fon code-switching explicitly.
- **Evaluation contamination risk.** Comparisons with other Fon systems are only meaningful on a common, uncontaminated test set.

## Ethical considerations

- Fon is a living language with many speakers and orthographic practices. Data collection and model deployment should involve speaker communities and respect consent and compensation.
- This repository does not redistribute FFR or JML corpora or audio. Only aggregate scores and code are published.
- Reported metrics are not a substitute for user-centered evaluation with Fon speakers.

## Citation

See `CITATION.cff`. If you use the FFR corpus, cite the original FFR authors; if you use NLLB-200 or MADLAD-400, cite their respective papers and follow their licenses.
