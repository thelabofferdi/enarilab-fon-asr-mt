# Licensing and attribution notes

This repository contains **code and aggregate evaluation results only**. It does not redistribute FFR or JML corpora, audio recordings, or model weights.

## Code

The code in this repository is released under the Apache License 2.0 (see `LICENSE`).

## FFR Daily Dialogues

- Source: `bonaventuredossou/ffr-v1`, `FFR-Dataset/FFR_Daily_Dialogues/Fon_French_Parallel_Data.txt`.
- The FFR corpus license is being clarified before any commercial release. Do not assume commercial reuse rights.
- `prepare_ffr.py` downloads the public source at runtime and rebuilds the deterministic 9,634/300/200 split. The corpus text is not stored in this repository.
- Cite the original FFR authors when using the corpus.

## NLLB-200

- Model: `facebook/nllb-200-distilled-600M`.
- License: CC-BY-NC-4.0 (non-commercial).
- Used only as a benchmark/teacher in this work; it is not a commercial release.

## MADLAD-400

- Model: `google/madlad400-3b-mt`.
- License: Apache 2.0.
- The repository includes LoRA/QLoRA training code for MADLAD-400 3B; model weights are not included.

## FastConformer / NVIDIA NeMo

- The Fon ASR model was trained with NVIDIA NeMo/FastConformer tooling.
- The ONNX exports and model weights are not included in this repository. Check NVIDIA NeMo and model-specific licenses before redistribution or commercial use.

## MMS-TTS

- `facebook/mms-tts-fon` was used only to synthesize evaluation audio for the voice→French chain.
- Synthetic audio is not redistributed. Check the MMS model license before commercial use.

## JML corpus

- The ASR model was trained and evaluated on JML Fon speech. The corpus and audio are not redistributed by this repository; obtain them from their original providers and follow their terms.

## Contact

EnariLab — contact@enarilab.xyz — https://enarilab.xyz
