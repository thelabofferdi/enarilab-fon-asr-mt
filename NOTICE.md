# Licensing and attribution notes

This repository contains **code and aggregate evaluation results only**. It does not redistribute FFR or JML corpora or audio recordings. The FastConformer ASR weights are published separately on Hugging Face under CC-BY-4.0: https://huggingface.co/thelabofferdi/enari-fon-fastconformer-v1.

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
- The repository includes LoRA/QLoRA training code for MADLAD-400 3B (`train.py`, `train_qlora.py`, `train_qlora_v2.py`); model weights are not included.
- QLoRA v2 aggregate results are in `results/madlad_qlora_v2.json`. The FFR training data license is being clarified; do not assume commercial reuse rights for FFR-trained models.

## FastConformer / NVIDIA NeMo

- The Fon ASR model was trained with NVIDIA NeMo/FastConformer tooling.
- Base model: `nvidia/stt_en_fastconformer_ctc_large`, NVIDIA, CC-BY-4.0.
- Training data: `JaimeMaLangue/JML-fon-speech-v1`, J'aime Ma Langue (Benin), CC-BY-4.0 (per the dataset card; attribution required).
- The ONNX exports and model weights are published at https://huggingface.co/thelabofferdi/enari-fon-fastconformer-v1 under CC-BY-4.0. Attribution to EnariLab, NVIDIA and J'aime Ma Langue is required.

## MMS-TTS

- `facebook/mms-tts-fon` was used only to synthesize evaluation audio for the voice→French chain.
- Synthetic audio is not redistributed. Check the MMS model license before commercial use.

## JML corpus

- The ASR model was trained and evaluated on JML Fon speech (`JaimeMaLangue/JML-fon-speech-v1`). The corpus and audio are not redistributed by this repository; obtain them from their original providers and follow their terms.
- The JML dataset card lists the corpus under CC-BY-4.0: use, sharing and adaptation, including commercial use, are permitted with attribution to J'aime Ma Langue. Cite Laleye et al. (2026), arXiv:2612.00019.

## Contact

EnariLab — contact@enarilab.xyz — https://enarilab.xyz
