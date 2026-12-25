# Results files

All numbers are aggregate scores. This repository does not redistribute the FFR corpus or audio. The FastConformer ASR weights are published separately on Hugging Face: [thelabofferdi/enari-fon-fastconformer-v1](https://huggingface.co/thelabofferdi/enari-fon-fastconformer-v1).

## `asr_int8.json`

FastConformer Fon ASR evaluated on the 457-utterance held-out human test set.

- Primary results: ONNX FP32 WER 15.49% [14.48–16.57], CER 5.43%; ONNX INT8 WER 15.83% [14.74–16.89], CER 5.44%, RTF 0.018, size 137.6 MB; PyTorch WER 16.80%.
- `perte_int8_moins_fp32` is the INT8-minus-FP32 WER difference with its 95% confidence interval.
- `wer_pytorch_run3`, `wer_onnx_fp32_run3`, and `wer_onnx_int8_run3` come from a separate run/checkpoint and are kept for traceability; they are not the primary numbers in the README.

## `nllb_ffr.json`

NLLB-200 distilled 600M on the FFR Fon–French split (9,634 train / 300 dev / 200 test pairs).

- `base` contains zero-shot dev/test scores.
- `fine_tune.epochs` contains dev scores per epoch; `fine_tune.meilleure_epoch` is the selected epoch (3).
- `fine_tune.test` contains the final test scores: fr→fon chrF++ 28.23 / BLEU 12.25; fon→fr chrF++ 36.19 / BLEU 20.02.
- `test60_fon_fr` is the first 60 test pairs, used as the text-translation reference for the voice chain.

NLLB-200 is CC-BY-NC-4.0 and is used only as a benchmark/teacher, not as a commercial release.

## `madlad_ffr.json`

MADLAD-400 3B full fine-tune on 52,428 raw pairs (a separate baseline, not the 9,634-pair LoRA/QLoRA recipe in `train.py` and `train_qlora.py`).

- `epochs` contains dev scores per epoch; `meilleure_epoch` is epoch 2.
- Test scores: fr→fon chrF++ 20.45 / BLEU 7.65; fon→fr chrF++ 31.12 / BLEU 16.07.
- The zero-shot MADLAD baseline is not included in this JSON.

MADLAD-400 is Apache 2.0.

## `madlad_qlora_v2.json`

MADLAD-400 3B QLoRA v2 on the 9,634-pair clean FFR split (4-bit nf4, LoRA r=64, alpha 128, target modules `q/k/v/o/wi_0/wi_1/wo` + `lm_head`, 3 epochs, batch 8 × grad-accum 4, lr 1e-4).

- `epochs` contains dev scores per epoch; `meilleure_epoch` is epoch 3.
- Dev epoch 3: fr→fon chrF++ 19.92 / BLEU 7.31; fon→fr chrF++ 27.91 / BLEU 10.67; average 23.91.
- Test scores: fr→fon chrF++ 21.37 / BLEU 8.83; fon→fr chrF++ 29.19 / BLEU 13.28; `test60_fon_fr` chrF++ 28.88 / BLEU 10.76.
- QLoRA v2 beats the MADLAD full fine-tune on fr→fon but is slightly below it on average (25.28 vs 25.79 chrF++) and below NLLB-200 fine-tuned. It is not a commercial release while the FFR license is being clarified.

MADLAD-400 is Apache 2.0.

## `voice_chain.json`

End-to-end voice→French evaluation on 60 FFR phrases with synthetic MMS-TTS Fon audio.

- ASR on synthetic audio: WER 45.01% without tones / 72.36% with tones; CER 15.65% without tones.
- Translation of reference Fon text: chrF++ 37.42 / BLEU 19.88.
- Full voice→French chain: chrF++ 26.08 / BLEU 7.66.
- `chrf_loss_due_to_asr` is the chrF++ drop from reference-text translation to the full chain.

The synthetic TTS audio is out of domain for the ASR model; human ASR WER is reported in `asr_int8.json`.

## Metrics and confidence intervals

- WER and CER are computed with `jiwer`.
- chrF++ and BLEU are computed with `sacrebleu`; `chrf++_sans_tons` removes combining diacritics before scoring.
- `evaluate.py` computes point estimates and bootstrap 95% confidence intervals (default 1,000 resamples, seed 20261224) for ASR or MT predictions.
- The ASR confidence intervals in `asr_int8.json` were computed with bootstrap resampling. The MT JSON files contain point estimates only; use `evaluate.py` on saved predictions to compute MT intervals.

## Data and licensing

- FFR Daily Dialogues: public source by Bonaventure Dossou; the license is being clarified before any commercial release. `prepare_ffr.py` downloads the source at runtime and rebuilds the 9,634/300/200 split; no corpus text is stored here.
- NLLB-200: CC-BY-NC-4.0, benchmark/teacher use only.
- MADLAD-400: Apache 2.0.
- FastConformer ASR weights: CC-BY-4.0, published at https://huggingface.co/thelabofferdi/enari-fon-fastconformer-v1; base NVIDIA `stt_en_fastconformer_ctc_large` CC-BY-4.0, training data JML-fon-speech-v1 CC-BY-4.0.
- Code in this repository: Apache 2.0 (see `LICENSE`).
