# EnariLab — Fon speech recognition and Fon↔French translation

EnariLab is building open speech and translation infrastructure for **Fon** (Fɔngbe), a low-resource language spoken in Benin and Togo. This repository contains training code, data preparation, evaluation scripts, a model card, and aggregate evaluation results. It does **not** redistribute corpora or audio. The FastConformer ASR weights are published separately on Hugging Face: [thelabofferdi/enari-fon-fastconformer-v1](https://huggingface.co/thelabofferdi/enari-fon-fastconformer-v1).

## Repository contents

- `prepare_ffr.py` — downloads the public FFR Daily Dialogues source and rebuilds the deterministic 9,634 / 300 / 200 split.
- `train.py` — LoRA fine-tuning of `google/madlad400-3b-mt` (bf16/fp16).
- `train_qlora.py` — 4-bit QLoRA variant that runs on a 16 GB T4.
- `train_qlora_v2.py` — improved 4-bit QLoRA recipe (rank 64, `lm_head` adaptation, resume support) used for the QLoRA v2 results.
- `evaluate.py` — WER/CER/chrF++/BLEU with bootstrap confidence intervals.
- `results/` — aggregate JSON results; see [`results/README.md`](results/README.md).
- `MODEL_CARD.md` — intended use, limitations, and ethical considerations.
- `CITATION.cff` — citation metadata.
- `NOTICE.md` — licensing and attribution notes.
- `requirements.txt` — tested dependency versions.

## Results

### Speech recognition (Fon)

FastConformer model evaluated on 457 held-out human utterances:

| Model | WER | CER | RTF | Size |
|---|---:|---:|---:|---:|
| PyTorch | 16.80% | — | — | — |
| ONNX FP32 | 15.49% [14.48–16.57] | 5.43% | 0.015 | — |
| ONNX INT8 | **15.83%** [14.74–16.89] | 5.44% | 0.018 | 137.6 MB |

The `wer_*_run3` fields in `results/asr_int8.json` come from a separate run/checkpoint and are not the primary numbers above.

Model weights: [thelabofferdi/enari-fon-fastconformer-v1](https://huggingface.co/thelabofferdi/enari-fon-fastconformer-v1) (CC-BY-4.0; base NVIDIA `stt_en_fastconformer_ctc_large` CC-BY-4.0, training data JML-fon-speech-v1 CC-BY-4.0).

### Machine translation (Fon↔French)

Test set: 200 held-out FFR Fon–French pairs. chrF++ / BLEU:

| Model | fr→fon | fon→fr |
|---|---:|---:|
| NLLB-200 600M zero-shot | 19.84 / 3.21 | 30.37 / 15.57 |
| NLLB-200 600M fine-tuned | **28.23 / 12.25** | **36.19 / 20.02** |
| MADLAD-400 3B full fine-tune (52,428 raw pairs) | 20.45 / 7.65 | 31.12 / 16.07 |
| MADLAD-400 3B QLoRA v2 (9,634 clean pairs) | 21.37 / 8.83 | 29.19 / 13.28 |

The MADLAD full fine-tune row is a separate baseline on 52,428 raw pairs. The QLoRA v2 row is the 9,634-pair recipe in `train_qlora_v2.py` (4-bit nf4, LoRA r=64, `lm_head` adaptation, 3 epochs). QLoRA v2 beats the full fine-tune on fr→fon (+0.92 chrF++ / +1.18 BLEU) but is slightly below it on average (25.28 vs 25.79 chrF++) and below NLLB-200 fine-tuned. It is not a commercial release while the FFR license is being clarified. The zero-shot MADLAD baseline is not included in the results JSON.

NLLB-200 is CC-BY-NC-4.0 and is used only as a benchmark/teacher, not as a commercial release. MADLAD-400 is Apache 2.0. The FFR corpus license is being clarified before any commercial release; we do not redistribute the corpus or audio.

### Voice → French chain

On 60 FFR phrases with synthetic MMS-TTS Fon audio, our FastConformer ONNX INT8 ASR and fine-tuned NLLB-200:

- ASR WER on synthetic audio: 45.01% (without tones) / 72.36% (with tones); CER 15.65% (without tones).
- Translation of reference text: chrF++ 37.42 / BLEU 19.88.
- Full voice→French chain: **chrF++ 26.08 / BLEU 7.66**.

The synthetic TTS audio is out of domain; human ASR WER remains 15.83%.

## Quick start

```bash
python -m pip install -r requirements.txt
python prepare_ffr.py --data-dir ./data
```

`prepare_ffr.py` downloads the public FFR dialogues file, normalizes the Fon side, applies the documented filters, deduplicates, and writes `train.csv` (9,634 pairs), `dev.csv` (300 pairs), and `test.csv` (200 pairs). The split is deterministic: test uses random seed 1, dev uses random seed 2.

## Training

`train.py` fine-tunes `google/madlad400-3b-mt` with LoRA on the clean 9,634-pair FFR split. It loads MADLAD correctly (`tie_word_embeddings=False` after loading), evaluates on dev/test, and saves the best adapter.

```bash
python train.py \
  --data-dir ./data \
  --output-dir ./out \
  --batch-size 8 \
  --grad-accum 4 \
  --lr 1e-4 \
  --epochs 3 \
  --max-len 64 \
  --bf16
```

`train.py` requires a CUDA GPU with bf16 support (L4/A10G/A100/H100). On a 24 GB GPU, use gradient checkpointing (enabled by default).

`train_qlora.py` is the 4-bit QLoRA variant. It loads MADLAD-400 3B in 4-bit (bitsandbytes) and runs on a free Colab T4 (16 GB) with gradient checkpointing:

```bash
python train_qlora.py \
  --data-dir ./data \
  --output-dir ./out_qlora \
  --batch-size 8 \
  --grad-accum 4 \
  --lr 1e-4 \
  --epochs 3 \
  --max-len 64
```

`train_qlora_v2.py` is the improved QLoRA recipe used for the QLoRA v2 row: LoRA rank 64, alpha 128, target modules `q/k/v/o/wi_0/wi_1/wo` plus `lm_head`, 3 epochs, save every 200 steps, with resume support:

```bash
python train_qlora_v2.py \
  --data-dir ./data \
  --output-dir ./out_qlora_v2 \
  --batch-size 8 \
  --grad-accum 4 \
  --lr 1e-4 \
  --epochs 3 \
  --save-steps 200
```

All training scripts can also rebuild the split automatically if the CSV files are missing. They do not redistribute the corpus.

## Evaluation

`evaluate.py` accepts a CSV with reference/hypothesis columns or a JSON file with `references` and `hypotheses` lists. It reports WER/CER for ASR and chrF++/chrF++ without tones/BLEU for MT, with optional bootstrap 95% confidence intervals.

```bash
# ASR with tones
python evaluate.py --input predictions.csv --task asr \
  --ref-col reference --hyp-col hypothesis --bootstrap 1000

# ASR without tones
python evaluate.py --input predictions.csv --task asr \
  --ref-col reference --hyp-col hypothesis --strip-tones --bootstrap 1000

# MT
python evaluate.py --input predictions.csv --task mt \
  --ref-col fr_reference --hyp-col fr_par_la_chaine --bootstrap 1000
```

## Data and licensing

See [`NOTICE.md`](NOTICE.md) for full attribution and licensing notes. In short:

- Code: Apache 2.0.
- FFR Daily Dialogues: public source; license being clarified; no corpus text redistributed.
- NLLB-200: CC-BY-NC-4.0, benchmark/teacher use only.
- MADLAD-400: Apache 2.0.
- FastConformer ASR weights: CC-BY-4.0, published at https://huggingface.co/thelabofferdi/enari-fon-fastconformer-v1; base NVIDIA `stt_en_fastconformer_ctc_large` CC-BY-4.0, training data JML-fon-speech-v1 CC-BY-4.0.
- JML corpus and MMS-TTS audio: not redistributed; JML-fon-speech-v1 is CC-BY-4.0, MMS-TTS is CC-BY-NC-4.0.

## Links

- EnariLab: https://enarilab.xyz
- Demo: https://demo.enarilab.xyz
- Hugging Face model: https://huggingface.co/thelabofferdi/enari-fon-fastconformer-v1
- GitHub: https://github.com/thelabofferdi
- Contact: contact@enarilab.xyz
