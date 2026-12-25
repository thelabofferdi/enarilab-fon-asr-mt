# EnariLab — Fon speech recognition and Fon↔French translation

EnariLab is building open speech and translation infrastructure for **Fon**, a low-resource language spoken in Benin and Togo. This repository contains the training code and aggregate evaluation results for our ASR and machine translation models.

## Results

### Speech recognition (Fon)

FastConformer model evaluated on our held-out Fon test set (457 utterances):

| Model | WER | CER | RTF | Size |
|---|---:|---:|---:|---:|
| PyTorch | 16.80% | 5.68% | — | — |
| ONNX FP32 | 15.49% [14.48–16.57] | 5.43% | 0.015 | — |
| ONNX INT8 | **15.83%** [14.74–16.89] | 5.44% | 0.018 | 137.6 MB |

### Machine translation (Fon↔French)

Test set: 200 held-out Fon–French pairs. chrF++ / BLEU:

| Model | fr→fon | fon→fr |
|---|---:|---:|
| NLLB-200 600M zero-shot | 19.84 / 3.21 | 30.37 / 15.57 |
| NLLB-200 600M fine-tuned | **28.23 / 12.25** | **36.19 / 20.02** |
| MADLAD-400 3B zero-shot | 9.82 / 0.55 | 8.08 / 0.88 |
| MADLAD-400 3B full fine-tune (52,428 raw pairs) | 20.45 / 7.65 | 31.12 / 16.07 |

NLLB-200 is CC-BY-NC-4.0 and is used only as a benchmark/teacher, not as a commercial release. MADLAD-400 is Apache 2.0. The FFR corpus license is being clarified before any commercial release; we do not redistribute the corpus or audio.

### Voice → French chain

On 60 FFR phrases with synthetic MMS-TTS Fon audio, our FastConformer ONNX INT8 ASR and fine-tuned NLLB-200:

- ASR WER on synthetic audio: 45.01% (without tones) / 72.36% (with tones); CER 15.65%.
- Translation of reference text: chrF++ 37.42 / BLEU 19.88.
- Full voice→French chain: **chrF++ 26.08 / BLEU 7.66**.

The synthetic TTS audio is out of domain; human ASR WER remains 15.83%.

## Training code

`train.py` fine-tunes `google/madlad400-3b-mt` with LoRA on the clean 9,634-pair FFR split. It reconstructs the split deterministically from the public FFR dialogues file, loads MADLAD correctly (`tie_word_embeddings=False` after loading), evaluates on dev/test, and saves the best adapter.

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

Both scripts download the FFR dialogues from the public `ffr-v1` repository and rebuild the 9,634/300/200 split; they do not redistribute the corpus.

## License

Code: Apache 2.0. Model weights and datasets remain subject to their own licenses. NLLB-200 is non-commercial (CC-BY-NC-4.0). FFR license is being clarified.

## Links

- EnariLab: https://enarilab.xyz
- GitHub: https://github.com/thelabofferdi
- Contact: contact@enarilab.xyz
