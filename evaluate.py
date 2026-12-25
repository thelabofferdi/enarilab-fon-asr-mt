"""Evaluate ASR and MT predictions with bootstrap confidence intervals.

Supported inputs:
  * CSV with reference/hypothesis columns (default: reference, hypothesis)
  * JSON with {"references": [...], "hypotheses": [...]}

Metrics:
  * ASR: WER, CER (jiwer)
  * MT: chrF++, chrF++ without tones, BLEU (sacrebleu)

Example:
    python evaluate.py --input predictions.csv --task asr \
        --ref-col reference --hyp-col hypothesis --bootstrap 1000

    python evaluate.py --input predictions.csv --task mt \
        --ref-col fr_reference --hyp-col fr_par_la_chaine --bootstrap 1000
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import unicodedata
from pathlib import Path

import jiwer
import sacrebleu


def nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text or "")


def sans_tons(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", nfc(text))
    return unicodedata.normalize("NFC", "".join(c for c in decomposed if not unicodedata.combining(c)))


def load_predictions(
    path: Path,
    ref_col: str,
    hyp_col: str,
    filter_col: str | None = None,
    filter_value: str | None = None,
) -> tuple[list[str], list[str]]:
    if path.suffix.lower() == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        refs = data.get("references") or data.get("refs")
        hyps = data.get("hypotheses") or data.get("hyps")
        if not isinstance(refs, list) or not isinstance(hyps, list):
            raise ValueError("JSON input must contain 'references' and 'hypotheses' lists")
        if len(refs) != len(hyps):
            raise ValueError("references and hypotheses must have the same length")
        return [nfc(str(x)) for x in refs], [nfc(str(x)) for x in hyps]

    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError("CSV input is empty")
    if ref_col not in rows[0] or hyp_col not in rows[0]:
        raise ValueError(f"CSV must contain columns {ref_col!r} and {hyp_col!r}; found {list(rows[0])}")
    if filter_col and filter_value is not None:
        if filter_col not in rows[0]:
            raise ValueError(f"CSV must contain filter column {filter_col!r}; found {list(rows[0])}")
        rows = [row for row in rows if row[filter_col] == filter_value]
        if not rows:
            raise ValueError(f"no rows matched {filter_col}={filter_value!r}")
    refs = [nfc(row[ref_col]) for row in rows]
    hyps = [nfc(row[hyp_col]) for row in rows]
    return refs, hyps


def asr_metrics(refs: list[str], hyps: list[str]) -> dict[str, float]:
    return {
        "wer": round(100.0 * jiwer.wer(refs, hyps), 2),
        "cer": round(100.0 * jiwer.cer(refs, hyps), 2),
    }


def mt_metrics(refs: list[str], hyps: list[str]) -> dict[str, float]:
    return {
        "chrf++": round(sacrebleu.corpus_chrf(hyps, [refs], word_order=2).score, 2),
        "chrf++_sans_tons": round(
            sacrebleu.corpus_chrf(
                [sans_tons(h) for h in hyps],
                [[sans_tons(r) for r in refs]],
                word_order=2,
            ).score,
            2,
        ),
        "bleu": round(sacrebleu.corpus_bleu(hyps, [refs]).score, 2),
    }


def bootstrap_ci(
    refs: list[str],
    hyps: list[str],
    metric_fn,
    samples: int,
    seed: int,
) -> dict[str, list[float]]:
    rng = random.Random(seed)
    n = len(refs)
    values: dict[str, list[float]] = {}
    for _ in range(samples):
        indices = [rng.randrange(n) for _ in range(n)]
        r = [refs[i] for i in indices]
        h = [hyps[i] for i in indices]
        for key, value in metric_fn(r, h).items():
            values.setdefault(key, []).append(value)

    ci = {}
    for key, vals in values.items():
        vals.sort()
        lo = vals[int(0.025 * (len(vals) - 1))]
        hi = vals[int(0.975 * (len(vals) - 1))]
        ci[key] = [round(lo, 2), round(hi, 2)]
    return ci


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", required=True, help="CSV or JSON predictions file")
    ap.add_argument("--task", choices=["asr", "mt"], required=True)
    ap.add_argument("--ref-col", default="reference")
    ap.add_argument("--hyp-col", default="hypothesis")
    ap.add_argument("--bootstrap", type=int, default=1000, help="number of bootstrap resamples (0 to disable)")
    ap.add_argument("--seed", type=int, default=20261224)
    ap.add_argument("--strip-tones", action="store_true", help="remove combining diacritics before scoring")
    ap.add_argument("--filter-col", default=None, help="optional CSV column to filter rows (e.g. direction)")
    ap.add_argument("--filter-value", default=None, help="value to keep in --filter-col")
    ap.add_argument("--output", default=None, help="optional JSON output path")
    args = ap.parse_args()

    refs, hyps = load_predictions(
        Path(args.input), args.ref_col, args.hyp_col, args.filter_col, args.filter_value
    )
    if args.strip_tones:
        refs = [sans_tons(r) for r in refs]
        hyps = [sans_tons(h) for h in hyps]
    metric_fn = asr_metrics if args.task == "asr" else mt_metrics
    point = metric_fn(refs, hyps)
    result = {
        "task": args.task,
        "n": len(refs),
        "metrics": point,
        "bootstrap_samples": args.bootstrap,
        "seed": args.seed,
    }
    if args.bootstrap > 0:
        result["ci95"] = bootstrap_ci(refs, hyps, metric_fn, args.bootstrap, args.seed)

    print(json.dumps(result, indent=2, ensure_ascii=False))
    if args.output:
        Path(args.output).write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
