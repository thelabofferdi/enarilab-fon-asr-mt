"""Rebuild the deterministic FFR Fon-French split used by EnariLab.

The script downloads the public FFR Daily Dialogues file, normalizes the Fon
side, applies the documented filters, deduplicates, and writes:

    train.csv   9,634 pairs
    dev.csv       300 pairs
    test.csv      200 pairs

The split is deterministic: test uses random seed 1, dev uses random seed 2.
The corpus itself is not redistributed by this repository; the script only
downloads it from its public source at runtime.

Usage:
    python prepare_ffr.py --data-dir ./data
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import random
import re
import unicodedata
import urllib.request
from pathlib import Path

FFR_SOURCE = (
    "https://raw.githubusercontent.com/bonaventuredossou/ffr-v1/master/"
    "FFR-Dataset/FFR_Daily_Dialogues/Fon_French_Parallel_Data.txt"
)

CONFUSIONS = {
    "ε": "ɛ",
    "Ε": "Ɛ",
    "đ": "ɖ",
    "Đ": "Ɖ",
    "ð": "ɖ",
    "Ð": "Ɖ",
    "ɑ": "a",
    "\u00ad": "",
    "‘": "'",
    "’": "'",
    "–": "-",
}
BREVE, CARON = "̆", "̌"
OUTILS = set(
    "le la les un une des du de d l et est sont a ont je tu il elle on nous vous "
    "ils elles ne pas que qui dans pour avec sur au aux ce cette ces mon ma mes "
    "ton ta tes son sa ses notre votre leur y en se me te lui à été être avoir "
    "suis es sommes êtes très plus mais ou où donc car si".split()
)
RELIGIEUX = re.compile(
    r"\b(j[ée]hovah|dieu|j[ée]sus|christ|chr[ée]tien\w*|bible|pri[eè]re\w*|"
    r"seigneur|[ée]glise\w*|ap[ôo]tre\w*|proph[eè]te\w*|royaume|ange\w*|"
    r"satan|d[ée]mon\w*|sacrifice\w*|saint\w*|temple\w*)\b",
    re.I,
)


def normaliser_fon(texte: str) -> str:
    texte = unicodedata.normalize("NFD", texte)
    texte = texte.replace(BREVE, CARON)
    texte = unicodedata.normalize("NFC", texte)
    texte = unicodedata.normalize("NFD", texte)
    for a, b in CONFUSIONS.items():
        texte = texte.replace(unicodedata.normalize("NFD", a), b)
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", texte)).strip()


def mots_fr(texte: str) -> list[str]:
    return re.findall(r"[a-zàâçéèêëîïôûùüÿœ']+", texte.lower())


def download_source(data_dir: Path) -> Path:
    raw_path = data_dir / "ffr_dialogues.txt"
    if not raw_path.exists():
        req = urllib.request.Request(FFR_SOURCE, headers={"user-agent": "enarilab-ffr-prep"})
        with urllib.request.urlopen(req, timeout=120) as r:
            raw_path.write_bytes(r.read())
    return raw_path


def build_pairs(raw_path: Path) -> list[tuple[str, str]]:
    brut = []
    for ligne in raw_path.read_text(encoding="utf-8", errors="replace").splitlines():
        champs = ligne.split("\t")
        if len(champs) >= 2 and champs[0].strip() and champs[1].strip():
            brut.append((champs[0].strip(), champs[1].strip()))

    paires = [(normaliser_fon(f), fr.strip()) for f, fr in brut]
    paires = [x for x in paires if 4 <= len(mots_fr(x[1])) <= 25]
    paires = [x for x in paires if 3 <= len(x[0].split()) <= 30]
    paires = [
        x
        for x in paires
        if sum(w in OUTILS for w in mots_fr(x[1])) / max(1, len(mots_fr(x[1]))) >= 0.30
    ]
    paires = [x for x in paires if not re.search(r"\d|https?:|www\.|@", x[0] + x[1])]
    paires = [x for x in paires if 0.4 <= len(x[0].split()) / len(mots_fr(x[1])) <= 2.5]
    paires = [x for x in paires if x[0].lower() != x[1].lower()]
    paires = [x for x in paires if not RELIGIEUX.search(x[1])]

    vus, uniques = set(), []
    for f, fr in paires:
        if f.lower() in vus:
            continue
        vus.add(f.lower())
        uniques.append((f, fr))
    return uniques


def split_pairs(paires: list[tuple[str, str]]) -> tuple[list[tuple[str, str]], list[tuple[str, str]], list[tuple[str, str]]]:
    rng = random.Random(1)
    t = list(paires)
    rng.shuffle(t)
    test = t[:200]
    test_fon = {f.lower() for f, _ in test}

    reste = [(f, fr) for f, fr in paires if f.lower() not in test_fon]
    rng = random.Random(2)
    d = list(reste)
    rng.shuffle(d)
    dev = d[:300]
    dev_fon = {f.lower() for f, _ in dev}

    train = [
        (f, fr)
        for f, fr in paires
        if f.lower() not in test_fon and f.lower() not in dev_fon
    ]
    assert len(test) == 200 and len(dev) == 300 and len(train) == 9634, (
        len(train),
        len(dev),
        len(test),
    )
    return train, dev, test


def write_csv(path: Path, rows: list[tuple[str, str]]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["fon", "fr"])
        w.writerows(rows)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", default="./data", help="directory for the downloaded source and CSV splits")
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    raw_path = download_source(data_dir)
    paires = build_pairs(raw_path)
    train, dev, test = split_pairs(paires)

    for name, rows in (("train.csv", train), ("dev.csv", dev), ("test.csv", test)):
        path = data_dir / name
        write_csv(path, rows)
        print(f"{name}: {len(rows)} pairs | sha256 {sha256(path)}")

    print(f"source: {raw_path} | sha256 {sha256(raw_path)}")
    print("split: train 9634 | dev 300 | test 200")


if __name__ == "__main__":
    main()
