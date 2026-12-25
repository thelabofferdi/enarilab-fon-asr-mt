import argparse, csv, gc, inspect, json, os, random, re, shutil, time, unicodedata
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, BitsAndBytesConfig, DataCollatorForSeq2Seq, Trainer, TrainingArguments, TrainerCallback
from peft import LoraConfig, get_peft_model, PeftModel, prepare_model_for_kbit_training
import sacrebleu


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="google/madlad400-3b-mt")
    ap.add_argument("--data-dir", default="./data")
    ap.add_argument("--output-dir", default="./out_qlora_v2")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--max-len", type=int, default=64)
    ap.add_argument("--lora-r", type=int, default=64)
    ap.add_argument("--lora-alpha", type=int, default=128)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--warmup-steps", type=int, default=100)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--max-grad-norm", type=float, default=0.5)
    ap.add_argument("--logging-steps", type=int, default=10)
    ap.add_argument("--eval-batch-size", type=int, default=16)
    ap.add_argument("--num-beams", type=int, default=4)
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--seed", type=int, default=20261224)
    ap.add_argument("--bf16", action="store_true", default=False)
    ap.add_argument("--fp16", action="store_true", default=False)
    ap.add_argument("--gradient-checkpointing", action="store_true", default=True)
    ap.add_argument("--no-gradient-checkpointing", dest="gradient_checkpointing", action="store_false")
    ap.add_argument("--save-steps", type=int, default=200)
    ap.add_argument("--resume-from-checkpoint", default=None)
    return ap.parse_args()


def nfc(x):
    return unicodedata.normalize("NFC", x or "")


def sans_tons(x):
    d = unicodedata.normalize("NFD", nfc(x))
    return unicodedata.normalize("NFC", "".join(c for c in d if not unicodedata.combining(c)))


def scores(hyps, refs):
    hyps = [nfc(h) for h in hyps]
    refs = [nfc(r) for r in refs]
    return {
        "chrf++": round(sacrebleu.corpus_chrf(hyps, [refs], word_order=2).score, 2),
        "chrf++_sans_tons": round(sacrebleu.corpus_chrf([sans_tons(h) for h in hyps], [[sans_tons(r) for r in refs]], word_order=2).score, 2),
        "bleu": round(sacrebleu.corpus_bleu(hyps, [refs]).score, 2),
    }



FFR_SOURCE = "https://raw.githubusercontent.com/bonaventuredossou/ffr-v1/master/FFR-Dataset/FFR_Daily_Dialogues/Fon_French_Parallel_Data.txt"
CONFUSIONS = {"ε": "ɛ", "Ε": "Ɛ", "đ": "ɖ", "Đ": "Ɖ", "ð": "ɖ", "Ð": "Ɖ", "ɑ": "a", "­": "", "‘": "'", "’": "'", "–": "-"}
BREVE, CARON = "̆", "̌"
OUTILS = set("le la les un une des du de d l et est sont a ont je tu il elle on nous vous ils elles ne pas que qui dans pour avec sur au aux ce cette ces mon ma mes ton ta tes son sa ses notre votre leur y en se me te lui à été être avoir suis es sommes êtes très plus mais ou où donc car si".split())
RELIGIEUX = re.compile(r"\b(j[ée]hovah|dieu|j[ée]sus|christ|chr[ée]tien\w*|bible|pri[eè]re\w*|seigneur|[ée]glise\w*|ap[ôo]tre\w*|proph[eè]te\w*|royaume|ange\w*|satan|d[ée]mon\w*|sacrifice\w*|saint\w*|temple\w*)\b", re.I)


def normaliser_fon(texte):
    texte = unicodedata.normalize("NFD", texte)
    texte = texte.replace(BREVE, CARON)
    texte = unicodedata.normalize("NFC", texte)
    texte = unicodedata.normalize("NFD", texte)
    for a, b in CONFUSIONS.items():
        texte = texte.replace(unicodedata.normalize("NFD", a), b)
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", texte)).strip()


def mots_fr(texte):
    return re.findall(r"[a-zàâçéèêëîïôûùüÿœ']+", texte.lower())


def prepare_data(data_dir):
    import urllib.request
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    raw_path = data_dir / "ffr_dialogues.txt"
    if not raw_path.exists():
        req = urllib.request.Request(FFR_SOURCE, headers={"user-agent": "enarilab-eval"})
        with urllib.request.urlopen(req, timeout=120) as r:
            raw_path.write_bytes(r.read())
    brut = []
    for ligne in raw_path.read_text(encoding="utf-8", errors="replace").splitlines():
        champs = ligne.split("\t")
        if len(champs) >= 2 and champs[0].strip() and champs[1].strip():
            brut.append((champs[0].strip(), champs[1].strip()))
    paires = [(normaliser_fon(f), fr.strip()) for f, fr in brut]
    paires = [x for x in paires if 4 <= len(mots_fr(x[1])) <= 25]
    paires = [x for x in paires if 3 <= len(x[0].split()) <= 30]
    paires = [x for x in paires if sum(w in OUTILS for w in mots_fr(x[1])) / max(1, len(mots_fr(x[1]))) >= 0.30]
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
    paires = uniques
    rng = random.Random(1)
    t = list(paires)
    rng.shuffle(t)
    test = t[:200]
    test_fon = {f.lower() for f, fr in test}
    reste = [(f, fr) for f, fr in paires if f.lower() not in test_fon]
    rng = random.Random(2)
    d = list(reste)
    rng.shuffle(d)
    dev = d[:300]
    dev_fon = {f.lower() for f, fr in dev}
    train = [(f, fr) for f, fr in paires if f.lower() not in test_fon and f.lower() not in dev_fon]
    assert len(test) == 200 and len(dev) == 300 and len(train) == 9634, (len(train), len(dev), len(test))
    for name, rows in (("train.csv", train), ("dev.csv", dev), ("test.csv", test)):
        with open(data_dir / name, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["fon", "fr"])
            w.writerows(rows)
    print("données reconstruites | train", len(train), "| dev", len(dev), "| test", len(test), flush=True)

def read_pairs(path):
    pairs = []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            fon = (row.get("fon") or "").strip()
            fr = (row.get("fr") or "").strip()
            if fon and fr:
                pairs.append((fon, fr))
    return pairs


def build_examples(pairs):
    ex = []
    for fon, fr in pairs:
        ex.append({"input": "<2fon> " + fr, "target": fon})
        ex.append({"input": "<2fr> " + fon, "target": fr})
    return ex


def tokenize_examples(examples, tok, max_len):
    out = []
    for e in examples:
        enc = tok(e["input"], add_special_tokens=True, truncation=True, max_length=max_len)
        lab = tok(e["target"], add_special_tokens=True, truncation=True, max_length=max_len)
        out.append({"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"], "labels": lab["input_ids"]})
    return out


def generate(model, tok, pairs, direction, batch_size, num_beams, max_new_tokens):
    if direction == "fr_fon":
        sources = [fr for fon, fr in pairs]
        refs = [fon for fon, fr in pairs]
        prefix = "<2fon> "
    elif direction == "fon_fr":
        sources = [fon for fon, fr in pairs]
        refs = [fr for fon, fr in pairs]
        prefix = "<2fr> "
    else:
        raise ValueError(direction)
    hyps = []
    model.eval()
    old = model.config.use_cache
    model.config.use_cache = True
    try:
        with torch.inference_mode():
            for i in range(0, len(sources), batch_size):
                batch = [prefix + s for s in sources[i:i + batch_size]]
                enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=128).to(model.device)
                gen = model.generate(**enc, num_beams=num_beams, max_new_tokens=max_new_tokens, early_stopping=True)
                hyps.extend(tok.batch_decode(gen, skip_special_tokens=True))
    finally:
        model.config.use_cache = old
    return hyps, refs


def evaluate(model, tok, pairs, direction, args):
    hyps, refs = generate(model, tok, pairs, direction, args.eval_batch_size, args.num_beams, args.max_new_tokens)
    return scores(hyps, refs), hyps, refs


class EvalCallback(TrainerCallback):
    def __init__(self, tok, dev_pairs, args, best_dir, epochs_json, best_json):
        self.tok = tok
        self.dev_pairs = dev_pairs
        self.args = args
        self.best_dir = Path(best_dir)
        self.epochs_json = Path(epochs_json)
        self.best_json = Path(best_json)

    def on_epoch_end(self, args, state, control, **kwargs):
        model = kwargs["model"]
        epoch = int(round(state.epoch))
        t0 = time.time()
        dev_fr_fon, _, _ = evaluate(model, self.tok, self.dev_pairs, "fr_fon", self.args)
        dev_fon_fr, _, _ = evaluate(model, self.tok, self.dev_pairs, "fon_fr", self.args)
        avg = round((dev_fr_fon["chrf++"] + dev_fon_fr["chrf++"]) / 2, 2)
        rec = {
            "epoch": epoch,
            "global_step": state.global_step,
            "dev_fr_fon": dev_fr_fon,
            "dev_fon_fr": dev_fon_fr,
            "moyenne_chrf++": avg,
            "eval_seconds": round(time.time() - t0, 1),
        }
        hist = []
        if self.epochs_json.exists():
            try:
                hist = json.loads(self.epochs_json.read_text())
            except Exception:
                hist = []
        hist = [h for h in hist if h.get("epoch") != epoch] + [rec]
        hist.sort(key=lambda h: h["epoch"])
        self.epochs_json.write_text(json.dumps(hist, indent=2, ensure_ascii=False))
        print("DEV_EPOCH " + json.dumps(rec, ensure_ascii=False), flush=True)

        best = None
        if self.best_json.exists():
            try:
                best = json.loads(self.best_json.read_text())
            except Exception:
                best = None
        if best is None or avg > best.get("moyenne_chrf++", -1):
            tmp_dir = self.best_dir.with_name(self.best_dir.name + ".tmp")
            if tmp_dir.exists():
                shutil.rmtree(tmp_dir)
            tmp_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(tmp_dir)
            self.tok.save_pretrained(tmp_dir)
            if self.best_dir.exists():
                shutil.rmtree(self.best_dir)
            os.replace(tmp_dir, self.best_dir)
            self.best_json.write_text(json.dumps(rec, indent=2, ensure_ascii=False))
            print("BEST_EPOCH %d moyenne_chrf++ %.2f" % (epoch, avg), flush=True)
        model.train()
        return control


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    print("torch", torch.__version__, "| cuda", torch.cuda.is_available(), "| gpus", torch.cuda.device_count(), flush=True)
    assert torch.cuda.is_available(), "GPU CUDA requis"
    print("GPU", torch.cuda.get_device_name(0), "| mémoire", round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1), "Go", flush=True)

    data_dir = Path(args.data_dir)
    if not all((data_dir / n).exists() for n in ("train.csv", "dev.csv", "test.csv")):
        prepare_data(data_dir)
    train_pairs = read_pairs(data_dir / "train.csv")
    dev_pairs = read_pairs(data_dir / "dev.csv")
    test_pairs = read_pairs(data_dir / "test.csv")
    print("paires | train", len(train_pairs), "| dev", len(dev_pairs), "| test", len(test_pairs), flush=True)

    tok = AutoTokenizer.from_pretrained(args.model)
    examples = build_examples(train_pairs)
    train_ds = tokenize_examples(examples, tok, args.max_len)
    avant = len(train_ds)
    train_ds = [x for x in train_ds if len(x["input_ids"]) <= args.max_len and len(x["labels"]) <= args.max_len]
    print("exemples tokenisés", avant, "| gardés <=", args.max_len, ":", len(train_ds), flush=True)

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    try:
        model = AutoModelForSeq2SeqLM.from_pretrained(
            args.model, quantization_config=bnb, device_map={"": 0}, attn_implementation="sdpa"
        )
    except Exception as e:
        print("chargement sdpa impossible, repli eager :", e, flush=True)
        model = AutoModelForSeq2SeqLM.from_pretrained(args.model, quantization_config=bnb, device_map={"": 0})
    model.config.tie_word_embeddings = False
    print("tie_word_embeddings", model.config.tie_word_embeddings,
          "| memoire GPU Go", round(torch.cuda.memory_allocated() / 2**30, 2), flush=True)
    assert model.config.tie_word_embeddings is False

    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=args.gradient_checkpointing)
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    model.config.use_cache = False
    lora = LoraConfig(
        r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout, bias="none",
        task_type="SEQ_2_SEQ_LM",
        target_modules=["q", "k", "v", "o", "wi_0", "wi_1", "wo", "lm_head"],
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    best_dir = out / "best_adapter"
    epochs_json = out / "epochs.json"
    best_json = out / "best.json"

    collator = DataCollatorForSeq2Seq(tok, model=model, padding=True, label_pad_token_id=-100, return_tensors="pt")
    training_args = TrainingArguments(
        output_dir=str(out / "run"),
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        num_train_epochs=args.epochs,
        lr_scheduler_type="cosine",
        warmup_steps=args.warmup_steps,
        weight_decay=args.weight_decay,
        max_grad_norm=args.max_grad_norm,
        bf16=args.bf16,
        fp16=args.fp16,
        gradient_checkpointing=args.gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False} if args.gradient_checkpointing else None,
        optim="adamw_torch",
        logging_steps=args.logging_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=1,
        report_to="none",
        dataloader_num_workers=2,
        remove_unused_columns=False,
        seed=args.seed,
        data_seed=args.seed,
        eval_strategy="no",
    )
    callback = EvalCallback(tok, dev_pairs, args, best_dir, epochs_json, best_json)
    trainer_kwargs = dict(model=model, args=training_args, train_dataset=train_ds, data_collator=collator, callbacks=[callback])
    if "processing_class" in inspect.signature(Trainer.__init__).parameters:
        trainer_kwargs["processing_class"] = tok
    else:
        trainer_kwargs["tokenizer"] = tok
    trainer = Trainer(**trainer_kwargs)
    print("début entraînement", flush=True)
    t0 = time.time()
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    print("entraînement terminé en %.1fs" % (time.time() - t0), flush=True)

    del model, trainer
    gc.collect()
    torch.cuda.empty_cache()
    base = AutoModelForSeq2SeqLM.from_pretrained(
        args.model, quantization_config=bnb, device_map={"": 0}, attn_implementation="sdpa"
    )
    base.config.tie_word_embeddings = False
    model = PeftModel.from_pretrained(base, str(best_dir))
    model.eval()
    print("adaptateur chargé depuis", best_dir, flush=True)

    results = {
        "modele": args.model,
        "methode": "QLoRA 4-bit nf4 + LoRA r=%d alpha=%d" % (args.lora_r, args.lora_alpha),
        "donnees": {"train_paires": len(train_pairs), "train_exemples": len(examples), "dev_paires": len(dev_pairs), "test_paires": len(test_pairs)},
        "reglages": {"lr": args.lr, "epochs": args.epochs, "batch": args.batch_size, "grad_accum": args.grad_accum,
                     "warmup_steps": args.warmup_steps, "max_len": args.max_len, "num_beams": args.num_beams,
                     "max_new_tokens": args.max_new_tokens, "seed": args.seed, "bf16": args.bf16, "fp16": args.fp16,
                     "gradient_checkpointing": args.gradient_checkpointing},
    }
    if epochs_json.exists():
        results["epochs"] = json.loads(epochs_json.read_text())
    if best_json.exists():
        results["meilleure_epoch"] = json.loads(best_json.read_text())

    preds = []
    for direction in ("fr_fon", "fon_fr"):
        sc, hyps, refs = evaluate(model, tok, test_pairs, direction, args)
        results[f"test_{direction}"] = sc
        print("TEST", direction, sc, flush=True)
        for i, (h, r) in enumerate(zip(hyps, refs)):
            preds.append({"direction": direction, "index": i,
                          "source": (test_pairs[i][1] if direction == "fr_fon" else test_pairs[i][0]),
                          "reference": r, "hypothesis": h})
        if direction == "fon_fr":
            sc60 = scores(hyps[:60], refs[:60])
            results["test60_fon_fr"] = sc60
            print("TEST test60 fon_fr", sc60, flush=True)

    with open(out / "predictions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["direction", "index", "source", "reference", "hypothesis"])
        w.writeheader()
        w.writerows(preds)
    (out / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print("RESULTS_JSON " + json.dumps(results, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
