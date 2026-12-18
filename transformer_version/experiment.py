"""Reproducible English–French MarianMT experiment. Importing performs no training."""
import csv
import hashlib
import json
import platform
import random
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path

MODEL = "Helsinki-NLP/opus-mt-en-fr"
SEED = 42
MAX_LENGTH = 64
GENERATION = dict(max_length=64, num_beams=4, do_sample=False)


def dump(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def prepare_data(path, out, n=50000, seed=SEED):
    """Sample unique pairs, then keep every sampled source in one split."""
    path, out = Path(path), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    raw = path.read_bytes()
    rows = []
    malformed = 0
    for line in raw.decode("utf-8").splitlines():
        fields = line.split("\t")
        if len(fields) < 2 or not all(x.strip() for x in fields[:2]):
            malformed += 1
            continue
        rows.append(tuple(x.strip() for x in fields[:2]))
    unique = sorted(set(rows))
    by_source = defaultdict(set)
    for en, fr in unique:
        by_source[en].add(fr)
    rng = random.Random(seed)
    sampled = rng.sample(unique, min(n, len(unique)))
    groups = defaultdict(list)
    for en, fr in sampled:
        groups[en].append(fr)
    sources = sorted(groups)
    rng.shuffle(sources)
    splits = {k: [] for k in ("train", "validation", "test")}
    # Allocate whole source groups near cumulative pair-count boundaries.
    count = 0
    for en in sources:
        midpoint = count + len(groups[en]) / 2
        key = "train" if midpoint < .72 * len(sampled) else "validation" if midpoint < .80 * len(sampled) else "test"
        splits[key].extend({"en": en, "fr": fr} for fr in sorted(groups[en]))
        count += len(groups[en])
    for key, records in splits.items():
        rng.shuffle(records)
    for a, b in (("train", "validation"), ("train", "test"), ("validation", "test")):
        assert not ({r["en"] for r in splits[a]} & {r["en"] for r in splits[b]})
        assert not ({(r["en"], r["fr"]) for r in splits[a]} & {(r["en"], r["fr"]) for r in splits[b]})
    manifest = dict(seed=seed, requested_pairs=n, raw_sha256=hashlib.sha256(raw).hexdigest(),
                    valid_rows=len(rows), malformed_rows=malformed, unique_pairs=len(unique),
                    duplicate_rows=len(rows)-len(unique),
                    sources_with_multiple_translations=sum(len(v)>1 for v in by_source.values()),
                    counts={k: len(v) for k,v in splits.items()},
                    fingerprints={k: digest(v) for k,v in splits.items()})
    existing = out / "manifest.json"
    if existing.exists() and json.loads(existing.read_text()) != manifest:
        raise ValueError("Existing split manifest differs. Choose a fresh output directory.")
    for key, records in splits.items():
        dump(out / f"{key}.json", records)
    dump(existing, manifest)
    return splits, manifest


def lengths(tokenizer, records, batch_size=256):
    import numpy as np
    result = {}
    for field in ("en", "fr"):
        sizes = []
        for i in range(0, len(records), batch_size):
            texts = [r[field] for r in records[i:i+batch_size]]
            encoded = tokenizer(texts) if field == "en" else tokenizer(text_target=texts)
            sizes.extend(map(len, encoded["input_ids"]))
        a = np.asarray(sizes)
        result[field] = dict(count=len(sizes), percentiles=dict(zip(
            ["p50", "p90", "p95", "p99", "max"], map(float, np.percentile(a, [50,90,95,99,100])))),
            truncated_at_64=int((a > 64).sum()), fraction=float((a > 64).mean()))
    return result


def tokenize_dataset(tokenizer, records):
    from datasets import Dataset
    ds = Dataset.from_list(records)
    def encode(batch):
        x = tokenizer(batch["en"], max_length=MAX_LENGTH, truncation=True)
        x["labels"] = tokenizer(text_target=batch["fr"], max_length=MAX_LENGTH, truncation=True)["input_ids"]
        return x
    return ds.map(encode, batched=True, remove_columns=ds.column_names)


def hardware():
    import torch
    import transformers
    from importlib.metadata import version, PackageNotFoundError
    packages = {}
    for package in ("accelerate", "datasets", "sentencepiece", "sacrebleu", "numpy"):
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            packages[package] = None
    return dict(packages=packages, cpu=platform.processor(), python=platform.python_version(), platform=platform.platform(),
                torch=torch.__version__, transformers=transformers.__version__,
                cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                mps=torch.backends.mps.is_available())


def train(tokenizer, model, splits, out, smoke=False, resume=None):
    import torch
    from transformers import (DataCollatorForSeq2Seq, Seq2SeqTrainer,
                              Seq2SeqTrainingArguments, TrainerCallback, set_seed)
    set_seed(SEED)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    train_ds = tokenize_dataset(tokenizer, splits["train"])
    val_ds = tokenize_dataset(tokenizer, splits["validation"])
    cuda = torch.cuda.is_available()
    bf16 = cuda and torch.cuda.is_bf16_supported()
    args = Seq2SeqTrainingArguments(
        output_dir=str(out / "checkpoints"), num_train_epochs=3,
        max_steps=2 if smoke else -1, learning_rate=3e-5,
        lr_scheduler_type="linear", warmup_steps=0, weight_decay=.01,
        per_device_train_batch_size=8, gradient_accumulation_steps=2,
        per_device_eval_batch_size=32, eval_strategy="epoch", save_strategy="epoch",
        logging_strategy="steps", logging_steps=1 if smoke else 50,
        load_best_model_at_end=True, metric_for_best_model="eval_loss", greater_is_better=False,
        save_total_limit=2, seed=SEED, data_seed=SEED,
        bf16=bf16, fp16=cuda and not bf16, report_to=[],
        predict_with_generate=False)
    class WarmupTrainer(Seq2SeqTrainer):
        def create_scheduler(self, num_training_steps, optimizer=None):
            import math
            self.args.warmup_steps = math.ceil(0.05 * num_training_steps)
            return super().create_scheduler(num_training_steps, optimizer=optimizer)

    class UpdateCounter(TrainerCallback):
        def __init__(self):
            self.successful = 0
            self.skipped = 0
        def on_step_end(self, args, state, control, **kwargs):
            if trainer.accelerator.optimizer_step_was_skipped:
                self.skipped += 1
            else:
                self.successful += 1
    counter = UpdateCounter()
    trainer = WarmupTrainer(model=model, callbacks=[counter], args=args, train_dataset=train_ds,
        eval_dataset=val_ds, processing_class=tokenizer,
        data_collator=DataCollatorForSeq2Seq(tokenizer, model=model, label_pad_token_id=-100))
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    trainer.train(resume_from_checkpoint=resume)
    # A short smoke run may end before an epoch evaluation.
    trainer.evaluate()
    elapsed = time.perf_counter() - start
    trainer.save_model(str(out / "final"))
    tokenizer.save_pretrained(out / "final")
    dump(out / "training_log.json", trainer.state.log_history)
    dump(out / "run.json", dict(hardware=hardware(), seconds=elapsed,
        global_steps=trainer.state.global_step,
        successful_optimizer_updates=counter.successful, skipped_updates=counter.skipped,
        effective_batch=args.train_batch_size*args.gradient_accumulation_steps*max(1,args.world_size), world_size=args.world_size,
        devices_per_process=args.n_gpu,
        precision="bf16" if bf16 else "fp16" if cuda else "fp32",
        peak_gpu_bytes=torch.cuda.max_memory_allocated() if cuda else None,
        best_checkpoint=trainer.state.best_model_checkpoint,
        note="Update counters cover this invocation; resumed earlier updates are in prior run logs."))
    return trainer.model


def score(pred, refs):
    from sacrebleu.metrics import BLEU, CHRF
    return dict(bleu=BLEU().corpus_score(pred, [refs]).score,
                chrf=CHRF().corpus_score(pred, [refs]).score)


def translate_records(model, tokenizer, records, batch_size=16):
    import torch
    device = next(model.parameters()).device
    model.eval()
    predictions, sizes = [], []
    with torch.inference_mode():
        for i in range(0, len(records), batch_size):
            inp = tokenizer([r["en"] for r in records[i:i+batch_size]], padding=True,
                            truncation=True, max_length=MAX_LENGTH, return_tensors="pt").to(device)
            ids = model.generate(**inp, **GENERATION)
            predictions.extend(tokenizer.batch_decode(ids, skip_special_tokens=True))
            sizes.extend(int((row != tokenizer.pad_token_id).sum()) for row in ids)
    return predictions, sizes


def paired_bootstrap(a, b, refs, repeats=200, seed=SEED):
    """Paired sentence resampling, reporting fine-tuned minus base."""
    rng = random.Random(seed)
    diffs = defaultdict(list)
    for _ in range(repeats):
        ix = rng.choices(range(len(refs)), k=len(refs))
        r = [refs[i] for i in ix]
        x, y = score([a[i] for i in ix], r), score([b[i] for i in ix], r)
        for k in x:
            diffs[k].append(y[k]-x[k])
    import numpy as np
    return {k: list(map(float, np.percentile(v, [2.5, 97.5]))) for k,v in diffs.items()}


def evaluate(base, tuned, tokenizer, records, out, bootstrap=200):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    a, al = translate_records(base, tokenizer, records)
    b, bl = translate_records(tuned, tokenizer, records)
    refs = [r["fr"] for r in records]
    result = dict(count=len(records), base=score(a,refs), tuned=score(b,refs),
                  mean_generated_tokens=dict(base=statistics.mean(al), tuned=statistics.mean(bl)),
                  generation=GENERATION)
    if bootstrap:
        result["paired_95pct_ci_tuned_minus_base"] = paired_bootstrap(a,b,refs,bootstrap)
    with (out / "predictions.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["en","reference","base","tuned","base_tokens","tuned_tokens"])
        writer.writerows((r["en"],r["fr"],x,y,n,m) for r,x,y,n,m in zip(records,a,b,al,bl))
    dump(out / "metrics.json", result)
    return result


def benchmark(model, tokenizer, records, batch_size=1, warmup=3):
    import torch
    import numpy as np
    device = next(model.parameters()).device
    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elif device.type == "mps":
            torch.mps.synchronize()
    def run(batch, end_to_end):
        inp = tokenizer([r["en"] for r in batch], padding=True, truncation=True,
                        max_length=MAX_LENGTH, return_tensors="pt").to(device)
        sync()
        start = time.perf_counter()
        if end_to_end:
            # Outer caller measures tokenization and decoding as well.
            pass
        ids = model.generate(**inp, **GENERATION)
        sync()
        elapsed = time.perf_counter()-start
        tokenizer.batch_decode(ids, skip_special_tokens=True)
        return elapsed, int((ids != tokenizer.pad_token_id).sum())
    batches = [records[i:i+batch_size] for i in range(0,len(records),batch_size)]
    gen, e2e, tokens = [], [], []
    model.eval()
    with torch.inference_mode():
        for i in range(warmup):
            run(batches[i % len(batches)], False)
        for batch in batches:
            sync()
            start = time.perf_counter()
            seconds, n = run(batch, True)
            sync()
            e2e.append(time.perf_counter()-start)
            gen.append(seconds)
            tokens.append(n)
    def stats(x):
        return dict(mean_ms=float(np.mean(x)*1000), median_ms=float(np.median(x)*1000),
                    p95_ms=float(np.percentile(x,95)*1000), sentences_per_second=len(records)/sum(x))
    correlation = None
    if len(tokens) > 1 and np.std(tokens) > 0 and np.std(gen) > 0:
        correlation = float(np.corrcoef(tokens, gen)[0,1])
    return dict(token_latency_pearson=correlation,
                generation_ms_per_token=1000*sum(gen)/sum(tokens),
                batch_size=batch_size, warmup_batches=warmup, generation_latency=stats(gen),
                end_to_end_latency=stats(e2e), generated_tokens=tokens,
                generation_seconds=gen, end_to_end_seconds=e2e, device=str(device),
                dtype=str(next(model.parameters()).dtype), settings=GENERATION)


def challenge_review(base, tuned, tokenizer, challenges, out):
    """Export blinded translations for human review, with a separate answer key."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    records = [{"en": c["en"]} for c in challenges]
    a, _ = translate_records(base, tokenizer, records, 8)
    b, _ = translate_records(tuned, tokenizer, records, 8)
    rng = random.Random(SEED)
    key = []
    with (out / "review.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id","source","phenomenon","expected_property","A","B",
                         "A_rating","B_rating","A_error","B_error","notes"])
        for i,(c,x,y) in enumerate(zip(challenges,a,b)):
            swapped = rng.choice([True,False])
            writer.writerow([i,c["en"],c["phenomenon"],c["property"],
                             y if swapped else x,x if swapped else y,"","","","",""])
            key.append(dict(id=i, A="tuned" if swapped else "base", B="base" if swapped else "tuned"))
    dump(out / "review_key.json", key)


def summarize_review(review_csv, key_json, out):
    """Ratings are human judgments: pass, fail or uncertain. Exclude uncertain from rates."""
    key = {r["id"]:r for r in json.loads(Path(key_json).read_text())}
    counts = defaultdict(Counter)
    with Path(review_csv).open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            for side in ("A","B"):
                rating = row[side+"_rating"].strip().lower()
                if not rating:
                    continue
                if rating not in ("pass","fail","uncertain"):
                    raise ValueError("Ratings must be pass, fail or uncertain")
                counts[(row["phenomenon"],key[int(row["id"])][side])][rating] += 1
    result = {}
    for (phen,model), c in counts.items():
        result.setdefault(phen,{})[model] = dict(c, pass_rate=c["pass"]/(c["pass"]+c["fail"])
                                                  if c["pass"]+c["fail"] else None)
    dump(out, result)
    return result


def plot_training(log_path, output):
    import matplotlib.pyplot as plt
    history = json.loads(Path(log_path).read_text())
    fig, ax = plt.subplots(figsize=(7,4))
    for key,label in [("loss","Training"),("eval_loss","Validation")]:
        points = [(r["step"],r[key]) for r in history if key in r and "step" in r]
        if points:
            ax.plot(*zip(*points), marker=".", label=label)
    ax.set(xlabel="Optimizer step", ylabel="Cross-entropy loss")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output)
    plt.close(fig)
