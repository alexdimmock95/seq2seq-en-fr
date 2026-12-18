"""Evaluate saved models on the persisted split. No resampling."""
import argparse
import json
from pathlib import Path
from config import RUN, MODEL
from experiment import evaluate, benchmark, dump

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, default=RUN)
    p.add_argument("--base", default=MODEL)
    p.add_argument("--full", action="store_true")
    args = p.parse_args()
    import torch
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.base, local_files_only=True)
    base = AutoModelForSeq2SeqLM.from_pretrained(args.base, local_files_only=True).to(device)
    tuned = AutoModelForSeq2SeqLM.from_pretrained(args.run / "final", local_files_only=True).to(device)
    records = json.loads((args.run / "splits/test.json").read_text())
    evaluate(base, tuned, tok, records if args.full else records[:500], args.run / "evaluation")
    bench = {name: benchmark(model, tok, records[:50]) for name,model in [("base",base),("tuned",tuned)]}
    dump(args.run / "evaluation/benchmark.json", bench)

if __name__ == "__main__":
    main()
