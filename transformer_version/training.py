"""Run from transformer_version. Use --smoke for a short local check."""
import argparse
import json
from pathlib import Path
from config import DATA, RUN, MODEL
from experiment import prepare_data, train, SEED

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--out", type=Path, default=RUN)
    parser.add_argument("--model", default=MODEL, help="Local MarianMT directory or cached model ID")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", help="Path to a Trainer checkpoint")
    args = parser.parse_args()
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, set_seed
    set_seed(SEED)
    manifest_path = args.out / "splits" / "manifest.json"
    previous = json.loads(manifest_path.read_text()) if args.resume and manifest_path.exists() else None
    splits, current = prepare_data(args.data, args.out / "splits", 128 if args.smoke else 50000)
    if args.resume and (previous is None or previous != current):
        raise ValueError("Resume requires the original matching split manifest")
    if not args.resume and (args.out / "checkpoints").exists():
        raise ValueError("Choose a fresh output directory or use --resume")
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model, local_files_only=True)
    train(tokenizer, model, splits, args.out, args.smoke, args.resume)

if __name__ == "__main__":
    main()
