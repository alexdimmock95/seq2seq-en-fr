# English–French MarianMT experiment

This copy contains the transformer implementation only. The original project and LSTM implementation were left untouched.

## What is included

- `MarianMT_Kaggle.ipynb` — self-contained, numbered experiment notebook
- `experiment.py` — shared data, training, evaluation and benchmarking functions
- `training.py`, `eval_metrics.py`, `inference.py`, `app.py` — local entry points
- `manifests/` — reproducible 50,000-pair split files and SHA-256 manifest
- `challenges.json` — 16 controlled linguistic prompts with expected properties
- `data/fra.txt` — supplied corpus
- `model/` — original copied tokenizer and metadata, **without model weights**. This directory is historical and is not used for inference.

## Run locally

Use Python 3.10 or later with a compatible PyTorch installation. Install dependencies from `requirements.txt` in your environment. For offline installation, supply a compatible wheelhouse with pip's `--no-index --find-links` options. Model loading is local-only. Provide a complete `Helsinki-NLP/opus-mt-en-fr` snapshot via `--model` or use an existing Hugging Face cache.

```bash
python training.py --smoke --out runs/smoke --model /path/to/opus-mt-en-fr
python training.py --out runs/full --model /path/to/opus-mt-en-fr
python training.py --out runs/full --model /path/to/opus-mt-en-fr --resume runs/full/checkpoints/checkpoint-STEP
python eval_metrics.py --run runs/full --base /path/to/opus-mt-en-fr
python eval_metrics.py --run runs/full --base /path/to/opus-mt-en-fr --full
```

The inference app defaults to `runs/default/final`. Use the default training output or pass a model path to `translate(text, model_path=...)`. Start the app with `streamlit run app.py`.

## Kaggle

Upload the notebook and attach `fra.txt` and a complete pretrained MarianMT snapshot as inputs. Set `DATA_PATH` and `MODEL_PATH` in chapter 2 if automatic discovery is ambiguous. The notebook runs offline by default. It requires PyTorch, Transformers 4.57, Accelerate, Datasets, SentencePiece, Sacremoses, SacreBLEU, NumPy and Matplotlib. Attach compatible wheels if the image lacks dependencies and install them locally before running.

Start with `SMOKE = True`. Set it to `False` for the full run. Set `RUN_FULL_TEST = True` to evaluate all 10,000 test pairs after training. The default comparison uses the first 500 records in the saved shuffled test split. Set `RESUME` to a checkpoint directory to restore training with the same mode, data, model and software. Preserve Kaggle working files by saving notebook outputs. Training and evaluation can consume several GB of storage.

## Methodology

The corpus contains 237,838 valid pairs, zero exact duplicate pairs and 45,145 English sources with multiple French translations. The raw SHA-256 is `f61df08e60a1a1774dfd567c6a5ccaf304233e9c7d586fbaeec75e58b5ad9ab0`. Sampling uses seed 42 and selects 50,000 unique pairs. All sampled translations of the same English source stay in one split. The resulting counts are 36,000 / 4,000 / 10,000. The manifest records fingerprints and actual counts. Exact source grouping reduces leakage from repeated inputs. Paraphrases and near duplicates can still cross splits.

MarianMT may have seen Tatoeba or related OPUS material during pretraining. This experiment cannot establish pretraining independence. Fine-tuning split separation addresses a different source of contamination. The test set is reserved for final evaluation and must not guide hyperparameter choices.

Source and target tokenization use the Marian tokenizer's target mode for French. Dynamic collation pads labels with -100 so padding contributes no cross-entropy loss. The model shifts decoder inputs right. Length reports quantify truncation at 64 tokens, including special tokens. Truncation can remove meaningful content.

Training uses three epochs, AdamW, learning rate 3e-5, linear scheduling, warm-up ratio 0.05, weight decay 0.01, microbatch 8 and accumulation 2. Effective batch size is 16 per device. Validation loss selects the best epoch checkpoint. CUDA uses BF16 when supported and FP16 otherwise. CPU uses FP32. Checkpoints include optimizer and scheduler state. Run metadata records device, elapsed time, memory and update counters. Counters on resumption cover the current invocation.

BLEU and chrF are corpus scores from SacreBLEU with default settings. Both models use identical inputs and decoding parameters. Paired bootstrap intervals estimate uncertainty in the score difference conditional on this test sample. They do not capture training-seed variability. Sentence-level resampling can underestimate uncertainty when sentences are related.

Latency excludes model loading and includes warm-up and accelerator synchronization. Generation and end-to-end timings are reported separately. Token counts and latency correlations help assess output-length effects. Timings depend on hardware, load, batch size and decoding. Fine-tuning alone does not imply slower inference.

## Linguistic review

Chapter 13 exports blinded A/B translations with expected properties. Rate each as pass, fail or uncertain, accepting valid alternatives. Record errors using agreement, negation, tense/aspect/modality, register, lexical choice, omission or fluency as appropriate. Keep the key hidden while rating. Call `summarize_review` after filling the CSV to obtain per-phenomenon counts and rates. Uncertain ratings are excluded from pass rates. This small, manually rated set is illustrative and cannot establish broad grammatical competence.

## Historical results

The original experiment reported the following results on 500 examples.

| Metric | Base | Fine-tuned |
|---|---:|---:|
| BLEU | 52.44 | 52.11 |
| chrF | 67.64 | 68.12 |
| Mean latency (ms) | 133.5 | 210.5 |

The training sample was unseeded and evaluation independently reconstructed a seeded sample. Independence of the historical test set is unverified. Target padding was included in the loss. Timing lacked controlled warm-up and output-length analysis. These numbers are historical observations and cannot establish a quality or latency effect.

## Interpretation and interview notes

- **Why group sources?** Multiple valid translations of the same input can otherwise appear in both training and evaluation.
- **Why mask padding?** Padding is a batching artifact. Ignoring it makes loss reflect target tokens.
- **Why validation loss?** It provides a fixed checkpoint criterion without consulting test results.
- **Why both metrics?** BLEU measures word n-gram overlap and chrF character overlap. They can disagree, and neither directly measures adequacy.
- **How to interpret results?** Examine paired intervals, qualitative errors, generated lengths and timing together. A small or uncertain gain may not justify training and maintenance costs.
- **What remains uncertain?** Pretraining overlap, domain representativeness, reference variation, one training seed and small challenge-set size limit conclusions.

The local CPU smoke test completed two optimizer updates and restored the exported model for inference. See the completed Kaggle results below.

## Completed Kaggle evaluation

The [full training run](https://www.kaggle.com/code/alexanderdimmock/marianmt-kaggle?scriptVersionId=384741684) selected checkpoint 2250 after 3,375 successful updates. The [full held-out evaluation](https://www.kaggle.com/code/alexanderdimmock/marianmt-full-held-out-evaluation?scriptVersionId=384747890) scored 10,000 pairs.

| Metric | Base | Fine-tuned | Difference | Paired 95% interval |
|---|---:|---:|---:|---|
| BLEU | 51.80 | 54.91 | +3.11 | +2.63 to +3.59 |
| chrF | 67.53 | 70.44 | +2.91 | +2.57 to +3.28 |

Both intervals exclude zero for the sentence-level bootstrap. One training seed and possible pretraining overlap limit generalisation. The earlier 500-example timing benchmark showed mean generation latency of 99.40 ms for the base and 99.90 ms for the tuned model, with 50 timed sentences.

A provisional assistant review of 16 blinded challenge pairs found 13 pass, 1 fail and 2 uncertain for the base, and 12 pass, 3 fail and 1 uncertain for the tuned model. These illustrative judgments need independent human review. Both models missed the figurative meaning of the surprise-party idiom.

## Repository results and attribution

The `results/full_evaluation/` directory contains the Kaggle metrics, paired intervals, environment, split fingerprint, predictions and blinded challenge files. The matching `tatoeba_attribution.csv` preserves the original corpus attribution for each source/reference pair in `predictions.csv`. The English and French text comes from Tatoeba. Consult the per-pair attribution and license notices when reusing it. The challenge prompts were written for this project.

The raw corpus and model weights are excluded from Git. Obtain the same Tatoeba English–French corpus and a complete `Helsinki-NLP/opus-mt-en-fr` snapshot to run locally. Place the corpus at `data/fra.txt` and compare its SHA-256 with the saved split manifest. The training code regenerates the split manifests. The evaluation notebook uses the saved Kaggle run output, including the split and selected model.

The two Kaggle notebooks can run with attached inputs. The evaluation notebook requires the successful training version and pretrained model snapshot. Internet access is needed only if required packages are absent and no local wheels are supplied.
