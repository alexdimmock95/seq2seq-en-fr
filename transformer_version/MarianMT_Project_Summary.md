# English–French MarianMT project summary

## Objective

Revisit the transformer version of the English–French translation project for an ML research interview. Build a reproducible fine-tuning experiment, compare against pretrained MarianMT, and interpret the results with linguistic and statistical care. The original LSTM implementation was left untouched.

## Starting point and audit

- Model · `Helsinki-NLP/opus-mt-en-fr`
- Corpus · Tatoeba English–French `fra.txt`
- Original setup · nominal 50,000 sampled pairs, 3 epochs, learning rate 3e-5, microbatch 8, gradient accumulation 2, maximum length 64.
- Original training sampling was unseeded. Evaluation independently sampled with seed 42, so test independence was unverified.
- Target padding contributed to loss. Checkpoint saving was disabled during training, and inference paths were inconsistent.
- The copied historical model directory lacked weights. A complete pretrained snapshot was subsequently packaged for Kaggle.
- Historical latency measurements lacked controlled warm-up and output-length analysis.

### Historical results

| Metric | Base | Fine-tuned |
|---|---:|---:|
| BLEU | 52.44 | 52.11 |
| chrF | 67.64 | 68.12 |
| Mean latency (ms) | 133.5 | 210.5 |

These figures remain historical observations. They cannot establish a reliable fine-tuning effect because of the split and measurement limitations.

## Corrected experiment

The transformer-only Codex copy contains a shared experiment pipeline, local entry points, a Kaggle training notebook, split manifests and a linguistic challenge set.

- Corpus audit · 237,838 valid pairs, zero exact duplicate pairs, 45,145 English sources with multiple translations.
- Sampling · seed 42, 50,000 unique pairs.
- Splits · 36,000 training, 4,000 validation, 10,000 test. All sampled translations of an English source remain in one split.
- Integrity · raw SHA-256 and split fingerprints recorded in the manifest.
- Tokenization · Marian target mode, dynamic padding, label padding masked with -100, decoder shifting handled by the model.
- Training · 3 epochs, AdamW, 3e-5 learning rate, linear schedule, 5% warm-up, weight decay 0.01, microbatch 8 and accumulation 2 per device.
- Checkpointing · epoch checkpoints, validation-loss selection, resumable optimizer and scheduler state.
- Evaluation · identical inputs and decoding settings, corpus BLEU and chrF, paired bootstrap intervals, prediction exports and synchronized latency benchmarks.
- Linguistic review · 16 prompts covering agreement, negation, tense/aspect/modality, register, dependencies, lexical ambiguity and idioms. Blinded A/B review sheet with human ratings.

## Kaggle execution

The [smoke run](https://www.kaggle.com/code/alexanderdimmock/marianmt-kaggle?scriptVersionId=384739916) succeeded with 128 sampled pairs and two optimizer updates. Kaggle required installing SacreBLEU. The notebook was updated to calculate warm-up steps from the trainer's actual step count after Kaggle rejected the warmup_ratio argument.

The [full training run](https://www.kaggle.com/code/alexanderdimmock/marianmt-kaggle?scriptVersionId=384741684) succeeded with 50,000 sampled pairs.

- Hardware · two Tesla T4 GPUs reported.
- Effective batch · 32 with the notebook's multi-GPU setup.
- Training time · about 811 seconds (13.5 minutes).
- Successful optimizer updates · 3,375; skipped updates · 0.
- Best checkpoint · step 2,250, selected using validation loss.
- Evaluation · fixed 500-example subset, beam size 4, maximum generation length 64.

### Full-run results on the 500-example subset

| Metric | Base | Fine-tuned | Difference |
|---|---:|---:|---:|
| BLEU | 54.94 | 56.02 | +1.08 |
| chrF | 69.61 | 71.35 | +1.74 |
| Mean generation latency (ms) | 99.40 | 99.90 | +0.50 |
| Median generation latency (ms) | 95.73 | 93.32 | −2.41 |
| P95 generation latency (ms) | 144.28 | 150.85 | +6.57 |
| Generation throughput (sentences/s) | 10.06 | 10.01 | −0.05 |

Mean generated tokens · base 10.208, tuned 10.426. Timing used 50 examples at batch size 1 with warm-up and GPU synchronization.

### Interpretation

The tuned model improved both quality scores. The paired 95% interval for the BLEU difference was approximately −1.24 to +3.19, which includes zero. The chrF interval was approximately +0.10 to +3.23, giving some evidence of a positive character-level gain on this subset.

Mean generation latency was close in this benchmark. The small timing sample and single run do not establish an enduring speed difference. Fine-tuning does not inherently increase inference latency.

The modest gain may reflect a strong pretrained baseline, limited adaptation data or overlap between the corpus and the model's pretraining distribution. These explanations are hypotheses. The experiment has one training seed and cannot verify pretraining independence. Source grouping prevents exact English-source overlap across fine-tuning splits, while paraphrases may remain.

## Full held-out evaluation

The [evaluation-only Kaggle run](https://www.kaggle.com/code/alexanderdimmock/marianmt-full-held-out-evaluation?scriptVersionId=384747890) succeeded on all 10,000 held-out pairs. The notebook verified the split fingerprint and reused the saved best checkpoint. No additional training occurred.

| Metric | Base | Fine-tuned | Difference | Paired 95% interval |
|---|---:|---:|---:|---|
| BLEU | 51.80 | 54.91 | +3.11 | +2.63 to +3.59 |
| chrF | 67.53 | 70.44 | +2.91 | +2.57 to +3.28 |

Mean generated tokens were 10.143 for the base and 10.377 for the tuned model. The first 500 examples reproduced the earlier reported scores. The full set gives a larger BLEU gain and narrower intervals. Both paired intervals exclude zero using 200 sentence-level bootstrap resamples. These intervals describe test-sample uncertainty conditional on this trained model. They do not measure variation across training seeds or establish independence from pretraining data.

## Provisional linguistic review

The 16 blinded A/B pairs were assessed against the stated properties before consulting the model key. These are preliminary assistant judgments. Independent human review is still needed. See `MarianMT_Provisional_Challenge_Review.csv` for individual ratings and notes. Illustrative prediction inspection is recorded in `MarianMT_Qualitative_Notes.md`.

| Model | Pass | Fail | Uncertain |
|---|---:|---:|---:|
| Base | 13 | 1 | 2 |
| Fine-tuned | 12 | 3 | 1 |

Both models handled the simple agreement and negation examples. The tuned output used formal address for the little-brother prompt and had a participle agreement error in the books example. Both models rendered the surprise-party idiom literally. The bucket example is ambiguous without context. The tiny, hand-selected set supports examples for discussion and cannot establish general grammatical competence.

## Remaining work

- Independently review the blinded translations and adjudicate uncertain judgments.
- Expand the initial 24-row prediction inspection into a larger, systematically sampled error analysis if needed.
- Preserve the Kaggle output files and record the final results in the project documentation.
- Consider additional training seeds if stronger evidence is needed. Avoid selecting hyperparameters using test results.

## Interview talking points

- Why independently recreating a random split can invalidate a held-out evaluation.
- Why source grouping and masking padding matter.
- How validation loss selects checkpoints and how effective batch size changes with device count.
- Why BLEU and chrF can disagree and why paired intervals matter.
- Why latency needs matched decoding, hardware, precision, warm-up and output lengths.
- How to distinguish fine-tuning leakage from possible pretrained-corpus overlap.
- Why a modest or inconclusive result is still informative.
