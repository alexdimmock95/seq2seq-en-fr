# seq2seq-en-fr

English–French neural machine translation with a custom LSTM implementation and a pretrained MarianMT transformer.

## Transformer results

The corrected experiment fine-tuned `Helsinki-NLP/opus-mt-en-fr` on 36,000 training pairs, with 4,000 validation and 10,000 held-out test pairs. English source groups remain within a single split.

| Metric | Base | Fine-tuned | Difference | Paired 95% interval |
|---|---:|---:|---:|---|
| BLEU | 51.80 | 54.91 | +3.11 | +2.63 to +3.59 |
| chrF | 67.53 | 70.44 | +2.91 | +2.57 to +3.28 |

The full test supports a quality gain for this trained checkpoint. The intervals use paired sentence-level bootstrap resampling and do not capture training-seed variation. Possible pretraining overlap remains a limitation. The earlier 500-example timing benchmark showed mean generation latency of 99.40 ms for the base and 99.90 ms for the tuned model.

## Project files

- [Transformer README](transformer_version/README.md) — setup, methodology, historical results and limitations
- [Project summary](transformer_version/MarianMT_Project_Summary.md) — experimental methodology and results
- [Training notebook](transformer_version/MarianMT_Kaggle.ipynb) and [full evaluation notebook](transformer_version/MarianMT_Full_Evaluation.ipynb)
- [Evaluation outputs](transformer_version/results/full_evaluation/) — metrics, predictions and attribution
- [Qualitative notes](transformer_version/MarianMT_Qualitative_Notes.md) — provisional review
- [LSTM version](lstm_version/) — original implementation preserved

## Kaggle runs

- [Training](https://www.kaggle.com/code/alexanderdimmock/marianmt-kaggle?scriptVersionId=384741684)
- [Full held-out evaluation](https://www.kaggle.com/code/alexanderdimmock/marianmt-full-held-out-evaluation?scriptVersionId=384747890)

## Stack

Python, PyTorch, Hugging Face Transformers, Accelerate, Datasets, SacreBLEU and Streamlit. See the transformer README for installation and data requirements.
