"""Local inference using a saved model directory."""
from pathlib import Path
from functools import lru_cache
from config import RUN
from experiment import GENERATION, MAX_LENGTH

@lru_cache(maxsize=1)
def load_model(path):
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(path, local_files_only=True).eval()
    return tokenizer, model

def translate(text, model_path=None):
    import torch
    tokenizer, model = load_model(str(model_path or RUN / "final"))
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=MAX_LENGTH)
    with torch.inference_mode():
        outputs = model.generate(**inputs, **GENERATION)
    return tokenizer.decode(outputs[0], skip_special_tokens=True)

if __name__ == "__main__":
    print(translate("Hello, how are you?"))
