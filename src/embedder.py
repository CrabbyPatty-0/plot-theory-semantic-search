import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
MAX_LENGTH = 256
ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "clean_news.csv"
OUTPUT_PATH = ROOT / "data" / "embeddings.npy"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModel.from_pretrained(MODEL_NAME)
model.eval()


def tokenize(texts):
    return tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors="pt",
    )


def mean_pooling(model_output, attention_mask):
    """Average the token embeddings, ignoring padding tokens."""
    token_embeddings = model_output.last_hidden_state
    mask = attention_mask.unsqueeze(-1).to(token_embeddings.dtype)
    summed = (token_embeddings * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1e-9)
    return summed / counts


def encode_texts(texts, batch_size=32):
    """Return a (len(texts), 384) float32 array. Accepts a string or a list."""
    if isinstance(texts, str):
        texts = [texts]
    texts = list(texts)
    if not texts:
        return np.empty((0, model.config.hidden_size), dtype=np.float32)

    batches = []
    for start in range(0, len(texts), batch_size):
        encoded = tokenize(texts[start:start + batch_size])
        with torch.no_grad():
            output = model(**encoded)
        batches.append(mean_pooling(output, encoded["attention_mask"]).numpy())
    return np.vstack(batches).astype(np.float32)


def inspect_sample(text):
    encoded = tokenize([text])
    with torch.no_grad():
        output = model(**encoded)
    print("Token IDs:", encoded["input_ids"])
    print("Attention mask:", encoded["attention_mask"])
    print("Last hidden state shape:", tuple(output.last_hidden_state.shape))


def main():
    data_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DATA_PATH
    output_path = Path(sys.argv[2]) if len(sys.argv) > 2 else OUTPUT_PATH

    df = pd.read_csv(data_path)
    if df.empty:
        raise ValueError(f"No rows in {data_path}")
    texts = df["text"].fillna("").astype(str).tolist()

    inspect_sample(texts[0])
    embeddings = encode_texts(texts)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_path, embeddings)
    print(f"Saved {embeddings.shape} to {output_path}")


if __name__ == "__main__":
    main()
