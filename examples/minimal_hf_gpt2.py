from __future__ import annotations

from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from representation_geometry import analyze_model


def make_dataloader(tokenizer, texts: list[str], seq_len: int = 64, batch_size: int = 2):
    token_ids: list[int] = []
    for text in texts:
        token_ids.extend(tokenizer.encode(text, add_special_tokens=False))
    usable = (len(token_ids) // seq_len) * seq_len
    input_ids = torch.tensor(token_ids[:usable], dtype=torch.long).view(-1, seq_len)
    for start in range(0, input_ids.shape[0], batch_size):
        batch = input_ids[start : start + batch_size]
        yield {"input_ids": batch, "attention_mask": torch.ones_like(batch)}


model_id = "openai-community/gpt2"
tokenizer = AutoTokenizer.from_pretrained(model_id)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(model_id)
texts = [
    "Residual streams carry token representations through transformer blocks.",
    "Covariance spectra summarize how variance is distributed across feature directions.",
] * 20

results = analyze_model(
    model_name=model,
    dataloader=make_dataloader(tokenizer, texts),
    max_tokens=512,
    save_mode="bundle",
    save_dir=Path(".tmp") / "gpt2_example",
)

print(results.metrics[["layer", "d_pr_norm", "top1_share", "k90"]].head())
print(f"Saved artifacts to: {results.artifact_dir}")
