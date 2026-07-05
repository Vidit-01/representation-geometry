from __future__ import annotations

from pathlib import Path

from transformers import AutoModelForCausalLM, AutoTokenizer

from representation_geometry import analyze_model


def make_batch(tokenizer, text: str):
    tokens = tokenizer(text, return_tensors="pt")
    yield {
        "input_ids": tokens["input_ids"],
        "attention_mask": tokens["attention_mask"],
    }


model_id = "hf-internal-testing/tiny-random-gpt2"

tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id)
model.eval()

results = analyze_model(
    model_name=model,
    dataloader=make_batch(
        tokenizer,
        "Residual geometry measures covariance structure inside transformer layers.",
    ),
    max_tokens=16,
    layers=[0],
    save_mode="json",
    save_dir=Path(".tmp") / "hf_usage_example",
    tokenizer_name=model_id,
    dataset_name="inline example sentence",
    run_metadata={"example": "examples/hf_tiny_random_gpt2.py"},
)

print(results.metrics[["layer", "d_pr_norm", "top1_share", "k90"]])
print(results.metadata)
print(f"Saved artifacts to: {results.artifact_dir}")
