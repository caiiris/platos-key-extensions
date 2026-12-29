"""Loading pretrained models on whatever device is available."""

import gc

import torch
from platos_key.extract import load_model

DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def load(spec):
    """Model and tokenizer for a platos_key ModelSpec, in bfloat16."""
    model, tok = load_model(spec, DEVICE, "bfloat16")
    if spec.name == "deepseek-7b":
        # transformers 5 gives this tokenizer Llama's splitting rules. Read its own tokenizer.json instead.
        from transformers import PreTrainedTokenizerFast

        tok = PreTrainedTokenizerFast.from_pretrained(spec.hf_id, revision=spec.revision)
    return model, tok


def free():
    gc.collect()
    if DEVICE == "mps":
        torch.mps.empty_cache()
    elif DEVICE == "cuda":
        torch.cuda.empty_cache()
