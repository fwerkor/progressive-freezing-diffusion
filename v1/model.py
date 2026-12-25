"""Initialize an AR checkpoint as a pure diffusion model with a mask token."""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_base(path: str, revision: str | None = None, train: bool = False):
    model = AutoModelForCausalLM.from_pretrained(
        path,
        revision=revision,
        dtype=torch.float32 if train else torch.bfloat16,
        attn_implementation="sdpa",
    ).cuda()
    if model.config.vocab_size < model.get_input_embeddings().weight.shape[0]:
        raise ValueError("inconsistent vocabulary configuration")
    mask_id = getattr(model.config, "mask_token_id", None)
    if mask_id is None:
        mask_id = model.config.vocab_size
        model.resize_token_embeddings(mask_id + 1, mean_resizing=False)
        with torch.no_grad():
            # A zero mask vector collapses the tentative window to a single
            # position-independent state. Initialize the new symbol with the
            # pretrained embedding mean and keep it trainable.
            model.get_input_embeddings().weight[-1].copy_(
                model.get_input_embeddings().weight[:-1].float().mean(0)
            )
    if model.get_input_embeddings().weight.shape[0] <= mask_id:
        raise ValueError("checkpoint lacks its declared PFD mask embedding")
    model.config.mask_token_id = mask_id
    model.config.pfd_pure_diffusion = True
    model.train(train)
    return model


def save_checkpoint(model, base: str, destination: str, revision: str | None = None):
    model.save_pretrained(destination, safe_serialization=True)
    tokenizer = AutoTokenizer.from_pretrained(base, revision=revision)
    tokenizer.add_special_tokens({"mask_token": "<|pfd_mask|>"})
    if tokenizer.mask_token_id != model.config.mask_token_id:
        raise ValueError("tokenizer/model mask mismatch")
    tokenizer.save_pretrained(destination)
