"""Initialize an AR checkpoint as a pure diffusion model with a mask token."""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_base(path: str, revision: str | None = None, train: bool = False):
    model = AutoModelForCausalLM.from_pretrained(
        path,
        revision=revision,
        dtype=torch.float32 if train else torch.bfloat16,
        attn_implementation="sdpa",
        output_loading_info=True,
    )
    if isinstance(model, tuple):
        model, loading_info = model
    else:
        loading_info = {}
    model = model.cuda()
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
    if getattr(model.config, "pfd_mask_position", False):
        attach_mask_position_embedding(model)
        from safetensors.torch import load_file
        from pathlib import Path
        checkpoint = Path(path) / "model.safetensors"
        if checkpoint.exists():
            state = load_file(str(checkpoint))
            key = "pfd_mask_embedding.position"
            if key in state:
                with torch.no_grad():
                    model.pfd_mask_embedding.position.copy_(state[key])
    return model


def freeze_backbone_for_diffusion(model):
    """Keep pretrained conditioning intact while learning a PFD adapter."""
    for parameter in model.parameters():
        parameter.requires_grad = False
    for parameter in model.get_input_embeddings().parameters():
        parameter.requires_grad = True
    for layer in model.model.layers:
        for name, parameter in layer.named_parameters():
            if any(part in name for part in ("q_proj", "k_proj", "v_proj", "o_proj")):
                parameter.requires_grad = True
    for parameter in model.lm_head.parameters():
        parameter.requires_grad = True
    model.config.pfd_adapter_only = True
    return model


def attach_mask_position_embedding(model, max_width: int = 64):
    model.pfd_mask_embedding = MaskPositionEmbedding(
        model.get_input_embeddings(), model.config.mask_token_id, max_width
    ).to(model.device)
    model.config.pfd_mask_position = True
    return model


class MaskPositionEmbedding(torch.nn.Module):
    """Differentiate unresolved positions while sharing the mask symbol."""

    def __init__(self, base_embedding, mask_id: int, max_width: int = 64):
        super().__init__()
        # Keep a non-registered callable: registering the base embedding as a
        # submodule duplicates shared weights in save_pretrained().
        self.__dict__["base_forward"] = base_embedding.forward
        self.mask_id = mask_id
        hidden = base_embedding.weight.shape[-1]
        self.position = torch.nn.Parameter(torch.zeros(max_width, hidden))

    def forward(self, input_ids, position_ids=None):
        result = self.__dict__["base_forward"](input_ids)
        if position_ids is None:
            position_ids = torch.arange(input_ids.shape[1], device=input_ids.device)[None]
        offset = position_ids.remainder(self.position.shape[0])
        addition = self.position[offset].to(result.dtype)
        return torch.where((input_ids == self.mask_id).unsqueeze(-1), result + addition, result)


def save_checkpoint(model, base: str, destination: str, revision: str | None = None):
    model.save_pretrained(destination, safe_serialization=True)
    tokenizer = AutoTokenizer.from_pretrained(base, revision=revision)
    tokenizer.add_special_tokens({"mask_token": "<|pfd_mask|>"})
    if tokenizer.mask_token_id != model.config.mask_token_id:
        raise ValueError("tokenizer/model mask mismatch")
    tokenizer.save_pretrained(destination)
