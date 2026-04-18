"""Model loading and representation extraction for all experiments."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
from transformers import (
    AutoModel,
    AutoModelForCausalLM,
    AutoModelForMaskedLM,
    AutoTokenizer,
    BertForPreTraining,
)

# Relative depths at which we extract representations (per experiment design doc)
DEFAULT_RELATIVE_DEPTHS = [0.10, 0.25, 0.40, 0.60, 0.75, 0.90, 1.00]


@dataclass
class ModelBundle:
    """A loaded model with its tokenizer/processor and metadata."""

    model: nn.Module
    tokenizer: Optional[object]  # tokenizer or processor
    num_layers: int
    model_name: str
    architecture: str  # "transformer_encoder", "transformer_decoder", "ssm", "rnn"
    device: torch.device

    def layer_indices_for_depths(
        self, depths: list[float] = DEFAULT_RELATIVE_DEPTHS
    ) -> list[int]:
        """Convert relative depths (0.0-1.0) to absolute layer indices."""
        return [max(0, min(self.num_layers - 1, int(d * self.num_layers) - 1)) for d in depths]


# ── Registry of supported models ──────────────────────────────────────────────

MODEL_CONFIGS = {
    "bert-base": {
        "hf_name": "bert-base-uncased",
        "architecture": "transformer_encoder",
        "num_layers": 12,
    },
    "roberta-base": {
        "hf_name": "roberta-base",
        "architecture": "transformer_encoder",
        "num_layers": 12,
    },
    "gpt2-medium": {
        "hf_name": "gpt2-medium",
        "architecture": "transformer_decoder",
        "num_layers": 24,
    },
    "bert-large": {
        "hf_name": "bert-large-uncased",
        "architecture": "transformer_encoder",
        "num_layers": 24,
    },
    "mamba-130m": {
        "hf_name": "state-spaces/mamba-130m-hf",
        "architecture": "ssm",
        "num_layers": 24,
    },
    "rwkv-169m": {
        "hf_name": "RWKV/rwkv-4-169m-pile",
        "architecture": "rnn",
        "num_layers": 12,
    },
    "pythia-160m": {
        "hf_name": "EleutherAI/pythia-160m",
        "architecture": "transformer_decoder",
        "num_layers": 12,
    },
    "opt-125m": {
        "hf_name": "facebook/opt-125m",
        "architecture": "transformer_decoder",
        "num_layers": 12,
    },
    "codegen-350m": {
        "hf_name": "Salesforce/codegen-350M-mono",
        "architecture": "transformer_decoder",
        "num_layers": 20,
    },
    "opt-1.3b": {
        "hf_name": "facebook/opt-1.3b",
        "architecture": "transformer_decoder",
        "num_layers": 24,
    },
    "pythia-1.4b": {
        "hf_name": "EleutherAI/pythia-1.4b",
        "architecture": "transformer_decoder",
        "num_layers": 24,
    },
    "opt-2.7b": {
        "hf_name": "facebook/opt-2.7b",
        "architecture": "transformer_decoder",
        "num_layers": 32,
    },
    "pythia-2.8b": {
        "hf_name": "EleutherAI/pythia-2.8b",
        "architecture": "transformer_decoder",
        "num_layers": 32,
    },
    "opt-6.7b": {
        "hf_name": "facebook/opt-6.7b",
        "architecture": "transformer_decoder",
        "num_layers": 32,
    },
    "pythia-6.9b": {
        "hf_name": "EleutherAI/pythia-6.9b",
        "architecture": "transformer_decoder",
        "num_layers": 32,
    },
}


def load_model(
    model_name: str,
    device: str | torch.device = "cuda",
    for_training: bool = False,
    dtype: str = "fp32",
    gradient_checkpointing: bool = False,
) -> ModelBundle:
    """Load a model and tokenizer by short name.

    Args:
        model_name: Key from MODEL_CONFIGS.
        device: Target device.
        dtype: "fp32" or "bf16". Use bf16 for large models to save memory.
        gradient_checkpointing: Enable gradient checkpointing to trade compute for memory.
        for_training: If True, load the full MLM/LM head variant for fine-tuning.
    """
    device = torch.device(device)
    cfg = MODEL_CONFIGS[model_name]

    if cfg["architecture"] in ("ssm", "rnn", "transformer_decoder"):
        # Causal LM models: Mamba, RWKV, GPT-2 — always load with LM head
        model = AutoModelForCausalLM.from_pretrained(cfg["hf_name"])
        tokenizer = AutoTokenizer.from_pretrained(cfg["hf_name"])
        # Ensure pad token exists (GPTNeoX tokenizer has no pad_token)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
    else:
        if for_training:
            # Use BertForPreTraining for BERT (has both pretrained MLM + NSP heads).
            # For RoBERTa (no NSP head), fall back to AutoModelForMaskedLM.
            if model_name in ("bert-base", "bert-large"):
                model = BertForPreTraining.from_pretrained(cfg["hf_name"])
            else:
                model = AutoModelForMaskedLM.from_pretrained(cfg["hf_name"])
        else:
            model = AutoModel.from_pretrained(cfg["hf_name"])
        tokenizer = AutoTokenizer.from_pretrained(cfg["hf_name"])

    torch_dtype = torch.bfloat16 if dtype == "bf16" else torch.float32
    model = model.to(dtype=torch_dtype, device=device).eval()

    if gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()

    return ModelBundle(
        model=model,
        tokenizer=tokenizer,
        num_layers=cfg["num_layers"],
        model_name=model_name,
        architecture=cfg["architecture"],
        device=device,
    )


@torch.no_grad()
def extract_representations(
    bundle: ModelBundle,
    inputs: dict[str, torch.Tensor],
    depths: list[float] = DEFAULT_RELATIVE_DEPTHS,
    batch_size: int = 0,
) -> dict[float, torch.Tensor]:
    """Extract hidden representations at specified relative depths.

    Args:
        bundle: A loaded ModelBundle.
        inputs: Tokenized inputs (as returned by tokenizer, moved to device).
        depths: Relative depths (0.0 = first layer, 1.0 = last layer).
        batch_size: If > 0, process inputs in chunks to avoid OOM on large models.

    Returns:
        Dict mapping relative depth -> activation tensor [batch, seq_len, hidden_dim].
    """
    layer_indices = bundle.layer_indices_for_depths(depths)
    offset = 0 if bundle.architecture in ("ssm", "rnn") else 1
    model = bundle.model
    base = _get_base_model(model)

    n = inputs["input_ids"].shape[0]
    if batch_size <= 0 or batch_size >= n:
        out = base(**inputs, output_hidden_states=True)
        results = {}
        for depth, idx in zip(depths, layer_indices):
            results[depth] = out.hidden_states[idx + offset].cpu()
        return results

    # Batched extraction for large models
    accum: dict[float, list[torch.Tensor]] = {d: [] for d in depths}
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        chunk = {k: v[start:end] for k, v in inputs.items()}
        out = base(**chunk, output_hidden_states=True)
        for depth, idx in zip(depths, layer_indices):
            accum[depth].append(out.hidden_states[idx + offset].cpu())
        del out
    return {d: torch.cat(ts, dim=0) for d, ts in accum.items()}


def _get_base_model(model: nn.Module) -> nn.Module:
    """Get the base encoder/decoder from a model that may have a head."""
    # Mamba: MambaForCausalLM.backbone; RWKV: RwkvForCausalLM.rwkv
    for attr in ("bert", "roberta", "transformer", "backbone", "rwkv", "gpt_neox", "model"):
        if hasattr(model, attr):
            return getattr(model, attr)
    return model
