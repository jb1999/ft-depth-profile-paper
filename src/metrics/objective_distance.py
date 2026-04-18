"""Objective distance metrics computed BEFORE any fine-tuning.

All metrics operate on the **representation gradient** dL/dh at the final
hidden layer (768 dimensions), not on parameter gradients (85M dimensions).
This avoids high-dimensional near-orthogonality issues entirely.

Metrics computed:
  - Gradient cosine dissimilarity at 768, 128, 32 dims (primary)
  - Diagonal Fisher cosine at representation level (secondary)
  - Procrustes distance on gradient matrices (supplementary)
  - Pearson correlation / mean-centered cosine (supplementary)
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.metrics.similarity import compute_procrustes

# ---------------------------------------------------------------------------
# Capture representation gradients via backward hooks
# ---------------------------------------------------------------------------


def _find_last_encoder_layer(model: nn.Module) -> nn.Module:
    """Find the last encoder/decoder layer in the model."""
    # Transformer encoders: BERT, RoBERTa
    for attr in ("bert", "roberta"):
        if hasattr(model, attr):
            return getattr(model, attr).encoder.layer[-1]
    # Mamba: backbone.layers[-1]
    if hasattr(model, "backbone") and hasattr(model.backbone, "layers"):
        return model.backbone.layers[-1]
    # RWKV: rwkv.blocks[-1]
    if hasattr(model, "rwkv") and hasattr(model.rwkv, "blocks"):
        return model.rwkv.blocks[-1]
    # GPT-2: transformer.h[-1]
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return model.transformer.h[-1]
    # GPT-NeoX (Pythia): gpt_neox.layers[-1]
    if hasattr(model, "gpt_neox") and hasattr(model.gpt_neox, "layers"):
        return model.gpt_neox.layers[-1]
    # OPT: model.decoder.layers[-1]
    if hasattr(model, "model") and hasattr(model.model, "decoder") and hasattr(model.model.decoder, "layers"):
        return model.model.decoder.layers[-1]
    # Generic: model.model.layers[-1] (many HF causal LMs)
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers[-1]
    raise ValueError(f"Cannot find encoder layers in {type(model).__name__}")


def _capture_rep_grad(
    model: nn.Module,
    loss_fn: callable,
    batch: dict[str, torch.Tensor],
    device: torch.device,
) -> torch.Tensor:
    """Compute loss and capture gradient at last encoder layer output.

    Uses a backward hook to transparently capture dL/dh without
    modifying any loss function. Returns [batch_size, seq_len, hidden_dim].
    """
    batch = {k: v.to(device) for k, v in batch.items()}
    captured = {}

    last_layer = _find_last_encoder_layer(model)

    def hook_fn(module, grad_input, grad_output):
        captured["grad"] = grad_output[0].detach().clone()

    handle = last_layer.register_full_backward_hook(hook_fn)

    model.zero_grad()
    loss = loss_fn(model, batch)
    loss.backward()

    handle.remove()
    model.zero_grad()

    return captured["grad"]  # [batch_size, seq_len, hidden_dim]


# ---------------------------------------------------------------------------
# Random projection for 768 dims (simple Gaussian, no chunking needed)
# ---------------------------------------------------------------------------


def _project_small(vec: torch.Tensor, proj_dim: int, seed: int = 42) -> torch.Tensor:
    """Project a small vector (e.g. 768-dim) to proj_dim via Gaussian JL."""
    rng = torch.Generator().manual_seed(seed)
    R = torch.randn(vec.size(-1), proj_dim, generator=rng) / (proj_dim ** 0.5)
    return vec @ R.to(vec.device)


# ---------------------------------------------------------------------------
# Collect representation gradients
# ---------------------------------------------------------------------------


def collect_single_gradients(
    model: nn.Module,
    loss_fn: callable,
    dataloader,
    n_batches: int,
    device: torch.device,
) -> torch.Tensor:
    """Collect representation gradients for a single objective.

    Returns G of shape [n_total_samples, hidden_dim].
    """
    model.eval()
    if hasattr(model, "config") and hasattr(model.config, "use_cache"):
        old_use_cache = model.config.use_cache
        model.config.use_cache = False
    else:
        old_use_cache = None

    sample_grads: list[torch.Tensor] = []
    for i, batch in enumerate(dataloader):
        if i >= n_batches:
            break
        rep_grad = _capture_rep_grad(model, loss_fn, batch, device)
        sample_grads.append(rep_grad.mean(dim=1).cpu())  # [batch, hidden_dim]

    if old_use_cache is not None:
        model.config.use_cache = old_use_cache

    return torch.cat(sample_grads, dim=0)


def collect_rep_gradients(
    model: nn.Module,
    loss_fn_a: callable,
    loss_fn_b: callable,
    dataloader,
    n_batches: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Collect representation gradients for two objectives.

    Returns (G_a, G_b), each [n_total_samples, hidden_dim].
    """
    model.eval()
    # Disable KV cache for causal models (Mamba, RWKV) during gradient capture
    if hasattr(model, "config") and hasattr(model.config, "use_cache"):
        old_use_cache = model.config.use_cache
        model.config.use_cache = False
    else:
        old_use_cache = None

    sample_grads_a: list[torch.Tensor] = []
    sample_grads_b: list[torch.Tensor] = []

    for i, batch in enumerate(dataloader):
        if i >= n_batches:
            break

        rep_grad_a = _capture_rep_grad(model, loss_fn_a, batch, device)
        sample_grads_a.append(rep_grad_a.mean(dim=1).cpu())  # [batch, 768]

        rep_grad_b = _capture_rep_grad(model, loss_fn_b, batch, device)
        sample_grads_b.append(rep_grad_b.mean(dim=1).cpu())  # [batch, 768]

    # Restore use_cache setting
    if old_use_cache is not None:
        model.config.use_cache = old_use_cache

    return torch.cat(sample_grads_a, dim=0), torch.cat(sample_grads_b, dim=0)


# ---------------------------------------------------------------------------
# Compute metrics from gradient matrices
# ---------------------------------------------------------------------------


def compute_metrics_from_grads(
    G_a: torch.Tensor, G_b: torch.Tensor,
) -> dict[str, float]:
    """Compute all distance metrics from pre-collected gradient matrices.

    Args:
        G_a: Gradient matrix for objective A, [n_samples, hidden_dim].
        G_b: Gradient matrix for objective B, [n_samples, hidden_dim].

    Returns dict mapping metric name -> distance value (higher = more different).
    """
    mean_a = G_a.mean(dim=0)
    mean_b = G_b.mean(dim=0)

    results = {}

    # Cosine dissimilarity at 768, 128, 32 dims (primary)
    results["cosine_768"] = _cosine_dissim(mean_a, mean_b)
    for proj_dim in [128, 32]:
        pa = _project_small(mean_a, proj_dim)
        pb = _project_small(mean_b, proj_dim)
        results[f"cosine_{proj_dim}"] = _cosine_dissim(pa, pb)

    # Pearson correlation (mean-centered cosine, supplementary)
    centered_a = mean_a - mean_a.mean()
    centered_b = mean_b - mean_b.mean()
    results["pearson_correlation"] = _cosine_dissim(centered_a, centered_b)

    # Diagonal Fisher at representation level: E[(dL/dh_i)^2] (secondary)
    fisher_a = (G_a ** 2).mean(dim=0)
    fisher_b = (G_b ** 2).mean(dim=0)
    results["fisher_rep_cosine"] = _cosine_dissim(fisher_a, fisher_b)

    # Procrustes distance on gradient matrices (supplementary)
    results["gradient_procrustes"] = compute_procrustes(G_a.numpy(), G_b.numpy())

    return results


# ---------------------------------------------------------------------------
# Convenience: collect + compute in one call
# ---------------------------------------------------------------------------


def compute_all_distance_metrics(
    model: nn.Module,
    loss_fn_a: callable,
    loss_fn_b: callable,
    dataloader,
    n_batches: int = 2000,
    device: torch.device = torch.device("cuda"),
) -> dict:
    """Collect gradients and compute all distance metrics. Convenience wrapper."""
    G_a, G_b = collect_rep_gradients(model, loss_fn_a, loss_fn_b, dataloader, n_batches, device)
    return compute_metrics_from_grads(G_a, G_b)


def _cosine_dissim(a: torch.Tensor, b: torch.Tensor) -> float:
    """1 - cosine similarity. Returns 0 for identical, 2 for opposite."""
    if a.norm() < 1e-12 or b.norm() < 1e-12:
        return 1.0
    return 1.0 - F.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0)).item()
