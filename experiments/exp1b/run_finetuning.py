"""Experiment 1B: Fine-tune a model under one objective x one optimizer condition.

Saves pre/post representations at 7 relative depths on the probe set.
Computes delta-CKA, Procrustes, RSA at each depth and fits locality gradient slope.

Usage:
    uv run python -m experiments.exp1b.run_finetuning \
        --model bert-base \
        --objective o3_span_denoise \
        --condition standard \
        --device cuda \
        --data_dir ./data/corpus
"""

from __future__ import annotations

import argparse
import json
import re
from contextlib import nullcontext
from datetime import datetime

import numpy as np
import torch
from tqdm import tqdm

from src.data.objectives import create_dataloader
from src.metrics.similarity import compute_delta
from src.models.loader import (
    ModelBundle,
    extract_representations,
    load_model,
)
from src.objectives.losses import CAUSAL_OBJECTIVES, OBJECTIVES
from src.probes.probe_data import get_flat_probe_inputs
from src.utils.config import RESULTS_ROOT
from src.utils.seeding import seed_everything

OPTIMIZER_CONDITIONS = {
    "standard": {
        "description": "Standard AdamW with linear warmup and layer-wise LR decay",
        "use_lora": False,
        "freeze_layernorm": False,
        "freeze_interior": False,
        "uniform_lr": False,
    },
    "uniform_lr": {
        "description": "Uniform LR across all layers — no layer-wise decay",
        "use_lora": False,
        "freeze_layernorm": False,
        "freeze_interior": False,
        "uniform_lr": True,
    },
    "lora": {
        "description": "LoRA adapters at every layer, equal rank",
        "use_lora": True,
        "lora_rank": 8,
        "freeze_layernorm": False,
        "freeze_interior": False,
        "uniform_lr": True,
    },
    "frozen_ln": {
        "description": "Layer-norm frozen, other parameters uniform LR",
        "use_lora": False,
        "freeze_layernorm": True,
        "freeze_interior": False,
        "uniform_lr": True,
    },
    "frozen_interior": {
        "description": "Bottom 50% of layers frozen",
        "use_lora": False,
        "freeze_layernorm": False,
        "freeze_interior": True,
        "uniform_lr": False,
    },
    "equal_step": {
        "description": "Per-layer trust-ratio: updates rescaled so ||ΔW||/||W|| matched across layers",
        "use_lora": False,
        "freeze_layernorm": False,
        "freeze_interior": False,
        "uniform_lr": True,
        "equal_step": True,
        "trust_ratio": 1e-3,
    },
}


def setup_optimizer(
    model: torch.nn.Module,
    condition: dict,
    lr: float = 2e-5,
    num_layers: int = 12,
) -> torch.optim.Optimizer:
    """Configure optimizer based on the experimental condition."""
    if condition.get("freeze_layernorm"):
        # Covers BERT (LayerNorm), Mamba (norm, norm_f), RWKV (ln_out, ln1, ln2), GPT-2 (ln_1, ln_2, ln_f)
        norm_patterns = ("LayerNorm", "layer_norm", "norm_f", "norm.", "ln_out", "ln1", "ln2", "ln_1", "ln_2", "ln_f")
        for name, param in model.named_parameters():
            if any(p in name for p in norm_patterns):
                param.requires_grad = False

    if condition.get("freeze_interior"):
        cutoff = num_layers // 2
        for name, param in model.named_parameters():
            for i in range(cutoff):
                if f"layer.{i}." in name or f"layers.{i}." in name or f"blocks.{i}." in name or f".h.{i}." in name:
                    param.requires_grad = False

    trainable = [p for p in model.parameters() if p.requires_grad]

    if condition.get("uniform_lr"):
        return torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01, foreach=False)
    else:
        return _layerwise_lr_optimizer(model, lr, num_layers)


def _layerwise_lr_optimizer(
    model: torch.nn.Module, base_lr: float, num_layers: int, decay: float = 0.95
) -> torch.optim.Optimizer:
    """AdamW with exponential LR decay from top to bottom layers."""
    param_groups = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        layer_idx = _extract_layer_index(name, num_layers)
        lr_scale = decay ** (num_layers - layer_idx)
        param_groups.append({"params": [param], "lr": base_lr * lr_scale})
    return torch.optim.AdamW(param_groups, weight_decay=0.01, foreach=False)


def _extract_layer_index(name: str, num_layers: int) -> int:
    """Extract layer index from parameter name."""
    match = (re.search(r"layer\.(\d+)\.", name)
             or re.search(r"layers\.(\d+)\.", name)
             or re.search(r"blocks\.(\d+)\.", name)
             or re.search(r"\.h\.(\d+)\.", name))
    if match:
        return int(match.group(1))
    if "embedding" in name.lower():
        return 0
    return num_layers


def setup_lora(model: torch.nn.Module, rank: int = 8, architecture: str = "transformer_encoder",
               model_name: str = ""):
    """Apply LoRA adapters to projection layers."""
    from peft import LoraConfig, get_peft_model

    if architecture == "ssm":
        # Mamba: mixer projections (PEFT blocks out_proj and conv1d for Mamba)
        target_modules = ["in_proj", "x_proj", "dt_proj"]
    elif architecture == "rnn":
        # RWKV: attention-like projections
        target_modules = ["key", "value", "receptance", "output"]
    elif architecture == "transformer_decoder":
        if model_name == "gpt2-medium":
            # GPT-2: Conv1D attention + MLP projections
            target_modules = ["c_attn", "c_proj", "c_fc"]
        elif model_name in ("pythia-160m", "pythia-1.4b", "pythia-2.8b", "pythia-6.9b"):
            # GPT-NeoX: fused QKV + dense
            target_modules = ["query_key_value", "dense"]
        elif model_name in ("opt-125m", "opt-1.3b", "opt-2.7b", "opt-6.7b"):
            # OPT: separate Q/K/V/O projections
            target_modules = ["q_proj", "k_proj", "v_proj", "out_proj"]
        elif model_name == "codegen-350m":
            # CodeGen: fused qkv_proj + out_proj (attn); fc_in/fc_out (MLP)
            target_modules = ["qkv_proj", "out_proj", "fc_in", "fc_out"]
        else:
            # Generic decoder fallback
            target_modules = ["q_proj", "k_proj", "v_proj", "out_proj"]
    else:
        # BERT/RoBERTa: standard attention
        target_modules = ["query", "key", "value", "dense"]

    config = LoraConfig(
        r=rank,
        lora_alpha=16,
        target_modules=target_modules,
        lora_dropout=0.1,
        bias="none",
    )
    return get_peft_model(model, config)


def build_layer_groups(
    model: torch.nn.Module, num_layers: int
) -> dict[int, list[tuple[str, torch.nn.Parameter]]]:
    """Group trainable named parameters by layer index for per-layer update normalization."""
    groups: dict[int, list[tuple[str, torch.nn.Parameter]]] = {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        idx = _extract_layer_index(name, num_layers)
        groups.setdefault(idx, []).append((name, param))
    return groups


def equal_step_rescale(
    layer_groups: dict[int, list[tuple[str, torch.nn.Parameter]]],
    snapshots: dict[int, list[torch.Tensor]],
    trust_ratio: float,
) -> None:
    """Rescale the post-step update of each layer group so ||ΔW||/||W|| == trust_ratio.

    Called AFTER optimizer.step(). Uses the pre-step snapshot to compute the
    actual update, its norm, and the weight norm, then rewrites p.data so the
    per-layer relative step size matches the target.
    """
    for idx, params in layer_groups.items():
        u_sq = 0.0
        w_sq = 0.0
        for (_, p), p_old in zip(params, snapshots[idx]):
            u = p.data - p_old
            u_sq += float((u * u).sum().item())
            w_sq += float((p_old * p_old).sum().item())
        u_norm = (u_sq ** 0.5) + 1e-12
        w_norm = (w_sq ** 0.5) + 1e-12
        scale = (trust_ratio * w_norm) / u_norm
        for (_, p), p_old in zip(params, snapshots[idx]):
            p.data.copy_(p_old + (p.data - p_old) * scale)


def compute_locality_gradient(
    pre_reps: dict[float, torch.Tensor],
    post_reps: dict[float, torch.Tensor],
    probe_inputs: dict[str, torch.Tensor],
) -> dict:
    """Compute delta-CKA (and Procrustes, RSA) at each depth. Fit slope."""
    depths = sorted(pre_reps.keys())
    deltas: dict[str, list[float]] = {"cka": [], "procrustes": [], "rsa": []}

    for depth in depths:
        pre_t = pre_reps[depth]   # [290, seq_len, 768]
        post_t = post_reps[depth]
        # Use attention mask from probe inputs to exclude padding
        mask = probe_inputs["attention_mask"].cpu()  # [290, seq_len]
        mask_3d = mask.unsqueeze(-1).float()  # [290, seq_len, 1]
        pre = (pre_t * mask_3d).sum(dim=1) / mask_3d.sum(dim=1)   # [290, 768]
        post = (post_t * mask_3d).sum(dim=1) / mask_3d.sum(dim=1)  # [290, 768]
        pre = pre.numpy()
        post = post.numpy()

        for method in ("cka", "procrustes", "rsa"):
            deltas[method].append(compute_delta(pre, post, method))

    slopes = {}
    intercepts = {}
    for method in ("cka", "procrustes", "rsa"):
        coeffs = np.polyfit(depths, deltas[method], 1)
        slopes[method] = float(coeffs[0])
        intercepts[method] = float(coeffs[1])

    return {
        "depths": depths,
        "deltas": {k: [float(v) for v in vals] for k, vals in deltas.items()},
        "slopes": slopes,
        "intercepts": intercepts,
    }


def run_finetuning(args):
    seed_everything(args.seed)

    condition = OPTIMIZER_CONDITIONS[args.condition]

    print(f"Experiment 1B: {args.model} / {args.objective} / {args.condition}")
    print(f"  Condition: {condition['description']}")

    # Load model
    bundle = load_model(args.model, device=args.device, for_training=True,
                        dtype=args.dtype, gradient_checkpointing=args.gradient_checkpointing)
    model = bundle.model

    # Apply LoRA if needed
    if condition.get("use_lora"):
        model = setup_lora(model, rank=condition.get("lora_rank", 8), architecture=bundle.architecture,
                          model_name=bundle.model_name)
        model = model.to(bundle.device)

    # Load training data
    print("Loading training data...")
    dataloader = create_dataloader(
        objective=args.objective,
        tokenizer=bundle.tokenizer,
        corpus_path=args.data_dir,
        batch_size=args.batch_size,
        max_length=args.max_length,
        split="train",
    )

    # Load probe inputs for representation extraction
    print("Loading probe set...")
    probe_inputs = get_flat_probe_inputs(bundle.tokenizer, bundle.device, max_length=64)

    # Load wiki probes if corpus path provided
    wiki_probes = None
    if args.data_dir:
        try:
            from src.probes.probe_data import get_wikipedia_probe_inputs
            wiki_probes = get_wikipedia_probe_inputs(
                bundle.tokenizer, bundle.device, args.data_dir,
                n_samples=290, max_length=64,
            )
            print(f"  Wiki probes loaded: {wiki_probes['input_ids'].shape}")
        except Exception as e:
            print(f"  Wiki probes skipped: {e}")

    # Extract PRE fine-tuning representations
    print("Extracting pre-fine-tuning representations...")
    model.eval()
    pre_reps = extract_representations(bundle, probe_inputs, batch_size=args.rep_batch_size)
    pre_reps_wiki = extract_representations(bundle, wiki_probes, batch_size=args.rep_batch_size) if wiki_probes is not None else None

    # Setup optimizer
    optimizer = setup_optimizer(model, condition, lr=args.lr, num_layers=bundle.num_layers)

    # Fine-tune — pick the right objective registry
    is_causal = bundle.architecture in ("ssm", "rnn", "transformer_decoder")
    if args.objective in CAUSAL_OBJECTIVES and is_causal:
        obj_factory = CAUSAL_OBJECTIVES[args.objective]
        loss_fn = obj_factory() if callable(obj_factory) else obj_factory
    else:
        loss_fn = OBJECTIVES[args.objective]()
    if hasattr(loss_fn, "to"):
        loss_fn.to(args.device)

    # Disable KV cache for causal models during training
    if hasattr(model, "config") and hasattr(model.config, "use_cache"):
        model.config.use_cache = False

    max_steps = args.max_steps if args.max_steps > 0 else None
    grad_accum = args.gradient_accumulation_steps
    step_info = f", max_steps={max_steps}" if max_steps else ""
    if grad_accum > 1:
        step_info += f", grad_accum={grad_accum} (effective_batch={args.batch_size * grad_accum})"
    print(f"Fine-tuning for {args.epochs} epochs{step_info}...")

    # Equal-step condition: build persistent layer grouping for post-step rescaling
    use_equal_step = condition.get("equal_step", False)
    layer_groups = build_layer_groups(model, bundle.num_layers) if use_equal_step else None
    trust_ratio = condition.get("trust_ratio", 1e-3)

    use_amp = args.dtype == "bf16"
    amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if use_amp else nullcontext()

    def _optimizer_step():
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        if use_equal_step:
            snapshots = {
                idx: [p.data.clone() for _, p in params]
                for idx, params in layer_groups.items()
            }
            optimizer.step()
            equal_step_rescale(layer_groups, snapshots, trust_ratio)
        else:
            optimizer.step()
        optimizer.zero_grad()

    model.train()
    training_losses = []
    n_steps = 0  # total optimizer steps across all epochs
    for epoch in range(args.epochs):
        if max_steps and n_steps >= max_steps:
            break
        epoch_loss = 0.0
        epoch_opt_steps = 0
        micro_step = 0   # micro-batches since last optimizer step
        optimizer.zero_grad()
        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{args.epochs}")
        for batch in pbar:
            if max_steps and n_steps >= max_steps:
                break
            batch = {k: v.to(args.device) for k, v in batch.items()}
            with amp_ctx:
                loss = loss_fn(model, batch)
            (loss / grad_accum).backward()
            micro_step += 1

            if micro_step % grad_accum == 0:
                _optimizer_step()
                epoch_loss += loss.item()
                n_steps += 1
                epoch_opt_steps += 1
                micro_step = 0
                pbar.set_postfix(loss=f"{loss.item():.4f}")

        # Flush any remaining partial accumulation window at end of epoch
        if micro_step > 0 and (max_steps is None or n_steps < max_steps):
            _optimizer_step()
            epoch_loss += loss.item()
            n_steps += 1
            epoch_opt_steps += 1

        avg_loss = epoch_loss / max(epoch_opt_steps, 1)
        training_losses.append(avg_loss)
        print(f"  Epoch {epoch+1}: avg_loss={avg_loss:.4f} ({epoch_opt_steps} optimizer steps, {n_steps} total)")

    # Extract POST fine-tuning representations
    print("Extracting post-fine-tuning representations...")
    model.eval()
    post_bundle = ModelBundle(
        model=model,
        tokenizer=bundle.tokenizer,
        num_layers=bundle.num_layers,
        model_name=bundle.model_name,
        architecture=bundle.architecture,
        device=bundle.device,
    )
    post_reps = extract_representations(post_bundle, probe_inputs, batch_size=args.rep_batch_size)

    # Also extract wiki probe representations if available
    post_reps_wiki = extract_representations(post_bundle, wiki_probes, batch_size=args.rep_batch_size) if wiki_probes is not None else None

    # Compute locality gradient
    print("Computing locality gradient...")
    gradient_results = compute_locality_gradient(pre_reps, post_reps, probe_inputs)

    # Compute wiki-probe locality gradient if available
    wiki_gradient_results = None
    if pre_reps_wiki is not None and post_reps_wiki is not None:
        print("Computing wiki-probe locality gradient...")
        wiki_gradient_results = compute_locality_gradient(pre_reps_wiki, post_reps_wiki, wiki_probes)

    # Save results
    results = {
        "model": args.model,
        "objective": args.objective,
        "condition": args.condition,
        "condition_description": condition["description"],
        "timestamp": datetime.now().isoformat(),
        "seed": args.seed,
        "epochs": args.epochs,
        "learning_rate": args.lr,
        "batch_size": args.batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "effective_batch_size": args.batch_size * args.gradient_accumulation_steps,
        "training_losses": training_losses,
        **gradient_results,
    }

    # Use seed-specific subdir for non-default seeds to avoid overwriting
    if args.seed != 42:
        out_dir = RESULTS_ROOT / "exp1b" / args.model / args.objective / args.condition / f"seed_{args.seed}"
    else:
        out_dir = RESULTS_ROOT / "exp1b" / args.model / args.objective / args.condition
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "locality_gradient.json"

    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nResults saved to: {out_path}")
    print(f"Slopes — CKA: {gradient_results['slopes']['cka']:.4f}, "
          f"Procrustes: {gradient_results['slopes']['procrustes']:.4f}, "
          f"RSA: {gradient_results['slopes']['rsa']:.4f}")

    # Save wiki-probe results if computed
    if wiki_gradient_results is not None:
        wiki_path = out_dir / "wiki_locality_gradient.json"
        wiki_results = {**results, **wiki_gradient_results, "probe_set": "wikipedia"}
        with open(wiki_path, "w") as f:
            json.dump(wiki_results, f, indent=2)
        print(f"Wiki slopes — CKA: {wiki_gradient_results['slopes']['cka']:.4f}, "
              f"Procrustes: {wiki_gradient_results['slopes']['procrustes']:.4f}")

    # Save pre/post representations for further analysis
    reps_dir = out_dir / "representations"
    reps_dir.mkdir(exist_ok=True)
    for depth in gradient_results["depths"]:
        torch.save(pre_reps[depth], reps_dir / f"pre_depth_{depth:.2f}.pt")
        torch.save(post_reps[depth], reps_dir / f"post_depth_{depth:.2f}.pt")


def main():
    parser = argparse.ArgumentParser()
    all_objectives = sorted(set(OBJECTIVES.keys()) | set(CAUSAL_OBJECTIVES.keys()))
    all_models = ["bert-base", "roberta-base", "bert-large", "mamba-130m", "rwkv-169m",
                   "gpt2-medium", "pythia-160m", "opt-125m", "codegen-350m",
                   "opt-1.3b", "pythia-1.4b", "opt-2.7b", "pythia-2.8b",
                   "opt-6.7b", "pythia-6.9b"]
    parser.add_argument("--model", default="bert-base", choices=all_models)
    parser.add_argument("--objective", required=True, choices=all_objectives)
    parser.add_argument("--condition", default="standard", choices=list(OPTIMIZER_CONDITIONS.keys()))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--max_steps", type=int, default=0, help="Max total optimizer steps across all epochs (0 = run to completion)")
    parser.add_argument("--max_length", type=int, default=128)
    parser.add_argument("--data_dir", type=str, required=True, help="Path to prepared corpus")
    parser.add_argument("--dtype", default="fp32", choices=["fp32", "bf16"],
                        help="Weight dtype. Use bf16 for 1B+ models to save memory.")
    parser.add_argument("--gradient_checkpointing", action="store_true",
                        help="Enable gradient checkpointing (saves memory, slower).")
    parser.add_argument("--rep_batch_size", type=int, default=0,
                        help="Batch size for representation extraction (0 = all at once). Use 32-64 for large models.")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1,
                        help="Gradient accumulation steps. Effective batch = batch_size * this value.")
    args = parser.parse_args()

    run_finetuning(args)


if __name__ == "__main__":
    main()
