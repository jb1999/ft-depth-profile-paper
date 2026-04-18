# Decomposing the Depth Profile of Fine-Tuning

Reproducibility code for the paper **"Decomposing the Depth Profile of Fine-Tuning"** by Jayadev Billa.

This repository contains the code and reference results for all experiments in the paper:
- **Exp 1B** (fine-tuning locality gradient): 240 fine-tuning runs across 15 models in 4 architecture families, including 14 scale verification runs at 1.3B–6.9B parameter scale.
- **Exp 1D** (causal concept editing): LEACE erasure for 3 concepts × 12 layers + 5-task behavioral battery on BERT-base.

## Key finding

Representational change during fine-tuning concentrates in output-proximal layers in 189 of 190 standard-training runs across encoder transformers, decoder transformers, state-space models, and RNNs. A per-layer trust-ratio control (equal-step) reveals selective persistence of the profile under update-magnitude equalization, indicating the depth profile is a composite phenomenon whose components have different dependence on gradient-magnitude asymmetry. The pattern depends on both architectural block structure (sequential vs parallel residual blocks) and objective family (causal-LM vs contrastive).

## Quick start

```bash
git clone <repo-url>
cd ft-depth-profile-paper
uv sync                       # base env
uv sync --extra causal        # optional — Mamba / RWKV support

bash scripts/reproduce.sh     # runs the full pipeline end-to-end
```

Reference JSON results are tracked in the repo under `results/`. After a successful rerun, compare:
```bash
uv run python scripts/compare_results.py --reference ./results --reproduced ./results --tol 0.05
```

## Experiments

### Experiment 1B — Fine-tuning depth profile

**Design**: 9 models × 4–5 objectives × 5–6 optimizer conditions + multi-seed replicates = **226 runs** (primary). An additional **14 scale verification runs** at 1.3B–6.9B confirm the locality gradient holds at scale (240 total).

| Model | Architecture | Layers | Block | Objectives | Runs |
|---|---|---|---|---|---|
| BERT-base | Transformer encoder | 12 | sequential | MLM, NSP, SpanDenoise, SimCSE, BarlowTwins | 37 |
| RoBERTa-base | Transformer encoder | 12 | sequential | MLM, SpanDenoise, SimCSE, BarlowTwins | 20 |
| BERT-large | Transformer encoder | 24 | sequential | MLM, NSP, SpanDenoise, SimCSE, BarlowTwins | 25 |
| GPT-2 medium | Transformer decoder | 24 | sequential | CausalLM, CausalSpan, SimCSE, BarlowTwins | 24 |
| OPT-125m | Transformer decoder | 12 | sequential | CausalLM, CausalSpan, SimCSE, BarlowTwins | 24 |
| Pythia-160m | Transformer decoder | 12 | parallel | CausalLM, CausalSpan, SimCSE, BarlowTwins | 32 |
| CodeGen-350M | Transformer decoder | 20 | parallel | CausalLM, CausalSpan, SimCSE, BarlowTwins | 24 |
| Mamba-130m | SSM | 24 | — | CausalLM, CausalSpan, SimCSE, BarlowTwins | 20 |
| RWKV-4-169m | RNN | 12 | — | CausalLM, CausalSpan, SimCSE, BarlowTwins | 20 |

**Scale verification** (14 additional runs, use `--dtype bf16 --gradient_checkpointing`):

| Model | Architecture | Layers | Objectives | Condition | Notes |
|---|---|---|---|---|---|
| OPT-1.3B | Transformer decoder | 24 | CausalLM, SimCSE | standard, equal_step | full fine-tuning |
| Pythia-1.4B | Transformer decoder | 24 | CausalLM, SimCSE | standard, equal_step | full fine-tuning |
| OPT-2.7B | Transformer decoder | 32 | CausalLM, SimCSE | lora | rank-8 LoRA |
| Pythia-2.8B | Transformer decoder | 32 | CausalLM, SimCSE | lora | rank-8 LoRA |
| OPT-6.7B | Transformer decoder | 32 | CausalLM, SimCSE | lora | rank-8 LoRA |
| Pythia-6.9B | Transformer decoder | 32 | CausalLM, SimCSE | lora | rank-8 LoRA |

Equal-step at 1.3B/1.4B uses `--gradient_accumulation_steps 4 --max_steps 15625` to maintain the same total optimizer steps as the primary 125m runs.

**Optimizer conditions**: `standard` (layer-wise LR decay), `uniform_lr`, `lora`, `frozen_ln`, `frozen_interior`, `equal_step` (per-layer trust-ratio). Equal-step is run only on the 5 models used for the block-type analysis (BERT-base, GPT-2, OPT, Pythia, CodeGen).

**Step-by-step**:
Encoders (BERT-base, RoBERTa, BERT-large) use **3 epochs**; decoders, SSMs, and RNNs use **1 epoch**. Equal-step and variance runs are all 1 epoch. The pipeline splits main runs across two job files accordingly.

```bash
# 1. Preregister objective distances (must precede fine-tuning)
uv run python -m experiments.exp1b.compute_objective_distance \
    --model bert-base --device cuda --data_dir ./data/corpus

# 2. Fine-tune a single cell (encoder = 3 epochs; decoder/SSM/RNN = 1 epoch)
uv run python -m experiments.exp1b.run_finetuning \
    --model bert-base --objective o1_mlm --condition standard \
    --device cuda --epochs 3 --data_dir ./data/corpus

# For 1.3B+ models, add --dtype bf16 --gradient_checkpointing:
uv run python -m experiments.exp1b.run_finetuning \
    --model opt-1.3b --objective o1_causal_lm --condition standard \
    --device cuda --epochs 1 --dtype bf16 --gradient_checkpointing

# For LoRA at 2.7B+, use --condition lora (rank-8, same LoRA targets as primary runs):
uv run python -m experiments.exp1b.run_finetuning \
    --model opt-2.7b --objective o1_causal_lm --condition lora \
    --device cuda --epochs 1 --dtype bf16 --gradient_checkpointing

# 3. Run all jobs (restartable — skips completed runs)
FT_EPOCHS=3 bash scripts/run_jobs.sh jobs/main_runs_encoder.txt      #  70 encoder runs (3 epochs)
FT_EPOCHS=1 bash scripts/run_jobs.sh jobs/main_runs_decoder.txt      # 120 decoder/SSM/RNN runs (1 epoch)
FT_EPOCHS=1 bash scripts/run_jobs.sh jobs/equal_step_runs.txt        #  20 equal-step runs
FT_EPOCHS=1 bash scripts/run_jobs.sh jobs/variance_runs.txt          #  16 seed replicates
FT_EPOCHS=1 bash scripts/run_jobs.sh jobs/scale_verification_runs.txt #  14 scale verification runs

# 4. Reproduce paper numbers (regression test against every numerical claim)
uv run python -m experiments.exp1b.analyze --all
```

**Key CLI flags** for `run_finetuning.py`:

| Flag | Default | Description |
|---|---|---|
| `--dtype {fp32,bf16}` | `fp32` | Training precision. Primary runs use fp32; scale runs (1.3B+) use bf16. |
| `--gradient_checkpointing` | off | Trade compute for memory; required at 1.3B+ on 24 GB. |
| `--gradient_accumulation_steps N` | `1` | Accumulate gradients over N steps before an optimizer update. Equal-step at 1.3B uses `4`. |
| `--batch_size N` | `16` | Per-step batch size. Scale runs use `8`. |
| `--rep_batch_size N` | `0` | Batch size for representation extraction (0 = full). Set to 32–64 for large models. |
| `--max_steps N` | `0` | Total optimizer steps (0 = run to completion). Equal-step at 1.3B uses `15625`. |

**Expected**: `analyze.py --all` prints ~300 checks, all PASS within 3-5% tolerance. Sign-test 8/9 under gradient Procrustes (p ≈ 0.039), 9/9 under cosine-768 (p ≈ 0.004). Per-model Spearman ρ between objective distance and locality slope ranges from −0.20 (CodeGen) to +1.00 (RoBERTa, BERT-large).

### Experiment 1D — Causal concept editing

**Design**: LEACE linear concept erasure on BERT-base at each of 12 layers for 3 concepts (negation, sentiment, entailment), followed by a 5-task behavioral battery.

```bash
# 1. Prepare concept datasets (downloads from HuggingFace)
uv run python -m experiments.exp1d.prepare_data

# 2. Fit LEACE erasers (3 concepts × 12 layers = 36 erasers)
uv run python -m experiments.exp1d.fit_leace --device cuda

# 3. Run task battery (5 tasks × 3 concepts × 12 layers + controls)
uv run python -m experiments.exp1d.task_battery --device cuda

# 4. Bridge analysis (correlate 1B plasticity with 1D causal effects)
uv run python -m experiments.exp1d.bridge_analysis
```

**Expected**: 8 of 11 specificity checks pass. Δ_C monotonically increases with depth for all 3 concepts. Plasticity-causal coupling ρ ≈ 0.9 (before depth adjustment).

## Reproducibility notes

- **Reference results** are tracked in `results/` as JSON (≈ 2 MB). Representation tensors and model checkpoints are not tracked.
- **Environment drift**: Reproducing the pipeline on different hardware or with different PyTorch / CUDA versions produces slopes within ~5% of the reference values. `compare_results.py` uses a 5% default tolerance.
- **Determinism**: All code uses seed 42; `torch.backends.cudnn.deterministic=True` is set in `src/utils/seeding.py`.

## Hardware requirements

- GPU with ≥ 24 GB VRAM (tested on RTX 4090, 3090 Ti, 3090).
- ≥ 50 GB disk space (models + corpus + representation tensors during training).
- ≥ 32 GB RAM.
- **Time estimate** (single 4090 GPU):
  - Objective distances: ~2–4 h per model × 9 = ~25 GPU-hours.
  - Fine-tuning: ~15–40 min per run × 226 primary runs = ~60–80 GPU-hours.
  - Scale verification: ~30–90 min per run × 14 runs = ~15–20 GPU-hours (bf16 + gradient checkpointing).
  - Full reproduction: ~100–120 GPU-hours single GPU, or ~40 hours distributed across 3 GPUs.

## Environment variables

| Variable | Default | Description |
|---|---|---|
| `FT_DATA_DIR` | `./data` | Root for corpus and downloaded datasets. Corpus expected at `$FT_DATA_DIR/corpus`. |
| `FT_RESULTS_DIR` | `./results` | Root for experiment outputs. |
| `FT_EPOCHS` | (from CLI) | Override epochs for `run_jobs.sh` batches. |
| `FT_BATCH_SIZE` | (from CLI) | Override batch size for `run_jobs.sh` batches. |

## Project structure

```
ft-depth-profile-paper/
├── src/                              # core library
│   ├── models/loader.py              # model loading + representation extraction
│   ├── objectives/losses.py          # 5 objectives + causal variants
│   ├── metrics/similarity.py         # CKA, Procrustes, RSA
│   ├── metrics/objective_distance.py # training-free gradient-based distance
│   ├── data/corpus.py                # Wikipedia corpus preparation
│   ├── data/objectives.py            # objective-specific DataLoaders
│   ├── probes/probe_data.py          # fixed 290-item probe set
│   └── utils/                        # config (env-var paths), seeding
├── experiments/
│   ├── exp1b/
│   │   ├── compute_objective_distance.py  # step 1: preregistration
│   │   ├── run_finetuning.py              # step 2: fine-tune + measure
│   │   └── analyze.py                     # step 3: reproduce paper numbers
│   └── exp1d/
│       ├── prepare_data.py           # step 1: download concept datasets
│       ├── fit_leace.py              # step 2: fit erasers
│       ├── task_battery.py           # step 3: behavioral evaluation
│       └── bridge_analysis.py        # step 4: 1B ↔ 1D correlation
├── scripts/
│   ├── reproduce.sh                  # orchestrates all steps
│   ├── run_jobs.sh                   # generic job runner (respects FT_* env)
│   └── compare_results.py            # diff reproduced vs reference JSONs
├── jobs/
│   ├── main_runs_encoder.txt         # 70 encoder runs  (3 epochs)
│   ├── main_runs_decoder.txt         # 120 decoder/SSM/RNN runs (1 epoch)
│   ├── equal_step_runs.txt           # 20 equal-step runs
│   ├── variance_runs.txt             # 16 seed-replicate runs
│   └── scale_verification_runs.txt   # 14 scale verification runs (1.3B–6.9B, bf16)
├── configs/example.yaml              # example ExperimentConfig
├── data/corpus/                      # Wikipedia corpus (HF arrow, ~114 MB)
├── results/                          # reference JSON outputs (tracked)
└── pyproject.toml
```

## Design principles

1. **Preregistration**: training-free objective distances are computed before fine-tuning.
2. **Triple-metric agreement**: every CKA result is cross-checked against Procrustes and RSA.
3. **No external heads**: every loss uses the model's pretrained head or no head — no randomly initialized parameters in the gradient path.
4. **Determinism**: fixed seed 42, fixed probe set, deterministic data loading.
5. **Restartable**: `run_jobs.sh` skips completed runs by checking for `locality_gradient.json`.

## Citation

```bibtex
@article{billa2026depth,
  title={Decomposing the Depth Profile of Fine-Tuning},
  author={Billa, Jayadev},
  year={2026},
}
```

## License

MIT — see `LICENSE`.
