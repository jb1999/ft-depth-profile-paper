"""Configuration loading and path management."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml

# Paths configurable via environment variables with sensible defaults.
# FT_DATA_DIR: where prepared corpus is stored (default: ./data)
# FT_RESULTS_DIR: where experiment results are saved (default: ./results)
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_ROOT = Path(os.environ.get("FT_DATA_DIR", PROJECT_ROOT / "data"))
RESULTS_ROOT = Path(os.environ.get("FT_RESULTS_DIR", PROJECT_ROOT / "results"))


@dataclass
class ExperimentConfig:
    """Configuration for a single experiment run."""

    experiment: str  # "1b", "1d"
    model_name: str  # "bert-base", "roberta-base", etc.
    objective: str = ""  # "o1_mlm", "o2_nsp", etc. (for 1B)
    optimizer_condition: str = "standard"  # "standard", "uniform_lr", "lora", "frozen_ln", "frozen_interior"
    device: str = "cuda"
    seed: int = 42
    batch_size: int = 32
    num_epochs: int = 3
    learning_rate: float = 2e-5
    max_seq_length: int = 128
    n_probe_samples: int = 1000
    extra: dict = field(default_factory=dict)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ExperimentConfig":
        with open(path) as f:
            data = yaml.safe_load(f)
        return cls(**data)

    def results_dir(self) -> Path:
        """Path for saving results: <results_root>/exp1b/<model>/<objective>/<condition>/"""
        parts = [self.experiment, self.model_name]
        if self.objective:
            parts.append(self.objective)
        parts.append(self.optimizer_condition)

        d = RESULTS_ROOT / "/".join(parts)
        d.mkdir(parents=True, exist_ok=True)
        return d

    def log_dir(self) -> Path:
        """Path for logs: <results_root>/logs/<experiment>/"""
        d = RESULTS_ROOT / "logs" / self.experiment
        d.mkdir(parents=True, exist_ok=True)
        return d
