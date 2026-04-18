"""Five loss functions for Experiment 1B, all applied to the same corpus.

O1: Masked Language Modeling (MLM) — pretrained MLM head
O2: Next-Sentence Prediction (NSP) — pretrained NSP head from BertForPreTraining
O3: Span Denoising — contiguous span masking, reconstruction via pretrained MLM head
O4: SimCSE — contrastive dropout augmentation on [CLS] representations
O5: Barlow Twins — representation decorrelation across augmented views

All objectives use either the model's own pretrained heads or no heads at all.
No randomly initialized external parameters anywhere in the gradient path.

Each loss function is a callable: loss_fn(model, batch) -> scalar tensor.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


class CausalLMLoss:
    """O1c: Causal Language Modeling via the model's pretrained LM head.

    Next-token prediction: predict token[t+1] from tokens[0:t].
    Batch must contain 'input_ids' and 'attention_mask'.
    Labels are input_ids shifted right (handled by model or explicitly).
    """

    def __call__(self, model, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        input_ids = batch["input_ids"]
        outputs = model(
            input_ids=input_ids,
            attention_mask=batch["attention_mask"],
        )
        logits = outputs.logits  # [batch, seq_len, vocab_size]
        # Shift: predict token[t+1] from position t
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = input_ids[:, 1:].contiguous()
        # Mask out padding positions so they don't contribute to the loss
        shift_mask = batch["attention_mask"][:, 1:].contiguous()
        shift_labels[shift_mask == 0] = -100
        return F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            ignore_index=-100,
        )


class MLMLoss:
    """O1: Masked Language Modeling via the model's pretrained MLM head.

    Batch must contain 'mlm_labels' (original token ids at masked positions,
    -100 elsewhere). Uses 'mlm_input_ids' if present, else 'input_ids'.
    """

    def __call__(self, model, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        input_ids = batch.get("mlm_input_ids", batch["input_ids"])
        outputs = model(
            input_ids=input_ids,
            attention_mask=batch["attention_mask"],
        )
        # BertForPreTraining → prediction_logits; *ForMaskedLM → logits
        logits = getattr(outputs, "prediction_logits", getattr(outputs, "logits", None))
        return F.cross_entropy(
            logits.view(-1, logits.size(-1)),
            batch["mlm_labels"].view(-1),
            ignore_index=-100,
        )


class NSPLoss:
    """O2: Next-Sentence Prediction via the model's pretrained NSP head.

    Requires BertForPreTraining (has cls.seq_relationship pretrained jointly
    with MLM during original pretraining — NOT randomly initialized).
    Batch must contain 'nsp_labels' (0 = is_next, 1 = not_next).
    """

    def __call__(self, model, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        outputs = model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
        )
        logits = outputs.seq_relationship_logits
        return F.cross_entropy(logits, batch["nsp_labels"])


class SpanDenoisingLoss:
    """O3: Span denoising — predict tokens in masked spans via pretrained MLM head.

    Same prediction mechanism as MLM but with contiguous span masking.
    Uses 'span_input_ids' if present, else 'input_ids' (for per-objective DataLoaders).
    Batch must contain 'span_labels' (original token ids at span-masked positions).
    """

    def __call__(self, model, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        input_ids = batch.get("span_input_ids", batch["input_ids"])
        outputs = model(
            input_ids=input_ids,
            attention_mask=batch["attention_mask"],
        )
        logits = getattr(outputs, "prediction_logits", getattr(outputs, "logits", None))
        return F.cross_entropy(
            logits.view(-1, logits.size(-1)),
            batch["span_labels"].view(-1),
            ignore_index=-100,
        )


def _pool_hidden(hidden_states: tuple, attention_mask: torch.Tensor,
                  pool: str = "cls") -> torch.Tensor:
    """Pool last hidden state: 'cls' (position 0) or 'last_token' (last non-pad)."""
    h = hidden_states[-1]  # [batch, seq_len, hidden]
    if pool == "cls":
        return h[:, 0]
    # last_token: find last non-padding position per sample
    seq_lens = attention_mask.sum(dim=1) - 1  # [batch]
    return h[torch.arange(h.size(0), device=h.device), seq_lens]


class SimCSELoss:
    """O4: SimCSE contrastive loss with dropout augmentation.

    Pass the same input through the model twice with different dropout masks.
    Use NT-Xent loss on pooled representations. No external head.
    pool='cls' for encoders, 'last_token' for causal LMs.
    """

    def __init__(self, temperature: float = 0.05, pool: str = "cls"):
        self.temperature = temperature
        self.pool = pool

    def __call__(self, model, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        was_training = model.training
        model.train()  # Enable dropout for augmentation

        out1 = model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            output_hidden_states=True,
        )
        out2 = model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            output_hidden_states=True,
        )

        z1 = _pool_hidden(out1.hidden_states, batch["attention_mask"], self.pool).float()
        z2 = _pool_hidden(out2.hidden_states, batch["attention_mask"], self.pool).float()

        z1 = F.normalize(z1, dim=-1)
        z2 = F.normalize(z2, dim=-1)

        batch_size = z1.size(0)
        sim_matrix = z1 @ z2.T / self.temperature
        labels = torch.arange(batch_size, device=sim_matrix.device)

        if not was_training:
            model.eval()  # Restore eval mode if caller was in eval

        return F.cross_entropy(sim_matrix, labels)


def _off_diagonal(x: torch.Tensor) -> torch.Tensor:
    """Return a flattened view of the off-diagonal elements of a square matrix."""
    n = x.size(0)
    return x.flatten()[:-1].view(n - 1, n + 1)[:, 1:].flatten()


class BarlowTwinsLoss:
    """O5: Barlow Twins — representation decorrelation (Zbontar et al., 2021).

    Two augmented views (via dropout) are pushed toward identical diagonal
    cross-correlation and zero off-diagonal cross-correlation. No external head.
    pool='cls' for encoders, 'last_token' for causal LMs.
    """

    def __init__(self, lambd: float = 0.0051, pool: str = "cls"):
        self.lambd = lambd
        self.pool = pool

    def __call__(self, model, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        was_training = model.training
        model.train()  # Enable dropout for augmentation

        out1 = model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            output_hidden_states=True,
        )
        out2 = model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            output_hidden_states=True,
        )

        z1 = _pool_hidden(out1.hidden_states, batch["attention_mask"], self.pool).float()
        z2 = _pool_hidden(out2.hidden_states, batch["attention_mask"], self.pool).float()

        # Batch normalize along the batch dimension
        z1 = (z1 - z1.mean(dim=0)) / (z1.std(dim=0) + 1e-6)
        z2 = (z2 - z2.mean(dim=0)) / (z2.std(dim=0) + 1e-6)

        # Cross-correlation matrix (hidden_dim x hidden_dim)
        c = z1.T @ z2 / z1.size(0)

        on_diag = torch.diagonal(c).add_(-1).pow_(2).sum()
        off_diag = _off_diagonal(c).pow_(2).sum()

        if not was_training:
            model.eval()

        return on_diag + self.lambd * off_diag


class CausalSpanDenoisingLoss:
    """O3c: Span denoising for causal LMs — predict tokens in masked spans.

    Same as CausalLMLoss but with contiguous span masking applied.
    Uses 'span_input_ids' if present, else 'input_ids'.
    Uses 'span_labels' for targets (-100 for non-span positions).
    """

    def __call__(self, model, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        input_ids = batch.get("span_input_ids", batch["input_ids"])
        labels = batch.get("span_labels", batch["input_ids"])
        outputs = model(
            input_ids=input_ids,
            attention_mask=batch["attention_mask"],
        )
        logits = outputs.logits
        # Shift for causal prediction
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = labels[:, 1:].contiguous()
        # Mask out padding positions
        shift_mask = batch["attention_mask"][:, 1:].contiguous()
        shift_labels[shift_mask == 0] = -100
        return F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            ignore_index=-100,
        )


# Objective registries — separate for encoder (MLM-based) and causal LM models
OBJECTIVES = {
    "o1_mlm": MLMLoss,
    "o2_nsp": NSPLoss,
    "o3_span_denoise": SpanDenoisingLoss,
    "o4_simcse": SimCSELoss,
    "o5_barlow_twins": BarlowTwinsLoss,
}

CAUSAL_OBJECTIVES = {
    "o1_causal_lm": CausalLMLoss,
    "o3_causal_span": CausalSpanDenoisingLoss,
    "o4_simcse": lambda: SimCSELoss(pool="last_token"),
    "o5_barlow_twins": lambda: BarlowTwinsLoss(pool="last_token"),
}
