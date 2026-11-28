"""One training procedure for every neural model (image-only, metadata-only, fusion).

This follows the v1 baseline recipe exactly: seeding order, class-weighted
cross-entropy, AdamW, a seeded shuffling DataLoader, and early stopping on
selection-set macro-F1. With the v1 MLP on the original split and seed 42, it
reproduces ``artifacts/image_baseline`` (checked by
``scripts/run_baselines.py --check-v1``).

Models may take several input tensors: ``model(*inputs)``.
"""
from __future__ import annotations

from typing import Callable, Sequence

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.baselines.image_baseline import seed_everything

N_CLASSES = 7


def _tensors(inputs: Sequence[np.ndarray]) -> list[torch.Tensor]:
    return [torch.tensor(x, dtype=torch.float32) for x in inputs]


def train_classifier(make_model: Callable[[], nn.Module],
                     train_inputs: Sequence[np.ndarray], y_train: np.ndarray,
                     select_inputs: Sequence[np.ndarray], y_select: np.ndarray, *,
                     epochs: int = 100, batch_size: int = 128, lr: float = 1e-3,
                     weight_decay: float = 1e-4, patience: int = 12, seed: int = 42):
    """Train with early stopping on the selection set; return (best model, info)."""
    seed_everything(seed)  # before model construction, so the weight init is seeded too
    model = make_model()

    counts = np.bincount(y_train, minlength=N_CLASSES).astype(np.float32)
    if np.any(counts == 0):
        raise ValueError("Every class must occur in the training data")
    weights = len(y_train) / (N_CLASSES * counts)
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    loader = DataLoader(TensorDataset(*_tensors(train_inputs), torch.tensor(y_train, dtype=torch.long)),
                        batch_size=batch_size, shuffle=True, generator=torch.Generator().manual_seed(seed))
    select_tensors = _tensors(select_inputs)

    best, best_state, best_epoch, wait, history = -1.0, None, 0, 0, []
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for *xb, yb in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(*xb), yb)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(yb)
        model.eval()
        with torch.inference_mode():
            pred = model(*select_tensors).argmax(1).numpy()
        score = float(f1_score(y_select, pred, average="macro", zero_division=0))
        history.append({"epoch": epoch, "train_loss": total / len(y_train), "select_macro_f1": score})
        if score > best:
            best, best_epoch, wait = score, epoch, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    return model, {"best_epoch": best_epoch, "best_select_macro_f1": best,
                   "epochs_run": len(history), "history": history}


def predict_proba(model: nn.Module, inputs: Sequence[np.ndarray]) -> np.ndarray:
    model.eval()
    with torch.inference_mode():
        logits = model(*_tensors(inputs))
    return torch.softmax(logits.double(), dim=1).numpy()  # float64 so rows sum to 1 for calibration metrics
