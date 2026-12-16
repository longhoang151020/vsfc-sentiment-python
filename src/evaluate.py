"""Tính độ đo và chạy một epoch huấn luyện hoặc đánh giá."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Iterable, Sequence

import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from .datasets import Batch


@dataclass
class EpochResult:
    loss: float
    acc: float
    f1: float
    preds: list[int] = field(default_factory=list, repr=False)
    gold: list[int] = field(default_factory=list, repr=False)

    def summary(self) -> dict[str, float]:
        return {k: v for k, v in asdict(self).items() if k not in ("preds", "gold")}


def run_epoch(model: nn.Module, loader: Iterable[Batch], criterion: nn.Module, device: torch.device,
              optimizer: torch.optim.Optimizer | None = None, clip: float = 1.0) -> EpochResult:
    """Có optimizer thì huấn luyện, không có thì chỉ đánh giá."""
    train_mode = optimizer is not None
    model.train(train_mode)
    total, preds, gold = 0.0, [], []
    with torch.set_grad_enabled(train_mode):
        for x, lengths, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x, lengths)
            loss = criterion(logits, y)
            if optimizer is not None:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), clip)
                optimizer.step()
            total += loss.item() * len(y)
            preds += logits.argmax(1).tolist()
            gold += y.tolist()
    return EpochResult(total / len(gold), accuracy_score(gold, preds), f1_score(gold, preds, average="macro"), preds, gold)


def report(gold: Sequence[int], preds: Sequence[int], labels: Sequence[str]) -> dict:
    return {
        "report": classification_report(gold, preds, target_names=list(labels), output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(gold, preds).tolist(),
    }
