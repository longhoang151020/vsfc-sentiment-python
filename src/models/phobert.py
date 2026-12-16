"""Nạp PhoBERT đã tinh chỉnh. Thư viện transformers chỉ được import khi cần."""
from __future__ import annotations

from pathlib import Path

import torch

from ..utils import retry


@retry(times=3, exceptions=(ConnectionError, TimeoutError))  # chỉ thử lại lỗi mạng, không thử lại khi thiếu file
def load_phobert(model_dir: str | Path, device: torch.device | str = "cpu"):
    """Trả về (model, tokenizer). Nếu chưa ghép file trọng số thì báo cách sửa."""
    model_dir = Path(model_dir)
    if not (model_dir / "model.safetensors").exists():
        if any(model_dir.glob("model.safetensors.gz.part*")):
            raise FileNotFoundError("chưa ghép trọng số PhoBERT: chạy `python scripts/model_parts.py merge`")
        raise FileNotFoundError(f"không thấy mô hình PhoBERT trong {model_dir}")
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=False)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device).eval()
    return model, tokenizer
