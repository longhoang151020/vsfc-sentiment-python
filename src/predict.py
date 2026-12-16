"""Dự đoán cảm xúc cho câu mới từ dòng lệnh.

    python -m src.predict "thầy dạy rất nhiệt tình"
    python -m src.predict --model phobert "phòng học nóng, máy chiếu hay hỏng"
    python -m src.predict --file cau_hoi.txt --format csv > ket_qua.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, ClassVar, Iterable, Iterator, TextIO

import torch

from .datasets import batched, collate
from .paths import MODELS
from .preprocessing.clean import preprocess
from .utils import EvalMode, get_device, log


@dataclass(frozen=True)
class Prediction:
    text: str
    label: str
    prob: float

    def __str__(self) -> str:
        return f"{self.label:<9} {self.prob:6.2%}  {self.text}"


class Predictor(ABC):
    """Lớp cơ sở trừu tượng: mỗi mô hình chỉ cần cài predict_batch."""

    registry: ClassVar[dict[str, type["Predictor"]]] = {}
    labels: list[str]

    @classmethod
    def register(cls, name: str) -> Callable[[type["Predictor"]], type["Predictor"]]:
        """Decorator đăng ký lớp con vào bảng tra theo tên, dùng cho tham số --model."""

        def decorator(sub: type["Predictor"]) -> type["Predictor"]:
            cls.registry[name] = sub
            return sub

        return decorator

    @classmethod
    def create(cls, name: str, model_dir: Path | None = None) -> "Predictor":
        try:
            sub = cls.registry[name]
        except KeyError:
            raise ValueError(f"mô hình '{name}' không có; chọn một trong {sorted(cls.registry)}") from None
        return sub(model_dir or MODELS / name)

    @abstractmethod
    def predict_batch(self, texts: list[str]) -> list[Prediction]: ...

    def predict(self, texts: Iterable[str], batch_size: int = 64) -> Iterator[Prediction]:
        """Generator: đọc và dự đoán từng lô, nên xử lý được file rất dài mà không tốn bộ nhớ."""
        for batch in batched(texts, batch_size):
            yield from self.predict_batch(batch)

    def _to_predictions(self, texts: list[str], probs: torch.Tensor) -> list[Prediction]:
        conf, idx = probs.max(dim=-1)
        return [Prediction(t, self.labels[i], round(float(p), 6)) for t, i, p in zip(texts, idx.tolist(), conf)]


@Predictor.register("bilstm")
class BiLSTMPredictor(Predictor):
    def __init__(self, model_dir: Path) -> None:
        from .models.bilstm import load_bilstm

        self.device = get_device()
        self.model, self.vocab, self.cfg = load_bilstm(model_dir, self.device)
        self.labels = self.cfg.labels

    def predict_batch(self, texts: list[str]) -> list[Prediction]:
        batch = [(self.vocab.encode(preprocess(t), self.cfg.max_len), 0) for t in texts]
        x, lengths, _ = collate(batch, self.vocab.pad_idx)
        with EvalMode(self.model) as m:
            probs = torch.softmax(m(x.to(self.device), lengths), dim=-1).cpu()
        return self._to_predictions(texts, probs)


@Predictor.register("phobert")
class PhoBERTPredictor(Predictor):
    def __init__(self, model_dir: Path, max_len: int = 48) -> None:
        from .models.phobert import load_phobert

        self.device = get_device()
        self.model, self.tokenizer = load_phobert(model_dir, self.device)
        self.labels = [self.model.config.id2label[i] for i in range(self.model.config.num_labels)]
        self.max_len = max_len

    def predict_batch(self, texts: list[str]) -> list[Prediction]:
        enc = self.tokenizer([preprocess(t) for t in texts], padding=True, truncation=True,
                             max_length=self.max_len, return_tensors="pt").to(self.device)
        with EvalMode(self.model) as m:
            probs = torch.softmax(m(**enc).logits, dim=-1).cpu()
        return self._to_predictions(texts, probs)


def read_lines(path: Path) -> Iterator[str]:
    """Generator đọc từng dòng không rỗng của file, không nạp cả file vào bộ nhớ."""
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line := line.strip():
                yield line


def write(preds: Iterable[Prediction], fmt: str, out: TextIO) -> int:
    n = 0
    writer = csv.DictWriter(out, fieldnames=["text", "label", "prob"]) if fmt == "csv" else None
    if writer:
        writer.writeheader()
    for p in preds:
        if writer:
            writer.writerow(asdict(p))
        elif fmt == "json":
            out.write(json.dumps(asdict(p), ensure_ascii=False) + "\n")
        else:
            out.write(f"{p}\n")
        n += 1
    return n


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Dự đoán cảm xúc phản hồi sinh viên (tiêu cực / tích cực)")
    ap.add_argument("texts", nargs="*", help="một hoặc nhiều câu cần dự đoán")
    ap.add_argument("-f", "--file", type=Path, help="file văn bản, mỗi dòng một câu")
    ap.add_argument("-m", "--model", default="bilstm", choices=sorted(Predictor.registry))
    ap.add_argument("--model-dir", type=Path, help="thư mục mô hình (mặc định models/<tên mô hình>)")
    ap.add_argument("--format", default="text", choices=["text", "csv", "json"])
    ap.add_argument("--batch-size", type=int, default=64)
    args = ap.parse_args(argv)

    if not args.texts and not args.file:
        ap.error("cần ít nhất một câu hoặc --file")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # để in được tiếng Việt trên console Windows
    try:
        predictor = Predictor.create(args.model, args.model_dir)
        texts = read_lines(args.file) if args.file else iter(args.texts)
        n = write(predictor.predict(texts, args.batch_size), args.format, sys.stdout)
    except (FileNotFoundError, ValueError) as e:
        log.error("%s", e)
        return 1
    log.info("đã dự đoán %d câu bằng %s", n, args.model)
    return 0


if __name__ == "__main__":
    sys.exit(main())
