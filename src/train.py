"""Huấn luyện BiLSTM từ dòng lệnh.

    python -m src.train --config configs/bilstm.yaml --out models/bilstm_new
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn

from .config import BiLSTMConfig
from .datasets import TextDataset, make_loader
from .evaluate import report, run_epoch
from .models.bilstm import BiLSTMClassifier
from .paths import CONFIGS, DATA_PROCESSED
from .preprocessing.vocab import Vocab
from .utils import get_device, log, set_seed, timer


@timer
def train_one_epoch(*args, **kwargs):
    return run_epoch(*args, **kwargs)


def train_bilstm(cfg: BiLSTMConfig, data_dir: Path, out_dir: Path) -> dict:
    set_seed(cfg.seed)
    device = get_device()
    read = lambda s: pd.read_csv(data_dir / f"{s}.csv", keep_default_na=False)
    train, val, test = read("train"), read("validation"), read("test")
    vocab = Vocab.load(data_dir / "vocab.json")
    loaders = {
        "train": make_loader(TextDataset.from_frame(train, vocab, cfg.max_len), cfg.batch_size, vocab.pad_idx, shuffle=True),
        "val": make_loader(TextDataset.from_frame(val, vocab, cfg.max_len), 256, vocab.pad_idx),
        "test": make_loader(TextDataset.from_frame(test, vocab, cfg.max_len), 256, vocab.pad_idx),
    }
    model = BiLSTMClassifier.from_config(cfg, vocab).to(device)
    log.info("BiLSTM: %d tham số, thiết bị %s", model.num_parameters, device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=1)

    out_dir.mkdir(parents=True, exist_ok=True)
    history, best_f1, bad = [], -1.0, 0
    for epoch in range(1, cfg.epochs + 1):
        tr = train_one_epoch(model, loaders["train"], criterion, device, optimizer)
        va = run_epoch(model, loaders["val"], criterion, device)
        scheduler.step(va.f1)
        history.append({"epoch": epoch, **{f"train_{k}": v for k, v in tr.summary().items()},
                        **{f"val_{k}": v for k, v in va.summary().items()}})
        log.info("epoch %02d | train f1 %.4f | val loss %.4f f1 %.4f | %.0fs",
                 epoch, tr.f1, va.loss, va.f1, train_one_epoch.last_elapsed)
        if va.f1 > best_f1:
            best_f1, bad = va.f1, 0
            torch.save(model.state_dict(), out_dir / "model.pt")
        else:
            bad += 1
            if bad >= cfg.patience:
                log.info("dừng sớm sau epoch %d", epoch)
                break

    model.load_state_dict(torch.load(out_dir / "model.pt", map_location=device))
    va = run_epoch(model, loaders["val"], criterion, device)
    te = run_epoch(model, loaders["test"], criterion, device)
    metrics = {"model": "BiLSTM", "val_acc": va.acc, "val_macro_f1": va.f1, "test_acc": te.acc, "test_macro_f1": te.f1,
               **report(te.gold, te.preds, cfg.labels), "epochs_trained": len(history)}
    (out_dir / "config.json").write_text(json.dumps({**cfg.to_dict(), "vocab_size": len(vocab), "pad_idx": vocab.pad_idx},
                                                    ensure_ascii=False, indent=2), encoding="utf-8")
    vocab.save(out_dir / "vocab.json")
    (out_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)
    log.info("test: acc %.4f | macro-F1 %.4f", te.acc, te.f1)
    return metrics


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Huấn luyện BiLSTM trên UIT-VSFC đã tiền xử lý")
    ap.add_argument("--config", type=Path, default=CONFIGS / "bilstm.yaml")
    ap.add_argument("--data", type=Path, default=DATA_PROCESSED)
    ap.add_argument("--out", type=Path, required=True, help="thư mục lưu mô hình mới (không ghi đè models/bilstm)")
    ap.add_argument("--epochs", type=int, help="ghi đè số epoch trong file cấu hình")
    args = ap.parse_args(argv)
    cfg = BiLSTMConfig.from_yaml(args.config)
    if args.epochs:
        cfg.epochs = args.epochs
    train_bilstm(cfg, args.data, args.out)


if __name__ == "__main__":
    main()
