"""Quy trình tiền xử lý từ data/raw sang data/processed (giống notebook 02)."""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from ..paths import DATA_PROCESSED, DATA_RAW
from ..utils import log, timed
from .clean import clean_text, dup_key, segment
from .vocab import Vocab

SPLITS = ("train", "validation", "test")
LABEL_MAP = {0: 0, 2: 1}  # bỏ nhãn 1 (trung tính)
OUT_COLUMNS = ["sentence", "clean", "seg", "sentiment", "topic", "label"]


@dataclass
class PipelineResult:
    data: dict[str, pd.DataFrame]
    vocab: Vocab
    log: dict[str, dict[str, int]] = field(default_factory=dict)


def read_raw(raw_dir: Path = DATA_RAW) -> dict[str, pd.DataFrame]:
    missing = [s for s in SPLITS if not (raw_dir / f"{s}.csv").exists()]
    if missing:
        raise FileNotFoundError(f"thiếu {missing} trong {raw_dir}; chạy scripts/download_data.py trước")
    return {s: pd.read_csv(raw_dir / f"{s}.csv", keep_default_na=False, dtype={"sentence": str}) for s in SPLITS}


def run(raw: dict[str, pd.DataFrame], min_freq: int = 2) -> PipelineResult:
    data = {k: v.copy() for k, v in raw.items()}
    steps: dict[str, dict[str, int]] = {k: {"ban đầu": len(v)} for k, v in data.items()}

    for k, df in data.items():
        df["clean"] = df["sentence"].map(clean_text)
        df["key"] = df["clean"].map(dup_key)
        data[k] = df[df["clean"].str.len() > 0].reset_index(drop=True)

    # xung đột nhãn: cùng khóa nhưng khác nhãn -> bỏ cả nhóm; sau đó bỏ câu trùng cùng nhãn
    tr = data["train"]
    n_labels = tr.groupby("key")["sentiment"].nunique()
    conflict = set(n_labels[n_labels > 1].index)
    tr = tr[~tr["key"].isin(conflict)].drop_duplicates(["key", "sentiment"]).reset_index(drop=True)
    steps["train"]["sau xử lý trùng/xung đột"] = len(tr)

    # chống rò rỉ: bỏ câu train trùng validation/test
    eval_keys = set(data["validation"]["key"]) | set(data["test"]["key"])
    tr = tr[~tr["key"].isin(eval_keys)].reset_index(drop=True)
    steps["train"]["sau loại trùng val/test"] = len(tr)
    data["train"] = tr

    for k in SPLITS:
        df = data[k][data[k]["sentiment"].isin(LABEL_MAP)].reset_index(drop=True)
        df["label"] = df["sentiment"].map(LABEL_MAP)
        df["seg"] = df["clean"].map(segment)
        data[k] = df[OUT_COLUMNS]
        steps[k]["sau bỏ trung tính"] = len(df)

    vocab = Vocab.build(data["train"]["seg"], min_freq=min_freq)
    return PipelineResult(data, vocab, steps)


def save(result: PipelineResult, out_dir: Path = DATA_PROCESSED) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for k, df in result.data.items():
        df.to_csv(out_dir / f"{k}.csv", index=False, encoding="utf-8")
    result.vocab.save(out_dir / "vocab.json")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Tiền xử lý UIT-VSFC: data/raw -> data/processed")
    ap.add_argument("--raw", type=Path, default=DATA_RAW)
    ap.add_argument("--out", type=Path, default=DATA_PROCESSED)
    ap.add_argument("--min-freq", type=int, default=2)
    args = ap.parse_args(argv)
    with timed("tiền xử lý"):
        result = run(read_raw(args.raw), args.min_freq)
    save(result, args.out)
    for k, v in result.log.items():
        log.info("%s: %s", k, v)
    log.info("vocab: %d từ, OOV validation %.2f%%", len(result.vocab), 100 * result.vocab.oov_rate(result.data["validation"]["seg"]))


if __name__ == "__main__":
    main()
