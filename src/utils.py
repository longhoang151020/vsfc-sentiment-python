"""Tiện ích dùng chung: logging, seed, thiết bị, decorator đo thời gian và context manager."""
from __future__ import annotations

import functools
import logging
import random
import sys
import time
from contextlib import contextmanager
from typing import Any, Callable, Iterator, TypeVar

import numpy as np
import torch

F = TypeVar("F", bound=Callable[..., Any])


def get_logger(name: str = "vsfc", level: int = logging.INFO) -> logging.Logger:
    logger = logging.getLogger(name)
    logger.propagate = False  # không chuyển lên root logger, tránh in trùng khi thư viện khác cấu hình logging
    if not logger.handlers:  # tránh gắn handler hai lần khi import lại trong notebook
        if hasattr(sys.stderr, "reconfigure"):
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")  # console Windows mặc định không phải UTF-8
        h = logging.StreamHandler()
        h.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%H:%M:%S"))
        logger.addHandler(h)
    logger.setLevel(level)
    return logger


log = get_logger()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def timer(func: F) -> F:
    """Decorator ghi lại thời gian chạy của hàm vào log và vào thuộc tính `last_elapsed`."""

    @functools.wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        start = time.perf_counter()
        try:
            return func(*args, **kwargs)
        finally:
            wrapper.last_elapsed = time.perf_counter() - start  # type: ignore[attr-defined]
            log.debug("%s chạy trong %.2fs", func.__name__, wrapper.last_elapsed)  # type: ignore[attr-defined]

    wrapper.last_elapsed = 0.0  # type: ignore[attr-defined]
    return wrapper  # type: ignore[return-value]


def retry(times: int = 3, exceptions: tuple[type[BaseException], ...] = (OSError,), delay: float = 1.0):
    """Decorator có tham số: thử lại khi gặp lỗi tạm thời, ví dụ mạng chập chờn lúc tải mô hình."""

    def decorator(func: F) -> F:
        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            for attempt in range(1, times + 1):
                try:
                    return func(*args, **kwargs)
                except exceptions as e:
                    if attempt == times:
                        raise
                    log.warning("%s lỗi (%s), thử lại lần %d/%d", func.__name__, e, attempt + 1, times)
                    time.sleep(delay)

        return wrapper  # type: ignore[return-value]

    return decorator


@contextmanager
def timed(label: str) -> Iterator[dict[str, float]]:
    """Context manager viết bằng generator: đo thời gian một khối lệnh `with`."""
    info = {"elapsed": 0.0}
    start = time.perf_counter()
    try:
        yield info
    finally:
        info["elapsed"] = time.perf_counter() - start
        log.info("%s: %.2fs", label, info["elapsed"])


class EvalMode:
    """Context manager viết bằng lớp: chuyển mô hình sang chế độ đánh giá, tắt gradient,
    và khôi phục đúng trạng thái cũ khi ra khỏi khối `with`, kể cả khi có ngoại lệ."""

    def __init__(self, model: torch.nn.Module) -> None:
        self.model = model
        self._was_training = model.training
        self._no_grad = torch.no_grad()

    def __enter__(self) -> torch.nn.Module:
        self._was_training = self.model.training
        self.model.eval()
        self._no_grad.__enter__()
        return self.model

    def __exit__(self, exc_type, exc, tb) -> bool:
        self._no_grad.__exit__(exc_type, exc, tb)
        self.model.train(self._was_training)
        return False  # không nuốt ngoại lệ
