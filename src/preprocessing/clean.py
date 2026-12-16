"""Làm sạch và tách từ văn bản tiếng Việt. Đây là nơi duy nhất định nghĩa các bước này;
notebook, script huấn luyện và script dự đoán đều import từ đây."""
from __future__ import annotations

import re
import unicodedata
from functools import lru_cache
from typing import Iterable, Iterator

# dấu thanh kiểu mới -> kiểu cũ ("hoà" -> "hòa", "thuỷ" -> "thủy")
TONE_MAP: dict[str, str] = {
    "oà": "òa", "oá": "óa", "oả": "ỏa", "oã": "õa", "oạ": "ọa",
    "oè": "òe", "oé": "óe", "oẻ": "ỏe", "oẽ": "õe", "oẹ": "ọe",
    "uỳ": "ùy", "uý": "úy", "uỷ": "ủy", "uỹ": "ũy", "uỵ": "ụy",
}
# (?<!q): không đổi "quý" thành "qúy"; (?=\W|$): chỉ thay ở cuối âm tiết
TONE_RE = re.compile(r"(?<!q)(" + "|".join(TONE_MAP) + r")(?=\W|$)")
HTML_URL_RE = re.compile(r"<[^>]+>|https?://\S+|www\.\S+")
NAME_TOKEN_RE = re.compile(r"wzjwz\d+")
REPEAT_PUNCT_RE = re.compile(r"([!?.,])\1+")
SPACE_RE = re.compile(r"\s+")
NON_WORD_RE = re.compile(r"[^\w\s]")


def clean_text(s: object) -> str:
    """Chuẩn hóa một câu: NFC, chữ thường, bỏ HTML/URL, thống nhất dấu thanh,
    gộp token che tên wzjwz<số>, gộp dấu câu lặp và khoảng trắng."""
    s = unicodedata.normalize("NFC", str(s)).lower()
    s = HTML_URL_RE.sub(" ", s)
    s = TONE_RE.sub(lambda m: TONE_MAP[m.group(1)], s)
    s = NAME_TOKEN_RE.sub("wzjwz", s)
    s = REPEAT_PUNCT_RE.sub(r"\1", s)
    return SPACE_RE.sub(" ", s).strip()


def dup_key(s: str) -> str:
    """Khóa so trùng: bỏ dấu câu và gộp khoảng trắng."""
    return " ".join(NON_WORD_RE.sub(" ", s).split())


@lru_cache(maxsize=1)
def _tokenizer():
    # import trễ: underthesea nạp mô hình khá lâu, chỉ cần khi thật sự tách từ
    from underthesea import word_tokenize
    return word_tokenize


def segment(s: str) -> str:
    """Tách từ bằng underthesea, nối âm tiết bằng dấu gạch dưới: 'giảng viên' -> 'giảng_viên'."""
    return _tokenizer()(s, format="text")


def preprocess(text: object) -> str:
    """Toàn bộ bước tiền xử lý cho một câu mới khi dự đoán."""
    return segment(clean_text(text))


def preprocess_many(texts: Iterable[object]) -> Iterator[str]:
    """Generator: xử lý từng câu khi được yêu cầu, không giữ toàn bộ kết quả trong bộ nhớ."""
    for t in texts:
        yield preprocess(t)
