"""Các đường dẫn dùng chung, tính từ vị trí của file này nên không phụ thuộc thư mục đang chạy."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"
CONFIGS = ROOT / "configs"
