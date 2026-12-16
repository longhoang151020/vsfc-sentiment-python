"""Nén/chia nhỏ và ghép lại models/phobert/model.safetensors (GitHub giới hạn 100 MB/file).

    python scripts/model_parts.py split   # model.safetensors -> model.safetensors.gz.part00, part01, ...
    python scripts/model_parts.py merge   # ghép các part -> model.safetensors
"""
import gzip
import hashlib
import io
import sys
from pathlib import Path

MODEL = Path(__file__).resolve().parent.parent / "models" / "phobert" / "model.safetensors"
PART_SIZE = 90 * 1024 * 1024


def parts():
    return sorted(MODEL.parent.glob(MODEL.name + ".gz.part*"))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def split():
    for p in parts():
        p.unlink()
    buf = io.BytesIO()
    with open(MODEL, "rb") as src, gzip.GzipFile(fileobj=buf, mode="wb", compresslevel=9, mtime=0) as gz:
        for chunk in iter(lambda: src.read(1 << 20), b""):
            gz.write(chunk)
    data = buf.getvalue()
    for i in range(0, len(data), PART_SIZE):
        out = MODEL.parent / f"{MODEL.name}.gz.part{i // PART_SIZE:02d}"
        out.write_bytes(data[i:i + PART_SIZE])
        print(out.name, len(data[i:i + PART_SIZE]))
    (MODEL.parent / (MODEL.name + ".sha256")).write_text(sha256(MODEL) + "\n")


def merge():
    ps = parts()
    if not ps:
        sys.exit("Không tìm thấy file part nào.")
    data = b"".join(p.read_bytes() for p in ps)
    MODEL.write_bytes(gzip.decompress(data))
    expected = (MODEL.parent / (MODEL.name + ".sha256")).read_text().strip()
    ok = sha256(MODEL) == expected
    print("Đã ghép:", MODEL, "| sha256", "OK" if ok else "KHÔNG KHỚP")


if __name__ == "__main__":
    {"split": split, "merge": merge}[sys.argv[1] if len(sys.argv) > 1 else "merge"]()
