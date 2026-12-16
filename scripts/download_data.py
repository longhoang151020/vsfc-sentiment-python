"""Tải UIT-VSFC (train/validation/test) và chuyển sang CSV.
Chạy:  python scripts/download_data.py
"""
from pathlib import Path
import gdown
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TXT_DIR = ROOT / "data" / "type_txt"
CSV_DIR = ROOT / "data" / "raw"

FILES = {
    "train": {
        "sentences": "1nzak5OkrheRV1ltOGCXkT671bmjODLhP",
        "sentiments": "1ye-gOZIBqXdKOoi_YxvpT6FeRNmViPPv",
        "topics": "14MuDtwMnNOcr4z_8KdpxprjbwaQ7lJ_C",
    },
    "validation": {
        "sentences": "1sMJSR3oRfPc3fe1gK-V3W5F24tov_517",
        "sentiments": "1GiY1AOp41dLXIIkgES4422AuDwmbUseL",
        "topics": "1DwLgDEaFWQe8mOd7EpF-xqMEbDLfdT-W",
    },
    "test": {
        "sentences": "1aNMOeZZbNwSRkjyCWAGtNCMa3YrshR-n",
        "sentiments": "1vkQS5gI0is4ACU58-AbWusnemw7KZNfO",
        "topics": "1_ArMpDguVsbUGl-xSMkTF_p5KpZrmpSB",
    },
}


def download():
    for split, files in FILES.items():
        out_dir = TXT_DIR / split
        out_dir.mkdir(parents=True, exist_ok=True)
        for name, file_id in files.items():
            out = out_dir / f"{name}.txt"
            if not out.exists():
                gdown.download(id=file_id, output=str(out), quiet=False)


def to_csv():
    CSV_DIR.mkdir(parents=True, exist_ok=True)
    for split in FILES:
        p = TXT_DIR / split
        df = pd.DataFrame({
            "sentence": (p / "sentences.txt").read_text(encoding="utf-8").splitlines(),
            "sentiment": (p / "sentiments.txt").read_text(encoding="utf-8").splitlines(),
            "topic": (p / "topics.txt").read_text(encoding="utf-8").splitlines(),
        })
        df["sentiment"] = df["sentiment"].astype(int)
        df["topic"] = df["topic"].astype(int)
        df.to_csv(CSV_DIR / f"{split}.csv", index=False)
        print(split, df.shape)


if __name__ == "__main__":
    download()
    to_csv()
    print("Download completed!")
