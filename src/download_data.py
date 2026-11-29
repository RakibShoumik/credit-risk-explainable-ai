"""Download the UCI "Default of Credit Card Clients" dataset into data/raw/.

Run from the project folder:  python src/download_data.py
Source: https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients (licence: CC BY 4.0)
"""
import io
import urllib.request
import zipfile
from pathlib import Path

URL = "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip"
RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
TARGET = RAW_DIR / "default_of_credit_card_clients.xls"


def main() -> None:
    if TARGET.exists():
        print(f"Already downloaded: {TARGET}")
        return
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    print("Downloading from UCI Machine Learning Repository ...")
    with urllib.request.urlopen(URL) as response:
        archive = zipfile.ZipFile(io.BytesIO(response.read()))
    TARGET.write_bytes(archive.read("default of credit card clients.xls"))
    print(f"Saved: {TARGET}")


if __name__ == "__main__":
    main()
