"""Download the Northwind SQLite database."""

from __future__ import annotations

import sys
from pathlib import Path
from urllib.request import urlretrieve

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.shared.config import DATA_DIR


URL = "https://raw.githubusercontent.com/jpwhite3/northwind-SQLite3/main/dist/northwind.db"
TARGET = DATA_DIR / "northwind.db"


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Downloading Northwind DB to {TARGET} ...")
    urlretrieve(URL, TARGET)
    print("Done.")


if __name__ == "__main__":
    main()
