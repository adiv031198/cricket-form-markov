"""Download the Cricsheet IPL archive into data/ipl_json.zip (skipped if it is already there).

Source: Cricsheet, https://cricsheet.org/downloads/ (Indian Premier League, JSON), released under
the Open Data Commons Attribution License (ODC-By). Credit: Cricsheet.

Run:  python src/download_data.py
"""
import sys
import urllib.request
import zipfile

from config import DATA_PATH, DATA_URL


def download(url=DATA_URL, path=DATA_PATH, force=False):
    """Fetch `url` to `path` unless a valid zip is already there. Returns the number of match files."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not force:
        print(f"{path} already present; skipping download (use --force to refresh)")
    else:
        print(f"downloading {url} ...")
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.replace(path)
    with zipfile.ZipFile(path) as z:
        n = sum(1 for name in z.namelist() if name.endswith(".json"))
    print(f"{path}: {n} match files")
    return n


if __name__ == "__main__":
    download(force="--force" in sys.argv)
