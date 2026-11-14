"""Download the public data_jobs dataset (Apache-2.0) and verify its SHA-256 checksum.

Usage:
    python scripts/download_data.py [--force]

The file is saved to data/raw/ (git-ignored). No login, API key or scraping is involved.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from jobscope.config import get_settings
from jobscope.data.ingestion import sha256_of_file


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="re-download even if present")
    args = parser.parse_args()

    settings = get_settings()
    ds = settings.dataset
    target = settings.path("raw_dir") / ds["raw_filename"]
    target.parent.mkdir(parents=True, exist_ok=True)

    if target.exists() and not args.force:
        print(f"Already downloaded: {target}")
    else:
        tmp = target.with_suffix(".part")
        print(f"Downloading {ds['url']} -> {target} (about 230 MB) ...")
        request = urllib.request.Request(ds["url"], headers={"User-Agent": "jobscope-downloader"})
        with urllib.request.urlopen(request, timeout=120) as response, tmp.open("wb") as fh:
            shutil.copyfileobj(response, fh, length=1 << 20)
        tmp.replace(target)

    digest = sha256_of_file(target)
    expected = ds.get("sha256")
    if expected and digest != expected:
        print(
            f"WARNING: checksum mismatch.\n  expected {expected}\n  actual   {digest}\n"
            "The upstream file may have been updated. Review it before use and update "
            "config/settings.yaml if you accept the new version."
        )
        return 2
    print(f"OK — SHA-256 verified: {digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
