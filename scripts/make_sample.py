"""Create the committed demo sample: a uniform random 10% of raw data_jobs rows (Parquet).

Usage:
    python scripts/make_sample.py

The sample keeps the *original* source schema so the app runs the exact same pipeline on it.
Redistribution is permitted by the dataset's Apache-2.0 license; data/sample/NOTICE.md records
the source, license and the modification (sampling + format conversion).
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from jobscope.config import get_settings
from jobscope.data.ingestion import read_table


def main() -> int:
    settings = get_settings()
    ds = settings.dataset
    raw_path = settings.path("raw_dir") / ds["raw_filename"]
    if not raw_path.exists():
        print("Raw dataset missing. Run: python scripts/download_data.py")
        return 1
    frame = read_table(raw_path)
    sample = frame.sample(frac=ds["sample_fraction"], random_state=ds["sample_seed"]).sort_index()
    out = settings.path("sample_dir") / ds["sample_filename"]
    out.parent.mkdir(parents=True, exist_ok=True)
    sample.to_parquet(out, index=False, compression="zstd")
    print(
        f"Wrote {len(sample):,} of {len(frame):,} rows -> {out} ({out.stat().st_size / 1e6:.1f} MB)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
