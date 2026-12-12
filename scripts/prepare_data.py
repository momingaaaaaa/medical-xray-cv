"""Download and materialise the Chest X-Ray Pneumonia dataset.

Source: the Kaggle *Chest X-Ray Images (Pneumonia)* dataset, fetched from the public
HuggingFace mirror `hf-vision/chest-xray-pneumonia` so no Kaggle token is required.

Split policy
------------
The official Kaggle split ships a 16-image validation set — far too small to estimate
anything. We therefore:

* keep the official **test** set untouched (624 images) so results stay comparable with
  published numbers;
* merge official train + validation (5,232 images) and re-split 85/15 **with stratification**,
  giving a usable validation set (785 images).

Output
------
    data/raw/{train,val,test}/{NORMAL,PNEUMONIA}/*.jpg
    data/manifest.csv        # relpath, split, label, label_id, width, height

Usage
-----
    python scripts/prepare_data.py
"""

from __future__ import annotations

import glob
import io
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image
from sklearn.model_selection import train_test_split

PROJECT = Path(__file__).resolve().parents[1]
RAW_PARQUET = PROJECT / "data" / "raw_parquet"
OUT = PROJECT / "data" / "raw"
MANIFEST = PROJECT / "data" / "manifest.csv"

NAMES = ["NORMAL", "PNEUMONIA"]
SEED = 42
VAL_FRAC = 0.15

BASE = "https://huggingface.co/datasets/hf-vision/chest-xray-pneumonia/resolve/main/"
REMOTE = ["data/test-00000-of-00001.parquet", "data/validation-00000-of-00001.parquet"] + [
    f"data/train-0000{i}-of-00007.parquet" for i in range(7)
]


def download() -> None:
    import urllib.request

    RAW_PARQUET.mkdir(parents=True, exist_ok=True)
    for name in REMOTE:
        local = RAW_PARQUET / os.path.basename(name)
        if local.exists() and local.stat().st_size > 0:
            print(f"  skip {local.name}")
            continue
        print(f"  downloading {local.name} …")
        req = urllib.request.Request(BASE + name, headers={"User-Agent": "medical-xray-cv"})
        with urllib.request.urlopen(req, timeout=120) as r, open(str(local) + ".part", "wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
        os.replace(str(local) + ".part", local)


def origin_of(path: str) -> str:
    b = os.path.basename(path)
    if b.startswith("test"):
        return "test"
    if b.startswith("validation"):
        return "val"
    return "train"


def main() -> None:
    if MANIFEST.exists() and (OUT / "train").exists():
        print(f"dataset already prepared ({MANIFEST}); delete data/ to redo.")
        return

    download()

    files = sorted(glob.glob(str(RAW_PARQUET / "*.parquet")))
    if len(files) != 9:
        raise SystemExit(f"expected 9 parquet shards, found {len(files)}")

    # ---- pass 1: labels only, to decide the split ----
    records = []  # (file_idx, row_idx, label, origin)
    for fi, f in enumerate(files):
        labels = pq.read_table(f, columns=["label"]).column("label").to_pylist()
        o = origin_of(f)
        records += [(fi, ri, int(value), o) for ri, value in enumerate(labels)]

    test_recs = [r for r in records if r[3] == "test"]
    pool = [r for r in records if r[3] != "test"]

    idx_tr, idx_va = train_test_split(
        np.arange(len(pool)), test_size=VAL_FRAC, stratify=[r[2] for r in pool], random_state=SEED
    )
    assign = {(pool[i][0], pool[i][1]): "train" for i in idx_tr}
    assign.update({(pool[i][0], pool[i][1]): "val" for i in idx_va})
    assign.update({(r[0], r[1]): "test" for r in test_recs})

    # ---- pass 2: write images ----
    for sp in ("train", "val", "test"):
        for nm in NAMES:
            (OUT / sp / nm).mkdir(parents=True, exist_ok=True)

    counters = {(sp, nm): 0 for sp in ("train", "val", "test") for nm in NAMES}
    rows = []

    for fi, f in enumerate(files):
        pf = pq.ParquetFile(f)
        o = origin_of(f)
        ri = 0
        for batch in pf.iter_batches(batch_size=64, columns=["image", "label"]):
            for img, lab in zip(
                batch.column("image").to_pylist(),
                batch.column("label").to_pylist(),
                strict=True,
            ):
                sp, nm = assign[(fi, ri)], NAMES[int(lab)]
                n = counters[(sp, nm)]
                counters[(sp, nm)] += 1
                rel = Path(sp) / nm / f"{sp}_{o}_{n:05d}.jpg"
                raw = img["bytes"]
                (OUT / rel).write_bytes(raw)
                w, h = Image.open(io.BytesIO(raw)).size
                rows.append(
                    {
                        "relpath": rel.as_posix(),
                        "split": sp,
                        "label": nm,
                        "label_id": int(lab),
                        "width": w,
                        "height": h,
                    }
                )
                ri += 1
        print(f"  materialised {os.path.basename(f)}")

    man = pd.DataFrame(rows)
    man.to_csv(MANIFEST, index=False, encoding="utf-8")

    print("\n=== split summary ===")
    print(man.groupby(["split", "label"]).size().unstack(fill_value=0))
    print(f"\ntotal: {len(man)} images -> {MANIFEST}")


if __name__ == "__main__":
    main()
