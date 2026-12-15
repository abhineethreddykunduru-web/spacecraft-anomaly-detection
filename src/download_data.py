"""Download the real NASA SMAP + MSL (Curiosity) telemanom data.

Sources (checked 2026-12-15):
  1. Original public release linked from khundman/telemanom README:
         https://s3-us-west-2.amazonaws.com/telemanom/data.zip
     On 2026-12-15 this returned HTTP 403 from this machine, so the
     script falls back to (2). The Kaggle copy named in the project
     guide (patrickfleith/nasa-anomaly-detection-dataset-smap-msl)
     needs Kaggle authentication, which we do not use.
  2. Hugging Face mirror of the same telemanom release:
         https://huggingface.co/datasets/lxr11111/telemanom
     Files used: labeled_anomalies.csv,
     data/data/train/<chan>.npy and data/data/test/<chan>.npy
     (82 channels each). The mirror also contains the original
     authors' pretrained models / predictions / smoothed errors;
     those are deliberately NOT downloaded or used here -- every
     model in this project is trained from scratch.

Paper: Hundman et al. 2018, "Detecting Spacecraft Anomalies Using
LSTMs and Nonparametric Dynamic Thresholding", arXiv:1802.04431.
105 expert-labeled anomaly sequences across 82 channels
(55 SMAP, 27 MSL).

Nothing is invented or synthesized; if both sources fail this
script raises instead of fabricating data.
"""
from __future__ import annotations

import csv
import hashlib
import io
import shutil
import sys
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

S3_URL = "https://s3-us-west-2.amazonaws.com/telemanom/data.zip"
HF_REPO = "lxr11111/telemanom"
HF_BASE = f"https://huggingface.co/datasets/{HF_REPO}/resolve/main"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"


def _fetch(url: str, dest: Path) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "spacecraft-anomaly-detection/1.0"})
    dest.parent.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256()
    with urllib.request.urlopen(req, timeout=120) as resp, open(dest, "wb") as fh:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
            fh.write(chunk)
    return h.hexdigest()


def _ready() -> bool:
    labels = DATA_DIR / "labeled_anomalies.csv"
    train, test = DATA_DIR / "train", DATA_DIR / "test"
    return (
        labels.exists()
        and train.is_dir()
        and test.is_dir()
        and len(list(train.glob("*.npy"))) == 82
        and len(list(test.glob("*.npy"))) == 82
    )


def _try_s3() -> str:
    zip_path = DATA_DIR / "data.zip"
    digest = _fetch(S3_URL, zip_path)
    with zipfile.ZipFile(zip_path) as zf:
        for name in zf.namelist():
            target = (DATA_DIR / name).resolve()
            if DATA_DIR.resolve() not in target.parents and target != DATA_DIR.resolve():
                raise ValueError(f"Unsafe path in zip: {name}")
        zf.extractall(DATA_DIR)
    zip_path.unlink()
    nested = DATA_DIR / "data"
    if nested.is_dir() and (nested / "train").is_dir():
        for item in list(nested.iterdir()):
            dest = DATA_DIR / item.name
            if dest.exists():
                shutil.rmtree(dest) if dest.is_dir() else dest.unlink()
            shutil.move(str(item), str(dest))
        nested.rmdir()
    if not _ready():
        raise RuntimeError("S3 zip did not contain the expected 82-channel layout")
    return f"source_url: {S3_URL}\nsha256_of_data_zip: {digest}\n"


def _try_hf() -> str:
    # Quirk of the release: labeled_anomalies.csv has 82 rows but
    # P-2 appears twice (two slightly different labelings) and the
    # T-10 channel file exists with no label row. So download the
    # mirror's actual train/test file list (82 files each), not just
    # the chan_ids in the CSV. Existing non-empty files are kept.
    import json

    labels = DATA_DIR / "labeled_anomalies.csv"
    digest = _fetch(f"{HF_BASE}/labeled_anomalies.csv", labels)
    rows = list(csv.DictReader(io.StringIO(labels.read_text(encoding="utf-8"))))
    if len(rows) != 82:
        raise RuntimeError(f"Expected 82 rows in labeled_anomalies.csv, got {len(rows)}")
    api = f"https://huggingface.co/api/datasets/{HF_REPO}"
    req = urllib.request.Request(api, headers={"User-Agent": "spacecraft-anomaly-detection/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        siblings = [s["rfilename"] for s in json.load(resp).get("siblings", [])]
    wanted = [
        s for s in siblings
        if (s.startswith("data/data/train/") or s.startswith("data/data/test/"))
        and s.endswith(".npy")
    ]
    if len(wanted) != 164:
        raise RuntimeError(f"Expected 164 train/test .npy files in mirror, got {len(wanted)}")
    for rel in wanted:
        split, fname = rel.split("/")[-2], rel.split("/")[-1]
        dest = DATA_DIR / split / fname
        if dest.exists() and dest.stat().st_size > 0:
            continue
        _fetch(f"{HF_BASE}/{rel}", dest)
    if not _ready():
        raise RuntimeError("HF mirror download did not produce the expected 82-channel layout")
    return (
        f"source_url: https://huggingface.co/datasets/{HF_REPO}\n"
        f"files: labeled_anomalies.csv + data/data/train/*.npy + data/data/test/*.npy\n"
        f"sha256_of_labeled_anomalies_csv: {digest}\n"
        "note: pretrained models/predictions in the mirror were NOT used\n"
    )


def download(force: bool = False) -> Path:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if not force and _ready():
        print(f"Data already present: 82 train / 82 test channels in {DATA_DIR}")
        return DATA_DIR
    errors = []
    for name, fn in (("S3 original", _try_s3), ("Hugging Face mirror", _try_hf)):
        try:
            print(f"Trying {name} ...")
            provenance = fn()
            break
        except Exception as exc:  # noqa: BLE001 - report and fall through
            errors.append(f"{name}: {exc!r}")
            print(f"  failed: {exc!r}")
            # clean partial artefacts before the next source
            for p in (DATA_DIR / "data.zip",):
                p.unlink(missing_ok=True)
    else:
        raise RuntimeError("All data sources failed:\n" + "\n".join(errors))
    (DATA_DIR / "SOURCE.txt").write_text(
        provenance
        + "original_repo: https://github.com/khundman/telemanom\n"
        + "paper: Hundman et al. 2018, arXiv:1802.04431\n",
        encoding="utf-8",
    )
    print(f"OK: 82 train / 82 test channels in {DATA_DIR}")
    print(provenance)
    return DATA_DIR


if __name__ == "__main__":
    download(force="--force" in sys.argv)
