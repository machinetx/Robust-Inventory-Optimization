import json
import hashlib
from pathlib import Path
import pandas as pd


def read_json(p):
    return json.loads(Path(p).read_text(encoding="utf-8-sig"))


def write_json(path, x):
    Path(path).write_text(
        json.dumps(x, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf8",
    )


def save(df, path):
    df.to_csv(path, index=False, encoding="utf-8-sig", lineterminator="\n")


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify(root, manifest):
    df = pd.read_csv(manifest)
    return [
        r.path
        for r in df.itertuples()
        if not (root / r.path).is_file() or digest(root / r.path) != r.sha256
    ]
