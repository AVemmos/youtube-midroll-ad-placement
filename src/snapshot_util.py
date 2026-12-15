"""Make sure the frozen 7,500-video snapshot is available.

The repository ships data/v3/snapshot_r2.jsonl.gz (about 14 MB); the analysis scripts read the
uncompressed file, so it is unpacked once on first use.
"""
import gzip, pathlib, shutil


def ensure(path):
    path = pathlib.Path(path)
    gz = path.with_name(path.name + ".gz")
    if not path.exists() and gz.exists():
        with gzip.open(gz, "rb") as src, open(path, "wb") as dst:
            shutil.copyfileobj(src, dst)
    return path
