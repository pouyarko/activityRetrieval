"""W18: external many-class test data (protocol F): BU101 and Stanford-40.

fetch-bu101  BU101.zip (Ma et al. 2015; research use) is 42.6 GB of uncompressed PNGs stored in a zip. We read
             its central directory over HTTP and fetch each image with a range request, then resize it to a
             256-pixel short side (bicubic) -- exactly the first step of the DINOv2/CLIP preprocessing, so
             features are unchanged -- and store it as lossless PNG (~3-4 GB instead of 42.6 GB). Resumable.
             Writes images/<class>/<name>.png and bu101_fetch.csv (original size per image).

Usage
  python external_prep.py fetch-bu101 C:/data/bu101
"""
import argparse
import csv
import io
import struct
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests
from PIL import Image

BU101_URL = "http://csr.bu.edu/BUaction-datasets/BU101.zip"
SHORT_SIDE = 256
_local = threading.local()


def session():
    if not hasattr(_local, "s"):
        _local.s = requests.Session()
    return _local.s


class HttpFile(io.RawIOBase):
    """Seekable read-only view of a remote file via HTTP range requests (for reading the zip directory)."""

    def __init__(self, url):
        self.url, self.pos = url, 0
        self.size = int(requests.head(url, timeout=30).headers["Content-Length"])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def readinto(self, b):
        if self.pos >= self.size:
            return 0
        end = min(self.pos + len(b), self.size) - 1
        data = session().get(self.url, headers={"Range": f"bytes={self.pos}-{end}"}, timeout=60).content
        b[:len(data)] = data
        self.pos += len(data)
        return len(data)


def get_range(url, start, end, retries=5):
    for attempt in range(retries):
        try:
            r = session().get(url, headers={"Range": f"bytes={start}-{end}"}, timeout=120)
            if r.status_code == 206 and len(r.content) == end - start + 1:
                return r.content
            err = f"status {r.status_code}, {len(r.content)} bytes"
        except Exception as e:  # noqa: BLE001
            err = str(e)
        time.sleep(2 ** attempt)
    raise IOError(f"range {start}-{end}: {err}")


def fetch_member(url, info, out_dir):
    cls, name = info.filename.split("/")[-2:]
    dst = out_dir / "images" / cls / (Path(name).stem + ".png")
    if dst.exists():
        return {"path": f"{cls}/{dst.name}", "class": cls, "status": "skip"}
    assert info.compress_type == zipfile.ZIP_STORED, info.filename
    head = get_range(url, info.header_offset, info.header_offset + 29)
    sig, *_rest = struct.unpack("<IHHHHHIIIHH", head)
    assert sig == 0x04034B50
    n_name, n_extra = struct.unpack("<HH", head[26:30])
    start = info.header_offset + 30 + n_name + n_extra
    data = get_range(url, start, start + info.compress_size - 1)
    with Image.open(io.BytesIO(data)) as im:
        im = im.convert("RGB")
        w, h = im.size
        s = SHORT_SIDE / min(w, h)
        small = im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BICUBIC) if min(w, h) != SHORT_SIDE else im
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".part")
    small.save(tmp, format="PNG")
    tmp.replace(dst)
    return {"path": f"{cls}/{dst.name}", "class": cls, "status": "ok", "orig_w": w, "orig_h": h,
            "orig_bytes": info.file_size}


def fetch_bu101(args):
    args.out.mkdir(parents=True, exist_ok=True)
    z = zipfile.ZipFile(io.BufferedReader(HttpFile(BU101_URL), buffer_size=1 << 20))
    members = [i for i in z.infolist() if i.filename.lower().endswith(".png")]
    print(f"{len(members)} images, {sum(i.file_size for i in members) / 1e9:.1f} GB in the archive", flush=True)
    log_path = args.out / "bu101_fetch.csv"
    fields = ["path", "class", "status", "orig_w", "orig_h", "orig_bytes", "error"]
    new = not log_path.exists()
    counts, start = {"ok": 0, "skip": 0, "fail": 0}, time.time()
    with log_path.open("a", newline="") as f, ThreadPoolExecutor(args.workers) as pool:
        w = csv.DictWriter(f, fieldnames=fields)
        if new:
            w.writeheader()
        futures = {pool.submit(fetch_member, BU101_URL, i, args.out): i for i in members}
        for k, fut in enumerate(as_completed(futures), 1):
            try:
                row = fut.result()
            except Exception as e:  # noqa: BLE001
                info = futures[fut]
                row = {"path": info.filename, "class": info.filename.split("/")[-2], "status": "fail", "error": str(e)}
            counts[row["status"]] += 1
            if row["status"] != "skip":
                w.writerow(row)
                f.flush()
            if k % 500 == 0 or k == len(members):
                print(f"  {k}/{len(members)} {counts} ({time.time() - start:.0f}s)", flush=True)
    print(f"done: {counts}" + ("; rerun to retry failures" if counts["fail"] else ""))


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("fetch-bu101")
    b.add_argument("out", type=Path)
    b.add_argument("--workers", type=int, default=12)
    args = p.parse_args()
    if args.cmd == "fetch-bu101":
        fetch_bu101(args)


if __name__ == "__main__":
    main()
