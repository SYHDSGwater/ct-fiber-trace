"""Fetch the July 2025 public fiber-skeletons archive to a private local cache."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import time
from urllib.request import Request, urlopen
import zipfile

URL = "https://dl.ash2txt.org/datasets/fiber-skeletons/fiber-skeletons.zip"
SIZE = 442491886
SHA256 = "28aaad88aa31c37c9bf5412cd9c451db6035af34103ca7435fb7662bb9cf1fd1"


def fetch(file: Path):
    file.parent.mkdir(parents=True, exist_ok=True)
    part = file.with_suffix(".zip.part")
    failures = 0
    while not file.exists():
        start = part.stat().st_size if part.exists() else 0
        if start == SIZE:
            break
        if start > SIZE:
            raise ValueError(f"Unexpected size of {part}")
        end = min(SIZE, start + 32 * 1024**2) - 1
        req = Request(URL, headers={"Range": f"bytes={start}-{end}"})
        try:
            with urlopen(req, timeout=60) as response:
                if (
                    response.status != 206
                    or response.headers["Content-Range"] != f"bytes {start}-{end}/{SIZE}"
                ):
                    raise ValueError("Unexpected archive or missing byte-range support")
                with part.open("ab") as out:
                    remaining = end + 1 - start
                    while remaining:
                        data = response.read(min(remaining, 512 * 1024))
                        if not data:
                            raise OSError("Short read")
                        out.write(data)
                        remaining -= len(data)
            failures = 0
            print(f"{end + 1:,}/{SIZE:,} bytes", flush=True)
        except OSError:
            failures += 1
            if failures >= 5:
                raise
            time.sleep(2**failures)
    archive = file if file.exists() else part
    digest = hashlib.sha256()
    with archive.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    print(f"SHA256 {digest.hexdigest()}", flush=True)
    if archive.stat().st_size != SIZE or digest.hexdigest() != SHA256:
        raise ValueError(f"Unexpected dataset. Check {archive}")
    with zipfile.ZipFile(archive) as z:
        if len(z.namelist()) != 40 or z.testzip() is not None:
            raise ValueError("Invalid archive")
    if archive == part:
        archive.rename(file)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    print("Data terms: https://dl.ash2txt.org/LICENSE.txt. Do not redistribute the dataset.")
    fetch(args.destination)
