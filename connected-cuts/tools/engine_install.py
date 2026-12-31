"""Unpack one verified upstream Linux VC3D release into a new private directory.

Use only if you trust the pinned upstream executable. This runs its own
extractor. It does not mount an image, modify the system or install packages.
"""

from pathlib import Path
import argparse
import hashlib
import platform
import subprocess

RELEASE = "vc3d-archive-latest-501806473"
NAME = "VC3D-583a11a-2026-12-29-linux-x86_64.AppImage"
URL = "https://github.com/ScrollPrize/villa/releases/download/" + RELEASE + "/" + NAME
DIGEST = "3931aa61634d60b652495595c47e84347f16240c513edbec008c04b698b37123"
SIZE = 138447352
EXPECTED = {
    "AppRun": "11ca9b627d1f8783e37eed6073c7f63338b4ab95b4bb22c45850091684995c4e",
    "usr/bin/flatboi": "bf70d7e35e7d0ccca15ae2c8d493d0f255856d938af222f5f6e49ffb5eb9e827",
}


def unpack(dest, from_file=None, fetch=False):
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        raise RuntimeError("Use a Linux x86_64 host.")
    if (from_file is not None) == bool(fetch):
        raise ValueError("Specify the original file or opt in to the public download")
    dest = Path(dest)
    if dest.exists() or dest.is_symlink():
        raise FileExistsError("Choose a new destination")
    if fetch:
        from acquire import verified

        content = verified(URL, DIGEST, SIZE)
    else:
        path = Path(from_file)
        if not path.is_file() or path.stat().st_size != SIZE:
            raise ValueError("Wrong release size")
        with path.open("rb") as f:
            content = f.read(SIZE + 1)
    if len(content) != SIZE or hashlib.sha256(content).hexdigest() != DIGEST:
        raise ValueError("Unexpected AppImage")
    dest.mkdir(mode=0o700, parents=True)
    dest = dest.resolve()
    exe = dest / NAME
    with exe.open("xb") as f:
        f.write(content)
    del content
    exe.chmod(0o700)
    env = dict(PATH="/usr/bin:/bin", HOME=str(dest), TMPDIR=str(dest), LANG="C.UTF-8")
    with (dest / "extract.log").open("xb") as log:
        task = subprocess.run(
            [str(exe), "--appimage-extract"],
            cwd=dest,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            timeout=240,
        )
    if task.returncode:
        raise RuntimeError("AppImage extraction failed. Inspect extract.log in the new directory.")
    root = dest / "squashfs-root"
    for name, expected in EXPECTED.items():
        p = root / name
        if not p.resolve(strict=True).is_relative_to(dest) or not p.is_file():
            raise ValueError("Missing executable")
        with p.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                raise ValueError("Unexpected release content")
    return root / "AppRun"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--from-file", type=Path)
    source.add_argument("--fetch", action="store_true")
    print(unpack(**vars(parser.parse_args())))
