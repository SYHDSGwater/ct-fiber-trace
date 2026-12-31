"""Build the optional local geometry checker on Linux or WSL."""

from __future__ import annotations
from pathlib import Path
import argparse
import hashlib
import os
import subprocess
from acquire import verified, install

NAME = "vc_tifxyz_selfcross_impl.hpp"
COMMIT = "6c180b1fb7fece631ee9affe7da0ef6f3d23109d"
URL = (
    "https://raw.githubusercontent.com/ScrollPrize/villa/"
    + COMMIT
    + "/volume-cartographer/apps/src/"
    + NAME
)
DIGEST = "307e3d33ee672c84d6a683aeae40fc8d80801a16785ced843d4520bbdb7ae64b"


def build(output, header=None, fetch=False, include=Path("/usr/include/opencv4"), extended=False):
    output = Path(output)
    include = Path(include)
    if output.exists():
        raise FileExistsError("Use an unused build directory")
    if os.name != "posix":
        raise RuntimeError("Build under Linux or WSL")
    if not (include / "opencv2/core/mat.hpp").is_file():
        raise ValueError("Install libopencv-core-dev or set --include")
    if header is not None and fetch:
        raise ValueError("Choose exactly one header source")
    if header is not None:
        body = Path(header).read_bytes()
    elif fetch:
        body = verified(URL, DIGEST, 100000)
    else:
        raise ValueError("Supply the registered header or use --fetch")
    if hashlib.sha256(body).hexdigest() != DIGEST:
        raise ValueError("Wrong Villa version")
    output.mkdir(exist_ok=False, parents=True)
    install(output / NAME, body)
    executable = output / "sweep"
    code = Path(__file__).with_name("sweep.cpp")
    command = [
        "g++",
        "-O3",
        "-std=c++17",
        "-fopenmp",
        "-ffp-contract=off",
        "-isystem",
        str(include.resolve()),
        "-I" + str(output.resolve()),
        str(code.resolve()),
        "-o",
        str(executable.resolve()),
    ]
    if extended:
        command.insert(1, "-DCC_EXTRA")
        executable = output / "extended"
        command[-1] = str(executable.resolve())
    subprocess.run(command, check=True)
    return executable.resolve()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--header", type=Path)
    parser.add_argument(
        "--fetch", action="store_true", help="Fetch and verify the frozen Villa C++ header"
    )
    parser.add_argument(
        "--extended", action="store_true", help="Output the alternate 17-bit predicate stream"
    )
    parser.add_argument("--include", type=Path, default=Path("/usr/include/opencv4"))
    print(build(**vars(parser.parse_args())))
