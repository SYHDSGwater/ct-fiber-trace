"""Prepare optional PHerc1667 registration and STOS seed data for private review."""

from pathlib import Path
import argparse
from acquire import ROOT, fetch_to
from label_space import REG_1667
from stos_points import ARCHIVE, prepare

REG_URL = ROOT + "PHerc1667/transforms/20251217075048-to-20231117161658-r2/fit/transform.json"
STOS_URL = (
    "https://huggingface.co/buckets/scrollprize/datasets/resolve/stos/stos_ink_labels.parquet"
)


def download(dest, fetch=False, seeds=False):
    if dest.exists() or dest.is_symlink():
        raise FileExistsError("Use an unused directory")
    if not fetch:
        raise ValueError("Read the terms and specify --fetch only if authorized")
    warp = fetch_to(dest / "transform.json", REG_URL, REG_1667, 169184, fetch)
    print("Verified registration", warp)
    if seeds:
        import importlib.util

        if importlib.util.find_spec("pyarrow") is None:
            raise RuntimeError("Install pyarrow for optional label inspection")
        path = fetch_to(dest / "stos_ink_labels.parquet", STOS_URL, ARCHIVE, 307877407, fetch)
        prepare(path, dest / "labels")
        print("Optional seed positions are ready for local use")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    p.add_argument("--fetch", action="store_true")
    p.add_argument(
        "--seeds",
        action="store_true",
        help="Also retrieve the STOS archive (308 MB) and prepare local seed positions",
    )
    download(**vars(p.parse_args()))
