"""Download and verify the public PHerc0332 FR20 fits into a private cache."""
from __future__ import annotations
from argparse import ArgumentParser
from hashlib import sha256,file_digest
from pathlib import Path
import time
from urllib.request import Request,urlopen


ROOT = "https://dl.ash2txt.org/datasets/spiral_datasets/PHerc0332/20251211183505/"
HASH = {"s1":"4592ac0c0066e6c2b422e186d8236f28993aa46932f53c860936e5e316e9a5c8",
        "s2":"64e43ad050ba0a38b45be24ea6dbc350c8eb705de65a71576b11a153c5315fa3"}
SIZE = 2265607425
AUTHOR = "CTFiberTrace-Study/0.2"


def check(path,name):
    if name not in HASH or path.is_symlink() or path.stat().st_size!=SIZE:
        raise ValueError("Unexpected FR20 file")
    with path.open("rb") as f:
        if file_digest(f,"sha256").hexdigest()!=HASH[name]:
            raise ValueError("FR20 checksum failed. Use a fresh cache")
    return path


def obtain(folder,name,fetch=False):
    if name not in HASH:
        raise ValueError("Choose s1 or s2")
    key = "fr20/results/"+name+"/checkpoint_fitted.ckpt"
    path = folder/key
    if not fetch or path.exists():
        return check(path,name)
    path.parent.mkdir(parents=True,exist_ok=True)
    failures = 0
    start = time.monotonic()
    offset = 0
    # Resume a disconnected response while keeping sole ownership
    # of the new output file. Never append to a pre-existing path.
    with path.open("xb") as out:
        while offset<SIZE:
            try:
                req = Request(ROOT+key,headers={"User-Agent":AUTHOR,"Accept-Encoding":"identity",
                                               "Range":f"bytes={offset}-"})
                with urlopen(req,timeout=95) as r:
                    if r.status!=206 or r.headers.get("Content-Range")!=f"bytes {offset}-{SIZE-1}/{SIZE}":
                        raise ValueError("Unexpected byte range")
                    while offset<SIZE:
                        raw = r.read(min(SIZE-offset,1024**2))
                        if not raw:
                            raise OSError("Short read")
                        out.write(raw)
                        prev = offset
                        offset += len(raw)
                        if offset//(128*1024**2)>prev//(128*1024**2) or offset==SIZE:
                            print(name,offset,"of",SIZE,round(time.monotonic()-start,2),flush=True)
            except OSError as error:
                failures += 1
                if failures>12:
                    raise
                print("Retry",name,offset,type(error).__name__,flush=True)
                time.sleep(min(20,2**failures))
    return check(path,name)


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("--seed",choices=("s1","s2"),nargs="+",default=["s1","s2"])
    p.add_argument("--fetch",action="store_true")
    a = p.parse_args()
    for seed in a.seed:
        obtain(a.folder,seed,a.fetch)
        print("Verified",seed,HASH[seed],flush=True)
