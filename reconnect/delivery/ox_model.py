"""Read the two checksum-pinned Oxford FR20 fits with a bounded memory footprint.

Use a private cache. Nothing here exports the third-party parameters.
"""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path
import io
import json
import pickletools
import shutil
import zipfile

from .ox_checkpoint import obtain

STATE = {"s1":"b916c3f5c4a6dbbcb0e853ec395e128a79d8fa8f413ce3b1a2cf1978d022d065",
         "s2":"541f67e8ede8e21878a4fbbe2ee6f51e1cf4b73363d07da2330e37d5924cc558"}
AXIS = "c00ac929eb4760834412b76e41b121fcc58e509953aa17eb2acb0be3104f8978"


def header(data):
    # The input manifest at the end expands to many GB of Python objects.
    # Both published fits store all model entries before the RNG snapshots.
    if not data.startswith(b"\x80\x02}q\x00("):
        raise ValueError("Unexpected FR20 root dictionary")
    for op,value,pos in pickletools.genops(data):
        if op.name=="GLOBAL" and value not in ("collections OrderedDict","torch._utils _rebuild_tensor_v2",
                                              "torch FloatStorage","torch LongStorage"):
            raise ValueError("Unexpected globals in FR20 parameter header")
        if op.name=="BINUNICODE" and value=="numpy_rng_state" and pos>0:
            # Close the protocol-2 root dictionary after its last complete pair.
            return data[:pos]+b"u."
    raise ValueError("Missing FR20 model header")


def state(folder,seed):
    import torch
    from checkpoint_io import model_state_sha256
    filename = obtain(Path(folder),seed)
    # Work only on the SHA-verified files above. Copy storage records verbatim
    # to an in-memory Torch archive and restrict the load to tensor primitives.
    with io.BytesIO() as block:
        with zipfile.ZipFile(filename) as src, zipfile.ZipFile(block,"w",allowZip64=True) as dst:
            for item in src.infolist():
                name = item.filename
                if name.endswith("/data.pkl"):
                    with src.open(item) as stream:
                        dst.writestr(name,header(stream.read(65536)))
                else:
                    with src.open(item) as a,dst.open(name,"w") as b:
                        shutil.copyfileobj(a,b,2**20)
        block.seek(0)
        ck = torch.load(block,map_location="cpu",weights_only=True)
    keep = ("spiral_and_transform","cfg","z_begin","z_end","spiral_outward_sense","model_state_sha256")
    ck = {k:ck[k] for k in keep}
    digest = model_state_sha256(ck["spiral_and_transform"],(),ck["z_begin"],ck["z_end"])
    if digest!=STATE[seed] or ck["model_state_sha256"]!=digest:
        raise ValueError("Mismatch with published model state")
    if (ck["z_begin"],ck["z_end"],ck["spiral_outward_sense"])!=(690,8395,"ACW"):
        raise ValueError("Unexpected frame")
    return ck


def build(data,ck,device="cpu"):
    import torch
    import flatten_spiral_checkpoint as fsc
    path = Path(data)/"umbilicus/umbilicus.json"
    if sha256(path.read_bytes()).hexdigest()!=AXIS:
        raise ValueError("Unexpected axis")
    model = fsc._build_model(ck,fsc._checkpoint_config(ck),path,torch.device(device))
    model.requires_grad_(False)
    model.eval()
    return model
