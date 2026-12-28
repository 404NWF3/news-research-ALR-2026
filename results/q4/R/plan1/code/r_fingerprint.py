"""Compare the decoded CROWN caches across serializations.

Use fingerprint(archive) on our sealed local archive. For a locally rebuilt
cache, use fingerprint(crown_directory, list_of_relative_filenames) *only*
on outputs of the trusted preprocessing process. Never use external pickles.
"""
from collections.abc import Mapping
import gzip
import hashlib
import json
from pathlib import Path
import pickle
import struct
import sys

import numpy as np
import torch


def content(obj):
    """Typed SHA-256 tree with shape, dtype and C-order bytes at array leaves."""
    h = hashlib.sha256()

    def tag(*fields):
        h.update(json.dumps(fields, ensure_ascii=True, separators=(",", ":")).encode() + b"\0")

    if isinstance(obj, torch.Tensor):
        if sys.byteorder != "little" or obj.layout != torch.strided:
            raise ValueError("Expected a dense tensor on a little-endian system")
        x = obj.detach().cpu().contiguous()
        tag("torch", str(x.dtype), list(x.shape))
        h.update(memoryview(x.reshape(-1).view(torch.uint8).numpy()))
    elif isinstance(obj, (np.ndarray, np.generic)):
        x = np.asarray(obj)
        if x.dtype.hasobject or x.dtype.fields:
            raise ValueError("Object or structured arrays are not CROWN cache tensors")
        dtype = x.dtype.newbyteorder("<")
        tag("numpy", dtype.str, list(x.shape))
        x = np.ascontiguousarray(x, dtype=dtype)
        h.update(memoryview(x.reshape(-1).view(np.uint8)))
    elif isinstance(obj, Mapping):
        tag("dict", len(obj))
        for key, value in sorted(((content(k), v) for k, v in obj.items()), key=lambda t: t[0]):
            h.update(key)
            h.update(content(value))
    elif isinstance(obj, (list, tuple)):
        tag(type(obj).__name__, len(obj))
        for value in obj:
            h.update(content(value))
    elif isinstance(obj, (str, int, bool, type(None))):
        tag(type(obj).__name__, obj)
    elif isinstance(obj, float):
        tag("float")
        h.update(struct.pack("<d", obj))
    elif isinstance(obj, bytes):
        tag("bytes", len(obj))
        h.update(obj)
    else:
        raise TypeError(f"Unsupported cache member {type(obj)}")
    return h.digest()


def fingerprint(root: Path, files=None):
    """Map cache-relative names to hashes. With a mapping, verify bytes before unpickling."""
    root = Path(root).resolve(strict=True)
    if files is None:
        archive = root if (root / "cache.json").is_file() else root.parent.parent
        files = json.loads((archive / "cache.json").read_text())["files"]
        root = (archive / "frozen/crown").resolve(strict=True)
    hashes = {}
    for name in sorted(files):
        path = (root / name).resolve(strict=True)
        if not path.is_relative_to(root):
            raise ValueError(f"Cache path outside verified root: {name}")
        with path.open("rb") as f:
            hashes[name] = hashlib.file_digest(f, "sha256").hexdigest()
        if isinstance(files, Mapping) and hashes[name] != files[name]:
            raise ValueError(f"Unverified cache bytes: {name}")
    for name in hashes:
        if not name.endswith((".pkl", ".pkl.gz")):
            continue
        opener = gzip.open if name.endswith(".gz") else open
        with opener(root / name, "rb") as f:
            hashes[name] = content(pickle.load(f)).hex()
            if f.read(1):
                raise ValueError(f"Unexpected trailing data in {name}")
    return hashes


if __name__ == "__main__":
    archive = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("results/q4/R")
    hashes = fingerprint(archive)
    (archive / "semantic_sha256.json").write_text(json.dumps(hashes, indent=2, sort_keys=True) + "\n")
    print(f"Verified {len(hashes)} byte digests and computed semantic SHA-256 fingerprints")
