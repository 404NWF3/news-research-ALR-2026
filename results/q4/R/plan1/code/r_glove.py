"""Use the pinned torchtext 0.15.2 Python reader without loading libtorchtext.

The Colab VM must already have the official wheel, Stanford ZIP and extracted
text in /content/glove. No vector cache is downloaded or unpickled. The author
retains control of the entire vocabulary, mean vector and OOV initialization.
"""
import ast
import hashlib
import logging
from pathlib import Path
import json
import tempfile
import zipfile
import zlib

import torch
from tqdm import tqdm

ROOT = Path("/content/glove")
OUTPUT = Path("/content/crown_r_work/archive/glove.json")
WHEEL = "torchtext-0.15.2-cp310-cp310-manylinux1_x86_64.whl"
# https://pypi.org/pypi/torchtext/0.15.2/json, cp310 manylinux1 x86-64 wheel
SHA256 = "d265a648722164043bd76e59a8d49a44a96a2f4f74e5e1f84801c047db9f20ce"
MEMBER = "torchtext/vocab/vectors.py"
TEXT = "glove.840B.300d.txt"
# The verified Stanford archive includes its final <unk> vector.
ROWS = 2196018


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def reader(source, fixture_reference=False):
    """Select the original reader, omitting the SSL override, network and .pt I/O."""
    module = ast.parse(source, filename=MEMBER)
    module.body = [n for n in module.body
                   if getattr(n, "name", None) in ("_infer_shape", "Vectors", "GloVe")]
    assert [n.name for n in module.body] == ["_infer_shape", "Vectors", "GloVe"]
    method = next(n for n in module.body[1].body if getattr(n, "name", "") == "cache")
    if fixture_reference:
        # Preserve the reference's file discovery and parsing. Use a new, empty
        # scratch directory for its synthetic text and its disposable .pt output.
        method.body = [n for n in method.body if not (
            isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Attribute)
            and n.targets[0].attr == "_create_default_https_context")]
    else:
        block = next(n.body for n in method.body if isinstance(n, ast.If)
                     and ast.unparse(n.test) == "not os.path.isfile(path_pt)")
        lo = next(i for i, n in enumerate(block) if isinstance(n, ast.Assign)
                  and ast.unparse(n.targets[0]) == "vectors_loaded")
        hi = next(i for i, n in enumerate(block) if isinstance(n, ast.Assign)
                  and ast.unparse(n.targets[0]) == "self.dim")
        method.body = ast.parse("path = os.path.join(cache, name)\nopen_file = open").body + block[lo:hi+1]
    import os
    scope = {"torch": torch, "os": os, "tqdm": lambda it, **kw: tqdm(it, mininterval=30, **kw),
             "logger": logging.getLogger("torchtext.vocab.vectors"), "__name__": "torchtext.vocab.vectors"}
    exec(compile(module, MEMBER, "exec"), scope)
    return scope["GloVe"]


def check_fixture(source):
    # The original reader keeps a trailing zero row for a skipped non-UTF8 token.
    with tempfile.TemporaryDirectory() as scratch:
        path = Path(scratch) / TEXT
        tokens = [b"news", "A\u00a0B".encode(), b"\xff", "café".encode(), b"news"]
        rows = [b"5 300\n"]
        for i, token in enumerate(tokens):
            row = " ".join(f"{(i+1)*(j-137)/700:.8e}" for j in range(300))
            rows.append(token + b" " + row.encode() + b"\n")
        path.write_bytes(b"".join(rows))
        # An absolute path prevents a same-named file in the CWD taking priority.
        original = reader(source, True).__bases__[0](str(path), cache=scratch, max_vectors=10**10)
        adapted = reader(source)(name="840B", dim=300, cache=scratch, max_vectors=10**10)
        assert original.itos == adapted.itos == ["news", "A\u00a0B", "café", "news"]
        assert original.stoi == adapted.stoi and adapted.stoi["news"] == 3
        assert adapted.vectors.shape == (5, 300) and adapted.dim == original.dim == 300
        assert torch.equal(original.vectors, adapted.vectors)
        assert adapted.vectors[-1].count_nonzero().item() == adapted["missing"].count_nonzero().item() == 0
        assert torch.equal(original.vectors.mean(0), adapted.vectors.mean(0))
    return dict(rows=5, dim=300, exact_vectors=True, exact_token_indices=True, exact_mean=True,
                cases=["header", "utf8", "nonbreaking_space", "invalid_utf8", "duplicate_token", "missing"])


def check_real(folder, vectors):
    text = folder / TEXT
    archive = folder / "glove.840B.300d.zip"
    with zipfile.ZipFile(archive) as z:
        member = z.getinfo(TEXT)
    assert text.stat().st_size == member.file_size
    # Compare exported float32 vectors to independently parsed bytes spanning
    # the text, including the final line. For duplicate tokens the last row wins.
    sample = {}
    selected = {0, 1, 2, 16, 127, 1024, 8192, 65536, 524288, 1048576, 2097152, ROWS - 1}
    crc, h = 0, hashlib.sha256()
    with text.open("rb") as stream:
        for index, line in enumerate(stream):
            h.update(line)
            crc = zlib.crc32(line, crc)
            token = line[:line.index(b" ")]
            if index in selected or token in sample:
                sample[token] = line
    last_token = token.decode("utf8")
    assert crc == member.CRC and index + 1 == ROWS and last_token == "<unk>"
    assert vectors.vectors.shape == (ROWS, 300) and vectors.vectors.dtype == torch.float32
    assert vectors.dim == 300 and len(vectors.itos) <= ROWS
    for block in vectors.vectors.split(32768):
        assert torch.isfinite(block).all()
    checked = {}
    for raw, line in sample.items():
        token = raw.decode("utf8")
        values = torch.tensor(list(map(float, line.rstrip().split(b" ")[1:])), dtype=torch.float32)
        assert values.shape == (300,) and torch.equal(values, vectors[token])
        assert vectors.itos[vectors.stoi[token]] == token
        checked[token] = vectors.stoi[token]
    assert len(checked) >= 10
    return dict(archive_sha256=digest(archive), text_sha256=h.hexdigest(), text_bytes=member.file_size,
                text_crc32=f"{crc:08x}", zip_crc_matches=True, shape=list(vectors.vectors.shape),
                text_rows=index+1, last_token=last_token, loaded_tokens=len(vectors.itos),
                unique_tokens=len(vectors.stoi), all_finite=True,
                sample_indices=checked, sample_max_abs_error=0.0)


def GloVe(name="840B", dim=300, cache=None, max_vectors=None, **kwargs):
    """Drop-in loader for the author's sole configured MIND-small GloVe call."""
    assert (name, dim) == ("840B", 300) and (max_vectors is None or max_vectors >= ROWS)
    assert torch.get_default_dtype() == torch.float32
    folder = Path(cache).resolve() if cache is not None else ROOT
    wheel = folder / WHEEL
    if digest(wheel) != SHA256:
        raise ValueError("Unexpected torchtext wheel digest")
    with zipfile.ZipFile(wheel) as package:
        source = package.read(MEMBER)
    report = dict(wheel=WHEEL, wheel_sha256=SHA256, torchtext="0.15.2", torch=torch.__version__,
                  source_sha256=hashlib.sha256(source).hexdigest(), source=MEMBER,
                  parser="original _infer_shape, Vectors.cache parsing loop and GloVe constructor",
                  omitted=["binary imports", "TLS override", "download", "pickle cache"],
                  max_vectors=max_vectors, fixture=check_fixture(source))
    result = reader(source)(name=name, dim=dim, cache=str(folder), max_vectors=max_vectors, **kwargs)
    report.update(check_real(folder, result))
    OUTPUT.parent.mkdir(exist_ok=True, parents=True)
    OUTPUT.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    return result
