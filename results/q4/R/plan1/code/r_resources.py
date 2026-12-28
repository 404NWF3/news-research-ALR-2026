"""Fetch the pinned repository and public vector files only inside the R Colab VM."""
import argparse
from pathlib import Path
import json
import subprocess
from zipfile import ZipFile

from r_runner import sha, save, COMMIT, REMOTE

WORK = Path("/content/crown_r_work")
PUBLIC = WORK / "archive"
GLOVE = Path("/content/glove")
ZIP = "glove.840B.300d.zip"
TXT = "glove.840B.300d.txt"
GLOVE_URLS = ["https://huggingface.co/stanfordnlp/glove/resolve/main/"+ZIP]
OFFICIAL_SHA = "f47355dd5b267bd10f08671e513790690233c76a9ffd73aa915d78f894a8912e"
WIKI = "https://mind201910.blob.core.windows.net/knowledge-graph/wikidata-graph.zip"


def fetch(url, path, timeout):
    return subprocess.run(["curl", "-fLSs", "--retry", "2", "--connect-timeout", "25", "--max-time",
                           str(timeout), "-o", str(path), url], capture_output=True, text=True)


def resources():
    PUBLIC.mkdir(parents=True, exist_ok=True)
    GLOVE.mkdir(exist_ok=True)
    ref = WORK / "upstream"
    if not ref.exists():
        subprocess.run(["git", "clone", "-q", "--no-checkout", REMOTE, str(ref)], check=True)
    subprocess.run(["git", "-C", str(ref), "checkout", "-q", "--detach", COMMIT], check=True)
    assert subprocess.check_output(["git", "-C", str(ref), "rev-parse", "HEAD"], text=True).strip() == COMMIT
    info = dict(upstream=REMOTE, commit=COMMIT, wikidata_url=WIKI)
    subprocess.run(["python", "-m", "pip", "download", "-q", "--no-deps", "--python-version", "310",
                    "--platform", "manylinux1_x86_64", "--abi", "cp310", "torchtext==0.15.2",
                    "--dest", str(GLOVE)], check=True)
    wheel, = GLOVE.glob("torchtext-0.15.2-*.whl")
    info["torchtext_wheel_sha256"] = sha(wheel)
    assert info["torchtext_wheel_sha256"] == "d265a648722164043bd76e59a8d49a44a96a2f4f74e5e1f84801c047db9f20ce"
    graph_zip = WORK / "wiki.zip"
    check = fetch(WIKI, graph_zip, 180)
    if check.returncode == 0:
        with ZipFile(graph_zip) as src:
            member, = [p for p in src.namelist() if Path(p).name == "wikidata-graph.tsv"]
            import shutil
            with src.open(member) as fh, (WORK/"wikidata-graph.tsv").open("wb") as f:
                shutil.copyfileobj(fh, f)
        info["wikidata_sha256"] = sha(WORK/"wikidata-graph.tsv")
    else:
        info["wikidata_unavailable"] = check.stderr.strip()
    save(PUBLIC / "source_resources.json", info)
    print("Pinned commit, checked wheel and wiki", info, flush=True)
    vectors()


def vectors():
    info = json.loads((PUBLIC / "source_resources.json").read_text())
    z = GLOVE / ZIP
    for url in GLOVE_URLS:
        if not z.exists() or z.stat().st_size < 1_000_000_000:
            proc = fetch(url, z, 1800)
            if proc.returncode:
                print(proc.stderr, flush=True)
                continue
        try:
            assert z.stat().st_size == 2176768976 and sha(z) == OFFICIAL_SHA
            with ZipFile(z) as src:
                # Extraction streams through the CRC check in ZipExtFile.
                item = src.getinfo(TXT)
                assert item.file_size > 4_000_000_000
                src.extract(TXT, GLOVE)
                assert (GLOVE / TXT).stat().st_size == item.file_size
            break
        except Exception as err:
            print(repr(err), flush=True)
            z.unlink(missing_ok=True)
    else:
        raise RuntimeError("No intact Stanford GloVe archive")
    info.update(glove_url=url, zip_sha256=sha(z), zip_bytes=z.stat().st_size,
                lfs_metadata="https://huggingface.co/api/models/stanfordnlp/glove?blobs=true",
                published_sha256=OFFICIAL_SHA,
                txt_sha256=sha(GLOVE / TXT), txt_bytes=item.file_size, txt_crc32=f"{item.CRC:08x}",
                zip_crc_passed=True)
    save(PUBLIC / "source_resources.json", info)
    print("GloVe ready", info, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--vectors-only", action="store_true")
    vectors() if parser.parse_args().vectors_only else resources()
