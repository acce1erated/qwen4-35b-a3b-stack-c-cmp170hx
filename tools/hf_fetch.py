#!/usr/bin/env python3
"""Download files of one Hugging Face model repo at a pinned revision. Standard library + curl.

    python3 -I hf_fetch.py REPO REVISION DEST_DIR [FILE ...]

With no FILE, every file of the revision is fetched. A file already present with the size the
hub advertises is skipped. Each file is written to NAME.part and renamed when complete, so an
interrupted run resumes and an existing file (or hard link) is replaced, never edited in place.
"""
import json
import os
import subprocess
import sys

API = "https://huggingface.co/api/models/{repo}/revision/{rev}"
RESOLVE = "https://huggingface.co/{repo}/resolve/{rev}/{name}"


def remote_size(url):
    out = subprocess.run(["curl", "-sILm", "120", url], check=True,
                         capture_output=True).stdout.decode("utf-8", "replace")
    size = None
    for line in out.splitlines():
        k, _, v = line.partition(":")
        if k.strip().lower() in ("x-linked-size", "content-length") and v.strip().isdigit():
            if k.strip().lower() == "x-linked-size":
                return int(v)
            size = int(v)          # the last content-length is the final response's
    return size


def main():
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    repo, rev, dest, *names = sys.argv[1:]
    if not names:
        listing = subprocess.run(["curl", "-fsSLm", "120", API.format(repo=repo, rev=rev)],
                                 check=True, capture_output=True).stdout
        names = sorted(s["rfilename"] for s in json.loads(listing)["siblings"])
    for i, name in enumerate(names, 1):
        url = RESOLVE.format(repo=repo, rev=rev, name=name)
        path = os.path.join(dest, name)
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        size = remote_size(url)
        if size is not None and os.path.isfile(path) and os.path.getsize(path) == size:
            print(f"[{i}/{len(names)}] have {name}")
            continue
        print(f"[{i}/{len(names)}] get  {name} ({size if size is not None else '?'} bytes)", flush=True)
        subprocess.run(["curl", "-fL", "--retry", "5", "--retry-delay", "5", "-C", "-",
                        "-sS", "-o", path + ".part", url], check=True)
        if size is not None and os.path.getsize(path + ".part") != size:
            sys.exit(f"{name}: got {os.path.getsize(path + '.part')} bytes, hub says {size}")
        os.replace(path + ".part", path)


if __name__ == "__main__":
    main()
