#!/usr/bin/env python3
"""Verify a model snapshot against the hub digests of the repos it came from.

Reads .sources.json in the snapshot (written by overlay_official_tokenizer.sh or
by hand) and checks every file: LFS files against the SHA-256 the hub advertises
in `x-linked-etag`, plain git files against their git-blob SHA-1, and all sizes.
On success writes `.verified`, which runtime/launch.sh requires before serving.
Standard library only; read-only apart from the marker.

    python3 -I verify_weights.py SNAPSHOT_DIR [--workers 4]
"""
import concurrent.futures
import hashlib
import json
import os
import re
import subprocess
import sys

API = "https://huggingface.co/api/models/{repo}/revision/{rev}"
RESOLVE = "https://huggingface.co/{repo}/resolve/{rev}/{name}"


def siblings(repo, rev):
    req = subprocess.run(["curl", "-fsSLm", "120", API.format(repo=repo, rev=rev)],
                         check=True, capture_output=True).stdout
    return {s["rfilename"]: s.get("size") for s in json.loads(req)["siblings"]}


def remote_digest(repo, rev, name):
    """(etag, size) advertised by the hub for one file, via HEAD without following redirects."""
    out = subprocess.run(["curl", "-sIm", "120", "-o", "/dev/null", "-D", "-",
                          RESOLVE.format(repo=repo, rev=rev, name=name)],
                         check=True, capture_output=True).stdout.decode("utf-8", "replace")
    etag = size = None
    for line in out.splitlines():
        k, _, v = line.partition(":")
        k = k.strip().lower()
        if k == "x-linked-etag":
            etag = v.strip().strip('"')
        elif k == "x-linked-size":
            size = int(v.strip())
    return etag, size


def local_digest(path):
    data = open(path, "rb").read()
    return hashlib.sha256(data).hexdigest(), hashlib.sha1(
        b"blob %d\0" % len(data) + data).hexdigest()


def check(path, name, repo, rev):
    etag, rsize = remote_digest(repo, rev, name)
    lsize = os.path.getsize(path)
    if rsize is not None and lsize != rsize:
        return f"size {lsize} != hub {rsize}"
    if not etag:
        return f"hub gave no digest for {name}"
    sha256, blob = local_digest(path)
    want = sha256 if re.fullmatch(r"[0-9a-f]{64}", etag) else blob
    if want != etag:
        return f"digest {want[:12]}... != hub {etag[:12]}..."
    return None


def main():
    snap = sys.argv[1]
    workers = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 6
    src = json.load(open(os.path.join(snap, ".sources.json")))
    base = src["base"]
    overlays = src.get("overlays", {})
    files = {n: (base["repo"], base["revision"]) for n in siblings(base["repo"], base["revision"])
             if n not in overlays}
    for n, o in overlays.items():
        files[n] = (o["repo"], o["revision"])
    # Local patches (recorded in .sources.json with their digest) replace the hub copy of a file.
    local = src.get("local_patches", {})
    for n in local:
        files.pop(n, None)
    marker = os.path.join(snap, ".verified")
    if os.path.exists(marker):
        os.remove(marker)  # never serve on a stale verification
    bad = []
    for n, patch in local.items():
        p = os.path.join(snap, n)
        got = hashlib.sha256(open(p, "rb").read()).hexdigest() if os.path.isfile(p) else None
        if got != patch["sha256"]:
            bad.append(f"{n}: local patch digest {got} != recorded {patch['sha256']}")
    for n in files:
        if not os.path.isfile(os.path.join(snap, n)):
            sys.exit(f"MISSING {n}")
    jobs = [(os.path.join(snap, n), n, *files[n]) for n in sorted(files)]
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for job, err in zip(jobs, ex.map(lambda j: check(*j), jobs)):
            if err:
                bad.append(err)
    if bad:
        print("FAILED %d files:\n%s" % (len(bad), "\n".join(bad)))
        sys.exit(1)
    total = sum(os.path.getsize(j[0]) for j in jobs) + sum(os.path.getsize(os.path.join(snap, n)) for n in local)
    with open(marker, "w") as f:
        f.write(f"base={base['repo']}@{base['revision']}\noverlays={len(overlays)}\nlocal_patches={len(local)}\n"
                f"files={len(jobs) + len(local)}\nbytes={total}\n"
                "method=hub x-linked-etag (sha256 / git blob); local patches against recorded sha256\n")
    print(f"OK {len(jobs) + len(local)} files ({len(local)} locally patched), {total / 1e9:.2f} GB, "
          f"every digest matches its source -> {marker}")


if __name__ == "__main__":
    main()
