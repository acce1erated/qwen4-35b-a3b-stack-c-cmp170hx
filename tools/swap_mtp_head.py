#!/usr/bin/env python3
"""Put Qwen's 2026-12-07 MTP draft head into the W4A16 snapshot. Standard library only.

    python3 -I swap_mtp_head.py SNAPSHOT_DIR OFFICIAL_DIR

SNAPSHOT_DIR  the FlagRelease W4A16 snapshot (shards 31-33 hold the 31 BF16 mtp.* tensors)
OFFICIAL_DIR  model-00031..00033-of-00033.safetensors of Qwen/Qwen4-35B-A3B at revision
              c93e56b88723044caa5fb44d752795e41f7a0cc8 ("Update MTP weights (1207)")

Every mtp.* tensor in the snapshot is overwritten with the same-named tensor from the official
shards (dtype, shape and byte length must match). Headers, offsets and all other tensors are
untouched. The work is done on a copy that replaces the shard when finished, and the result must
have the recorded SHA-256, so a wrong or partial input cannot produce a served file.
"""
import hashlib
import json
import os
import shutil
import struct
import sys

SHARDS = ["model-000%d-of-00033.safetensors" % n for n in (31, 32, 33)]
BASE = {   # FlagRelease/Qwen4-35B-A3B-W4A16-iluvatar-FlagOS @ b9aa024e
    SHARDS[0]: "12a12f82a5b0111718f82a8742dfdd88b93b82ced426b1fd747e80305698be37",
    SHARDS[1]: "1a535dad19f074d66915ba9e85c607d0fc73f1963e11bda404a3ab95cf2c78aa",
    SHARDS[2]: "7b27527a1f04ce3715c94f1aa7bdb985565675e6f8f6dee4c9ecd7024e70c93d",
}
PATCHED = {
    SHARDS[0]: "e72fd78cd9a1c23b49a674c2c62ce048f12b3bb4cdab352f95a30969eb57773b",
    SHARDS[1]: "a09f2be3acf39e0f5fe81077bb5d5fe6cb596e9b2160eed7e67fdc08e6abb6d0",
    SHARDS[2]: "d70676ab7347288beae1869c052b90d1c14e067457af79f48123254be7f68709",
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def header(path):
    """{tensor name: (dtype, shape, absolute offset, length)} of one safetensors file."""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        meta = json.loads(f.read(n))
    return {k: (v["dtype"], v["shape"], 8 + n + v["data_offsets"][0], v["data_offsets"][1] - v["data_offsets"][0])
            for k, v in meta.items() if k != "__metadata__"}


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    snap, official = sys.argv[1:]
    source = {}
    for s in SHARDS:
        p = os.path.join(official, s)
        for name, info in header(p).items():
            if name.startswith("mtp."):
                source[name] = (p,) + info
    if not source:
        sys.exit(f"no mtp.* tensors in {official}")
    total = 0
    for s in SHARDS:
        path = os.path.join(snap, s)
        have = sha256(path)
        if have == PATCHED[s]:
            print(f"{s}: already patched")
            continue
        if have != BASE[s]:
            sys.exit(f"{s}: sha256 {have} is neither the base file nor the patched file")
        tmp = path + ".swap"
        shutil.copyfile(path, tmp)
        n = 0
        with open(tmp, "r+b") as out:
            for name, (dtype, shape, off, length) in header(tmp).items():
                if not name.startswith("mtp."):
                    continue
                if name not in source:
                    sys.exit(f"{name}: not in the official shards")
                src, sdtype, sshape, soff, slength = source[name]
                if (sdtype, sshape, slength) != (dtype, shape, length):
                    sys.exit(f"{name}: {sdtype}{sshape} in the official shard, {dtype}{shape} in the snapshot")
                with open(src, "rb") as f:
                    f.seek(soff)
                    out.seek(off)
                    left = length
                    while left:
                        block = f.read(min(left, 1 << 24))
                        if not block:
                            sys.exit(f"{name}: official shard is truncated")
                        out.write(block)
                        left -= len(block)
                n += 1
        got = sha256(tmp)
        if got != PATCHED[s]:
            os.remove(tmp)
            sys.exit(f"{s}: patched sha256 {got} != recorded {PATCHED[s]} (wrong official revision?)")
        os.replace(tmp, path)
        total += n
        print(f"{s}: replaced {n} mtp.* tensors, sha256 matches the record")
    print(f"done ({total} tensors replaced in this run)")


if __name__ == "__main__":
    main()
