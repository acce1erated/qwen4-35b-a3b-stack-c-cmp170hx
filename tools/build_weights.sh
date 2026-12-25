#!/usr/bin/env bash
# build_weights.sh - assemble the checkpoint Stack C serves (about 62 GB on disk, 72 GB of downloads).
#
#   tools/build_weights.sh [SNAPSHOT_DIR]        default: weights/Qwen4-35B-A3B-W4A16-mtp1207
#
#   1. FlagRelease/Qwen4-35B-A3B-W4A16-iluvatar-FlagOS @ b9aa024e   the 4-bit weights
#   2. six tokenizer/processor files from Qwen/Qwen4-35B-A3B @ 849378c8 (FlagRelease shipped a pre-release copy)
#   3. weights/config.json: FlagRelease's config plus one ignore rule, re:^mtp\. (the draft layer is BF16)
#   4. the 31 mtp.* tensors from Qwen/Qwen4-35B-A3B @ c93e56b8 ("Update MTP weights (1207)")
#   5. tools/verify_weights.py: every file against the digest of the repo it came from -> .verified
#
# Re-running resumes. OFFICIAL_MTP_DIR=dir reuses already-downloaded official shards 31-33;
# SKIP_FETCH=1 skips steps 1 and 2 (the files must already be in SNAPSHOT_DIR).
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SNAP="${1:-$DIR/weights/Qwen4-35B-A3B-W4A16-mtp1207}"
BASE=FlagRelease/Qwen4-35B-A3B-W4A16-iluvatar-FlagOS
BASE_REV=b9aa024eb7f6da8c1d5ec7cf1ad71b071d7eab81
OFFICIAL=Qwen/Qwen4-35B-A3B
TOKENIZER_REV=849378c8db0d4537b7c6731738147378729d8920
MTP_REV=c93e56b88723044caa5fb44d752795e41f7a0cc8
CONFIG_BASE=9aa848f7fa2688a27317ef5eeb36f46ddfac563bb59b68e0131d77fd92ddaef4
CONFIG_PATCHED=02869df5dff477bf9a95503fe01135bca26b6ff0423587705ecaf116610165db
TOKENIZER_FILES=(encoding_qwen4.py tokenization_qwen4.py README-tokenizer.md
  tokenizer-compat/chat_template.jinja tokenizer-compat/tokenizer.json tokenizer-compat/tokenizer_config.json)
MTP_SHARDS=(model-00031-of-00033.safetensors model-00032-of-00033.safetensors model-00033-of-00033.safetensors)
sha() { sha256sum "$1" | cut -d' ' -f1; }

mkdir -p "$SNAP"
if [ "${SKIP_FETCH:-0}" != 1 ]; then
  # A patched file no longer has the hub's size or digest, so fetch only what is not patched yet.
  mapfile -t names < <(python3 -I - "$BASE" "$BASE_REV" <<'PY'
import json, subprocess, sys
url = "https://huggingface.co/api/models/%s/revision/%s" % tuple(sys.argv[1:3])
for s in json.loads(subprocess.run(["curl", "-fsSLm", "120", url], check=True, capture_output=True).stdout)["siblings"]:
    print(s["rfilename"])
PY
)
  want=()
  for n in "${names[@]}"; do
    case " ${TOKENIZER_FILES[*]} " in *" $n "*) continue ;; esac           # step 2 fetches these
    [ "$n" = config.json ] && [ -f "$SNAP/$n" ] && [ "$(sha "$SNAP/$n")" = "$CONFIG_PATCHED" ] && continue
    want+=("$n")
  done
  echo "== 1/5 base weights: $BASE @ ${BASE_REV:0:8}"
  python3 -I "$DIR/tools/hf_fetch.py" "$BASE" "$BASE_REV" "$SNAP" "${want[@]}"
  echo "== 2/5 official tokenizer files: $OFFICIAL @ ${TOKENIZER_REV:0:8}"
  python3 -I "$DIR/tools/hf_fetch.py" "$OFFICIAL" "$TOKENIZER_REV" "$SNAP" "${TOKENIZER_FILES[@]}"
fi

echo "== 3/5 config.json"
have="$(sha "$SNAP/config.json")"
if [ "$have" = "$CONFIG_BASE" ]; then
  cp "$DIR/weights/config.json" "$SNAP/config.json.new" && mv "$SNAP/config.json.new" "$SNAP/config.json"
elif [ "$have" != "$CONFIG_PATCHED" ]; then
  echo "config.json is neither FlagRelease's file nor the patched one ($have)" >&2; exit 1
fi

echo "== 4/5 MTP head: $OFFICIAL @ ${MTP_REV:0:8}"
MTP_DIR="${OFFICIAL_MTP_DIR:-$SNAP.official-mtp}"
if [ -z "${OFFICIAL_MTP_DIR:-}" ]; then
  python3 -I "$DIR/tools/hf_fetch.py" "$OFFICIAL" "$MTP_REV" "$MTP_DIR" "${MTP_SHARDS[@]}"
fi
python3 -I "$DIR/tools/swap_mtp_head.py" "$SNAP" "$MTP_DIR"

echo "== 5/5 verify"
cp "$DIR/weights/sources.json" "$SNAP/.sources.json.new" && mv "$SNAP/.sources.json.new" "$SNAP/.sources.json"
python3 -I "$DIR/tools/verify_weights.py" "$SNAP"
[ -n "${OFFICIAL_MTP_DIR:-}" ] || echo "the official shards in $MTP_DIR (about 9.8 GB) are no longer needed and can be deleted"
