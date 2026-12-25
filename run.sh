#!/usr/bin/env bash
# run.sh - start Qwen4-35B-A3B "Stack C" (vLLM, MTP depth 7) on an 80 GiB CMP 170HX.
#
#   ./run.sh            preflight, then run the server in the foreground (Ctrl-C or ./run.sh stop ends it)
#   ./run.sh --print    print the docker command it would run, one token per line
#   ./run.sh --check    preflight only
#   ./run.sh stop       send the server one SIGTERM and wait (never SIGKILL: Xid 31 risk on this card)
#   ./run.sh status
#   ./run.sh [extra vllm serve args]
#
# Settings: config/stack-c.env. Host-specific overrides: config/local.env.
set -euo pipefail
PROJECT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
[ -f "$PROJECT/config/local.env" ] && source "$PROJECT/config/local.env"
# shellcheck disable=SC1091
source "$PROJECT/config/stack-c.env"

OVERLAY="$PROJECT/overlay/vllm"
PKG=/usr/local/lib/python3.14/dist-packages/vllm     # where vLLM lives inside the image
MIDDLEWARE="$PROJECT/runtime/profiles_middleware.py"
PROFILES_FILE="$PROJECT/config/profiles.json"
MOE_CONFIGS="$PROJECT/config/moe"

die() { echo "ERROR: $*" >&2; exit 1; }
json_ok() { python3 -I -c 'import json,sys; json.loads(sys.argv[1])' "$1" 2>/dev/null || die "not JSON: $1"; }
container_up() { [ "$(docker inspect -f '{{.State.Running}}' "$QWEN4_CONTAINER" 2>/dev/null)" = true ]; }

MODE=run
case "${1:-}" in
  --print) MODE=print; shift ;;
  --check) MODE=check; shift ;;
  stop)
    container_up || { echo "not running"; exit 0; }
    docker kill -s TERM "$QWEN4_CONTAINER" >/dev/null
    for _ in $(seq 150); do container_up || { echo "stopped"; exit 0; }; sleep 1; done
    die "container $QWEN4_CONTAINER still exiting after 150 s; not escalating to SIGKILL" ;;
  status)
    if curl -sf -m 2 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then echo "running and ready on port $PORT"
    elif container_up; then echo "running, still loading"
    else echo "not running"; fi
    exit 0 ;;
  -h|--help) sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
esac

# --- preflight -----------------------------------------------------------------------------
command -v docker >/dev/null 2>&1 || die "docker not found"
[ -d "$OVERLAY" ] || die "overlay missing: $OVERLAY"
mapfile -t overlay_files < <(cd "$OVERLAY" && find . -type f -name '*.py' | sed 's|^\./||' | LC_ALL=C sort)
[ "${#overlay_files[@]}" = 15 ] || die "expected 15 overlay files under $OVERLAY, found ${#overlay_files[@]}"
[ -f "$MIDDLEWARE" ] && [ -f "$PROFILES_FILE" ] || die "profiles missing: $MIDDLEWARE / $PROFILES_FILE"
shortlist_host=""
if [ -n "$QWEN4_DRAFT_SHORTLIST" ]; then
  shortlist_host="$PROJECT/shortlists/$(basename "$QWEN4_DRAFT_SHORTLIST")"
  [ -f "$shortlist_host" ] || die "shortlist missing: $shortlist_host"
fi
json_ok "$SPEC_CONFIG"; json_ok "$MM_LIMITS"
case "$QWEN4_REASONING_EFFORT" in xhigh|high|low|off) ;; *) die "QWEN4_REASONING_EFFORT must be xhigh, high, low or off" ;; esac
if [ "$MODE" != print ]; then
  docker info >/dev/null 2>&1 || die "the docker daemon is not reachable"
  built="$(docker image inspect --format '{{ index .Config.Labels "ai.vllm.build.commit" }}' "$QWEN4_IMAGE" 2>/dev/null)" \
    || die "image $QWEN4_IMAGE is not pulled: docker pull $QWEN4_IMAGE"
  [ "$built" = "$QWEN4_IMAGE_COMMIT" ] || die "image $QWEN4_IMAGE was built from ${built:-an unknown commit}; the overlay files were written for $QWEN4_IMAGE_COMMIT"
  [ -f "$QWEN4_MODEL_DIR/model.safetensors.index.json" ] || die "model directory not found: $QWEN4_MODEL_DIR (tools/build_weights.sh)"
  [ -f "$QWEN4_MODEL_DIR/.verified" ] || die "checkpoint not verified: python3 -I tools/verify_weights.py $QWEN4_MODEL_DIR"
  container_up && die "the server container $QWEN4_CONTAINER is already running (./run.sh stop)"
  if [ "${FORCE:-0}" != 1 ]; then
    used="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -n 1 | tr -d ' ')"
    [ "${used:-0}" -le 1024 ] || die "the GPU already holds ${used} MiB; free the card first, or FORCE=1"
  fi
fi
[ "$MODE" = check ] && { echo "preflight ok: $QWEN4_IMAGE ($built), $QWEN4_MODEL_DIR, ${#overlay_files[@]} overlay files"; exit 0; }

# --- container: mounts and environment -----------------------------------------------------
[ "$MODE" = print ] || mkdir -p "$QWEN4_CACHE"
mounts=(-v "$QWEN4_MODEL_DIR:/model:ro" -v "$QWEN4_CACHE:/cache"
        -v "$MIDDLEWARE:/app/profiles_middleware.py:ro" -v "$PROFILES_FILE:/app/profiles.json:ro"
        -v "$MOE_CONFIGS:/moe-configs:ro")
for f in "${overlay_files[@]}"; do mounts+=(-v "$OVERLAY/$f:$PKG/$f:ro"); done
[ -n "$shortlist_host" ] && mounts+=(-v "$PROJECT/shortlists:/shortlists:ro")
[ -n "$QWEN4_DFLASH_DIR" ] && mounts+=(-v "$QWEN4_DFLASH_DIR:/qwen4-dflash2:ro")

envs=(-e HF_HUB_OFFLINE=1 -e TOKENIZERS_PARALLELISM=false -e OMP_NUM_THREADS=1 -e "MAX_JOBS=$MAX_JOBS"
      # The n-gram table is a 38 GiB allocation; keep PyTorch from rounding large pinned blocks up.
      -e "PYTORCH_ALLOC_CONF=${PYTORCH_ALLOC_CONF:-pinned_max_round_threshold_mb:1024,pinned_max_cached_size_mb:1024}"
      -e "QWEN4_SERVED_NAME=$QWEN4_SERVED_NAME" -e QWEN4_PROFILES=/app/profiles.json -e PYTHONPATH=/app
      -e VLLM_TUNED_CONFIG_FOLDER=/moe-configs
      # Switches read by the SM80 overlay. The first five are inherited from the DFlash setup the
      # overlay was written for and were set in every Stack C measurement.
      -e VLLM_MARLIN_USE_ATOMIC_ADD=1 -e QWEN4_DRAFT_LM_HEAD_MARLIN=i8_hybrid -e QWEN4_DRAFT_MLP_MARLIN=w8
      -e QWEN4_TARGET_LM_HEAD_MARLIN=off -e QWEN4_TARGET_ATTN_W8A16=0
      -e "QWEN4_GDN_TRITON_STATE=$QWEN4_GDN_TRITON_STATE")
[ -n "$QWEN4_DRAFT_SHORTLIST" ] && envs+=(-e "QWEN4_DRAFT_SHORTLIST=$QWEN4_DRAFT_SHORTLIST")
if [ -n "$QWEN_API_KEY" ]; then export VLLM_API_KEY="$QWEN_API_KEY"; envs+=(-e VLLM_API_KEY); fi   # by name: the value stays out of the command line
# shellcheck disable=SC2206
extra=($EXTRA_DOCKER_ARGS)

# --- vllm serve arguments ------------------------------------------------------------------
if [ "$QWEN4_ENGRAM_OFFLOAD" = 1 ]; then engram='{"cpu_offload":true}'; else engram='{"cpu_offload":false}'; fi
sampling="$(python3 -I - "$PROFILES_FILE" "$QWEN4_DEFAULT_PROFILE" <<'PY'
import json, sys
print(json.dumps(json.load(open(sys.argv[1]))[sys.argv[2]]["sampling"]))
PY
)"

cmd=(docker run --rm --name "$QWEN4_CONTAINER" --network host --ipc=host --gpus all
     --user "$(id -u):$(id -g)" -e HOME=/cache
     "${mounts[@]}" "${envs[@]}" "${extra[@]}"
     "$QWEN4_IMAGE" /model
     --served-model-name "$QWEN4_SERVED_NAME"
     --host "$HOST" --port "$PORT"
     --trust-remote-code
     --dtype bfloat16
     --tensor-parallel-size 1
     --max-model-len "$QWEN4_CONTEXT"
     --max-num-seqs "$SEQS"
     --gpu-memory-utilization "$QWEN4_GPU_MEMORY"
     --enable-prefix-caching
     --engram-config "$engram"
     --enable-auto-tool-choice --tool-call-parser qwen4 --reasoning-parser qwen4
     --default-chat-template-kwargs "{\"reasoning_effort\":\"$QWEN4_REASONING_EFFORT\"}"
     --middleware profiles_middleware.ProfileMiddleware
     --max-num-batched-tokens "$BATCH_TOKENS"
     --limit-mm-per-prompt "$MM_LIMITS"
     --trust-request-mm-kwargs
     --media-io-kwargs '{"video": {"num_frames": -1}}'
     --disable-flashinfer-autotune
     --override-generation-config "$sampling"
     --enable-per-request-metrics --per-request-spec-decode-metrics summary --enable-prompt-tokens-details
     --speculative-config "$SPEC_CONFIG"
     "$@")

if [ "$MODE" = print ]; then printf '%s\n' "${cmd[@]}"; exit 0; fi
echo "[stack-c] model=$QWEN4_MODEL_DIR image=$QWEN4_IMAGE ($built) window=$QWEN4_CONTEXT requests=$SEQS on $HOST:$PORT" >&2
echo "[stack-c] start-up takes about 5 minutes; the first start also compiles kernels into $QWEN4_CACHE" >&2
exec "${cmd[@]}"
