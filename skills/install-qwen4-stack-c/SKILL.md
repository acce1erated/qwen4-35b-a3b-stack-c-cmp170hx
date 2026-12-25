---
name: install-qwen4-stack-c
description: Install, start and verify the Qwen4-35B-A3B "Stack C" vLLM server from this repository on an 80 GiB hardware-unlocked CMP 170HX, then measure it against the reference figures. Use when asked to set up, install, launch, benchmark or troubleshoot this repository's server.
---

# Install Qwen4-35B-A3B Stack C

Work from the root of this repository. The README is the reference; this file is the procedure.
Run the steps in order and do not start a step until the one before it has passed its check.

## Rules

- Ask the user before any of these: stopping or killing anything that holds GPU memory, any
  command needing root, changing the driver, the container toolkit, the power limit or GPU clocks,
  serving on anything other than 127.0.0.1, deleting files you did not create.
- Never send SIGKILL to the server or its container (`docker kill` without `-s TERM`,
  `docker rm -f`, `kill -9`). On this card it risks an Xid 31 hang. Use `./run.sh stop`.
- Do not edit anything under `overlay/`, `shortlists/` or `weights/config.json`, and do not use
  a different vLLM build. They only fit vLLM `f247de72`.
- Put host-specific settings in `config/local.env` (copy from `config/local.env.example`). Do not
  edit `config/stack-c.env`.
- Report what you measured, with numbers. If a check fails, say which and show the output; do not
  move on.

## 1. Preflight the machine

Run these and compare with the "Reference environment" table in the README.

```bash
nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used,power.limit,temperature.gpu --format=csv
nvidia-smi --query-compute-apps=pid,name,used_memory --format=csv
docker info --format '{{.ServerVersion}}'; nvidia-ctk --version
bash --version | head -1; python3 --version; curl --version | head -1
free -g | sed -n 2p; df -h . | tail -1; nproc
```

Pass when all of these hold:

- `memory.total` is 81920 MiB. If it is about 8 GiB the card is not unlocked: stop and tell the user.
- `memory.used` is under 1024 MiB. If not, report which processes hold it and ask.
- At least 85 GB free on the disk holding this repository; bash 4.4 or later; `python3`, `curl`,
  `docker` present and `docker info` works without sudo.

## 2. Engine image

```bash
docker pull vllm/vllm-openai:qwen4
docker image inspect vllm/vllm-openai:qwen4 --format '{{ index .Config.Labels "ai.vllm.build.commit" }}'
```

Pass when it prints `f247de72ba79b767ef778ec3b8ae042f77f56c13`. If it prints another commit, pull
the pinned build and tag it:

```bash
docker pull vllm/vllm-openai@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286
docker tag  vllm/vllm-openai@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286 vllm/vllm-openai:qwen4
```

Then check the container can see the card:

```bash
docker run --rm --gpus all --entrypoint nvidia-smi vllm/vllm-openai:qwen4
```

If this fails, or step 5 later dies with "CUDA unknown error", the container toolkit's CDI spec
names a different driver than the one loaded. Show the user the `EXTRA_DOCKER_ARGS` block in
`config/local.env.example`, find the matching userspace library folder on this host, and put the
adjusted line in `config/local.env`. Regenerating the CDI spec is the real fix and needs root: ask.

## 3. Checkpoint

```bash
tools/build_weights.sh 2>&1 | tee build-weights.log
```

Downloads about 72 GB; allow hours on a slow link and run it so it survives your own timeout
(background it and poll the log). It resumes when re-run. Pass when the last lines read
`OK 56 files (4 locally patched), 65.99 GB, every digest matches its source`.

- If the user already has the checkpoint, set `QWEN4_MODEL_DIR=<dir>` in `config/local.env` and
  run `python3 -I tools/verify_weights.py <dir>` instead.
- A digest mismatch means a damaged download: delete only the named file and re-run.
- The folder `weights/*.official-mtp` (9.8 GB) can be deleted after a pass.

## 4. Preflight the package

```bash
sha256sum -c --quiet SHA256SUMS && echo files-intact
./run.sh --check
./run.sh --print | head -40
```

Pass when `--check` prints `preflight ok: ... 15 overlay files`.

## 5. Start

The server runs in the foreground, so start it in the background with its log in a file, or
install `systemd/qwen4-stack-c.service` (edit its two paths first) if the user wants it to persist.

```bash
nohup ./run.sh > server.log 2>&1 &
until ./run.sh status | grep -q ready; do sleep 15; ./run.sh status; docker ps --format '{{.Names}}' | grep -q qwen4-a3b-vllm || { tail -40 server.log; break; }; done
```

Expect about 5 minutes with compiled kernels and longer on the first start (it compiles 57 CuTe
kernels and Triton kernels into `cache-vllm/`). Pass when status says ready and the log shows all of:

```bash
grep -E 'gdn-128 enabled|Quantized a nvfp4 copy of the lm_head|GPU KV cache size|Model loading took|Application startup complete' server.log
```

- `GPU KV cache size` is at least 500,000 tokens (reference: 518,907).
- If the server exits because the cache is smaller than the window, something else is using card
  memory, or the settings are not the defaults. Do not lower the window without asking.

## 6. Smoke test

```bash
curl -s http://127.0.0.1:8000/v1/models | python3 -c 'import json,sys; d=json.load(sys.stdin)["data"][0]; print(d["id"], d["max_model_len"])'
curl -s http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"Qwen4-35B-A3B","messages":[{"role":"user","content":"Reply with the single word ready."}],"max_tokens":400}'
```

Pass when the first prints `Qwen4-35B-A3B 500000` and the second returns a message whose content
is "ready" (reasoning arrives separately in `reasoning_content`).

## 7. Measure

Warm up first: on a fresh cache several kernels compile on first use and would be counted.

```bash
python3 bench/replay.py http://127.0.0.1:8000 runs/warmup 50000
python3 bench/replay.py http://127.0.0.1:8000 runs/replay-1
```

The second run takes about 7 minutes and prints one row per context size. Compare with the
reference (`bench/README.md` explains every column):

| Column | Reference | Verdict |
|---|---|---|
| `ms/step` (one stream) | 11.0-11.5 | The fair comparison. More than about 12.5 means the machine is slower: check power cap and temperature in `runs/replay-1/gpu.csv`, `kcompactd0` CPU use, and the CPU model |
| `c1 tok/s` | 430-485 per size, single pass | Swings about 20% with draft acceptance. Run three passes before calling it slow |
| `acc/dr` | about 4.5-5.1 | Much lower means the shortlist or draft settings are not active: re-check step 5's log lines |
| `cold s (tok/s)` | 12,900-14,700 tok/s | Prefill; the part most sensitive to the power cap |
| `tool` | `all_parse: True` | |
| end of row | no `INCOMPLETE` | |

Only if the user wants concurrency figures: stop the server, set `SEQS=16` and
`QWEN4_CONTEXT=475000` in `config/local.env`, start again, and run
`python3 bench/sweep.py http://127.0.0.1:8000 runs/sweep.json`.

## 8. Report

Tell the user, in this order: whether it is running and on which address; the KV cache size and
window; the replay table with the reference beside it and `ms/step` called out; anything from
step 1 that differed from the reference environment; anything you changed in `config/local.env`;
anything you skipped. Leave the server running unless asked to stop it (`./run.sh stop`).

## Troubleshooting

| Symptom | Cause | Action |
|---|---|---|
| `image ... was built from ...` | the tag moved | pull by digest (step 2) |
| `checkpoint not verified` | build not finished | step 3 |
| `the GPU already holds N MiB` | another process on the card | report it and ask; `FORCE=1` only if the user says so |
| "CUDA unknown error" in the container | CDI spec and driver disagree | step 2, last paragraph |
| `no parameter w2_weight` while loading | unpatched `config.json` | re-run step 3 |
| exits after "GPU KV cache size" below the window | card memory short | free the card; with 16 requests use a 475,000 window |
| "Using default MoE config" warning | card name differs from the shipped file names | harmless; optionally copy a file in `config/moe/` to the name in the warning |
| "Triton kernel JIT compilation during inference" | first use of a kernel shape | expected once per shape; warm up before measuring |
| first start seems hung after "Model loading took" | compiling kernels | wait; watch `cache-vllm/` grow |
