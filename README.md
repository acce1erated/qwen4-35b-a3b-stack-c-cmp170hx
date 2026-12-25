# Qwen4-35B-A3B "Stack C" on the 80 GiB CMP 170HX

A vLLM serving configuration for Qwen4-35B-A3B (4-bit W4A16 weights) on a single hardware-unlocked
80 GiB NVIDIA CMP 170HX (GA100, sm_80, 128 SMs). One stream decodes at about 460 tokens per second
with a 500,000-token window; the same server with no speculative decoding does about 142.

This repository holds everything except the model weights and the engine image: the launcher, the
settings, 15 replacement vLLM source files, the draft vocabulary shortlist, and a script that
downloads the weights and applies the two small changes they need.

## Measured

Frozen benchmark, 1,700 forced output tokens per request, context sizes 50K to 430K, three pooled
passes per figure. Tokens per second received by the client, whole turn.

| Run | 50K | 150K | 250K | 430K | Mean | Two streams, per stream |
|---|---|---|---|---|---|---|
| 1 | 482.9 | 429.5 | 460.1 | 460.0 | 458.1 | 320.4-382.6 |
| 2 | 474.6 | 485.9 | 449.4 | 474.8 | 471.2 | 289.9-383.5 |
| No drafting (reference) | 147.2 | 142.0 | 140.8 | 137.6 | 141.9 | |

- Step time 11.0-11.5 ms; cold prefill 13,000-14,700 tokens per second; KV cache 518,907 tokens.
- Forced output overstates everyday speed: the model repeats tool calls and drafts are accepted
  more often. When the model stops on its own, the same stack measured 362-377 tokens per second
  (reasoning-heavy requests 311-336, tool-call requests 553-599).
- Single turns range widely (356-584 in one later pass) with how many drafted tokens are accepted.
- The scripts and frozen tasks that produced these figures are in `bench/` (`bench/README.md`).

## What Stack C is

| Part | Setting |
|---|---|
| Weights | `FlagRelease/Qwen4-35B-A3B-W4A16-iluvatar-FlagOS` @ `b9aa024e`: INT4 group-32 experts, INT8 group-128 attention and linear-attention projections, BF16 elsewhere |
| Draft head | Qwen's 2026-12-07 MTP weights (`Qwen/Qwen4-35B-A3B` @ `c93e56b8`), BF16 |
| Engine | `vllm/vllm-openai:qwen4`, built from vLLM `f247de72` |
| Kernels | SM80 overlay `snailbrainx/qwen4-35b-sm80` @ `fe4228b`, plus four files changed here (`NOTICE`) |
| n-gram table | on the card (`--engram-config '{"cpu_offload":false}'`) |
| Drafting | MTP depth 7, sampled drafts, index sharing on |
| Draft output head | 4-bit NVFP4 copy, used for drafting only |
| Draft vocabulary | 65,536-token shortlist (`QWEN4_DRAFT_SHORTLIST`) |
| Linear-attention state | 128-program Triton routine (`QWEN4_GDN_TRITON_STATE=1`) |
| Capacity | 4 concurrent requests, 500,000-token window, memory share 0.975, batch 8192 |

The target model's weights, quantisation, sampling and verification are stock; every change is on
the drafting side or in kernel routines. `./run.sh --print` shows the exact command.

## Requirements

- An 80 GiB CMP 170HX with nothing else on it (the server uses about 78 GiB). Not tested on any
  other card; an A100 80 GB is the same GPU family but was not measured.
- Docker with the NVIDIA container toolkit, `curl`, `python3`.
- About 85 GB of disk: 62 GB for the checkpoint, 10 GB of temporary download, the image.
- The image `vllm/vllm-openai:qwen4` at the build commit above. The overlay files replace files
  of that exact build; `run.sh` refuses any other.

## Step by step

**1. Check the card and Docker.** The card must be empty and the container toolkit working.

```bash
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv
docker run --rm --gpus all --entrypoint nvidia-smi vllm/vllm-openai:qwen4    # pulls the image if needed
```

**2. Get this repository and the engine image.**

```bash
git clone <this repository> && cd qwen4-35b-a3b-stack-c-cmp170hx
docker pull vllm/vllm-openai:qwen4
docker image inspect vllm/vllm-openai:qwen4 --format '{{ index .Config.Labels "ai.vllm.build.commit" }}'
# must print f247de72ba79b767ef778ec3b8ae042f77f56c13
```

**3. Build the checkpoint.** Downloads about 72 GB, applies the two changes and verifies every
file. Safe to re-run after an interruption.

```bash
tools/build_weights.sh
# ends with: OK 56 files (4 locally patched), 65.99 GB, every digest matches its source
```

To use a checkpoint that already exists elsewhere, set `QWEN4_MODEL_DIR` in `config/local.env`.

**4. Preflight.**

```bash
./run.sh --check      # preflight ok: vllm/vllm-openai:qwen4 (f247de72...), <checkpoint>, 15 overlay files
./run.sh --print      # the exact docker command, one token per line
```

**5. Start.** The server runs in the foreground and is ready in about 5 minutes; the first start
also compiles kernels into `cache-vllm/` and takes longer.

```bash
./run.sh
./run.sh status       # from another terminal: "running and ready on port 8000"
```

In the log, look for `gdn-128 enabled`, a KV cache of about 518,907 tokens and
`max_model_len` 500000.

**6. Send a request.**

```bash
curl http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"Qwen4-35B-A3B","messages":[{"role":"user","content":"Reply with the word ready."}]}'
```

The response's usage block carries per-request timing and draft-acceptance counts.

**7. Stop.**

```bash
./run.sh stop         # one SIGTERM, then waits. Never SIGKILL the server on this card.
```

### Using it

- The server listens on 127.0.0.1 with no API key. Set `HOST=0.0.0.0` and `QWEN_API_KEY` in
  `config/local.env` to serve a network.
- `Qwen4-35B-A3B` selects the thinking profile, `Qwen4-35B-A3B-nonthinking` the non-thinking
  one (`config/profiles.json`). Sampling fields a request sends always win.
- `systemd/qwen4-stack-c.service` is an optional user unit; edit its two paths first.

### If it does not start

| Message | Cause and fix |
|---|---|
| `image ... was built from ...` | A different vLLM build. The overlay files only fit `f247de72`. |
| `checkpoint not verified` | Run `tools/build_weights.sh`, or `python3 -I tools/verify_weights.py <dir>`. |
| `the GPU already holds N MiB` | Something else is on the card. Free it, or `FORCE=1 ./run.sh`. |
| `CUDA unknown error` in the container | Container toolkit and loaded driver disagree: see `config/local.env.example`. |
| KV cache below the window, server exits | Memory share too low (needs 0.975), or 16 requests with a 500,000 window (use 475,000). |
| `no parameter w2_weight` at load | `config.json` lacks the `re:^mtp\.` ignore rule: re-run `tools/build_weights.sh`. |

## Settings

Everything is in `config/stack-c.env`; an environment variable or `config/local.env` overrides it.

| Variant | Settings | Measured |
|---|---|---|
| Stack C (default) | `SEQS=4 QWEN4_CONTEXT=500000` | table above |
| 16 concurrent requests | `SEQS=16 QWEN4_CONTEXT=475000` | one stream 434 on the benchmark, same step time; short prompts: 270 at 1 stream, 161 per stream at 4, 115 at 8, 75 at 16 (835-920 total) |
| n-gram table in host RAM | `QWEN4_ENGRAM_OFFLOAD=1` | cache 2,086,134 tokens, 41 GB of RAM, one stream 26% slower |

- With 16 requests allowed, 500,000 does not start, and two simultaneous requests near 430K no
  longer fit together (58 tokens per second per stream against 339).
- Memory share 0.97 leaves depth 7 32 tokens short of a 500,000 window.

## The checkpoint

`tools/build_weights.sh` assembles `weights/Qwen4-35B-A3B-W4A16-mtp1207` and records every
source in `.sources.json`:

1. The FlagRelease W4A16 snapshot.
2. Six tokenizer and processor files from Qwen's official repository (FlagRelease shipped a
   pre-release copy).
3. `config.json` with one added ignore rule, `re:^mtp\.`: the draft layer is BF16, and without
   the rule vLLM builds it as quantised and fails to load.
4. The 31 `mtp.*` tensors overwritten with Qwen's 2026-12-07 update.
5. `tools/verify_weights.py` checks all 56 files against the digests of the repositories they
   came from and writes `.verified`, which `run.sh` requires.

## Known limits

- Do not reload weights into a running server: the shortlist head is not refreshed with them.
- The full draft head is built and then dropped at start-up.
- Not done: a long stability run, a sampled-rejection correctness test, mixed short and long
  requests under load.
- Answers are not bit-repeatable between identical requests. vLLM's expert token grouping orders
  tokens with atomicAdd, and the 4-bit multiply rounds differently by order.
- Quality checks used here: a 56-item quiz (92.9 against 91.1 with no drafting) and drift of token
  probabilities from the no-draft server (KL 0.0094 and 0.0104, limit 0.05). The W4A16 checkpoint
  itself has a published comparison with BF16 for Math_500 only.
- Depths 6 and 8 are slower than 7; depth 5 does not start.
- The measured server also mounted a DFlash2 draft model at `/qwen4-dflash2`, left over from an
  earlier setup. Nothing in the MTP configuration refers to it, so it is not mounted here by
  default; a start without it has not been tested. `QWEN4_DFLASH_DIR` restores the mount.
- `config/local.env.example` has the workaround for a container that fails with
  "CUDA unknown error" when the container toolkit and the loaded driver disagree.

How the configuration was arrived at, including what was tried and dropped: `docs/HISTORY.md`.

## Licence

Apache-2.0 (`LICENSE`). Sources and changes of the vLLM-derived files: `NOTICE`.
