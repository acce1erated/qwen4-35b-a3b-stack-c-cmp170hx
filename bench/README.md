# Benchmarks

The two scripts behind every speed figure in this repository. Both need only `python3` and talk to
a running server. Speed is completion tokens received divided by wall seconds for the whole turn,
connect to last byte.

## replay.py: the frozen long-context benchmark

```bash
python3 bench/replay.py http://127.0.0.1:8000 runs/replay-1          # all four sizes, about 7 minutes
python3 bench/replay.py http://127.0.0.1:8000 runs/replay-50k 50000  # one size
```

- The output folder must not exist yet. It receives `requests.jsonl`, `summary.json`, `gpu.csv`.
- Per context size (50K, 150K, 250K, 430K) it sends: one cold request that builds the prefix,
  three one-stream turns, one tool-call probe, and two waves of two simultaneous streams. Every
  scored turn forces 1,700 output tokens. Prompts are scripted, so every server sees the same input.
- It needs the server started by `run.sh`: the per-request metrics flags, a window of at least
  475,000 and `nvidia-smi` on the machine running the script.
- Read the table it prints like this: `c1 tok/s` is the one-stream figure quoted in the README,
  `decode` excludes time to first token, `acc/dr` is drafted tokens accepted per step, `ms/step`
  is step time, `c2/stream` is per stream with two at once, `cold s (tok/s)` is cold prefill.
- One pass swings about 20% per size because draft acceptance varies. The README figures pool
  three passes; compare `ms/step` first (11.0-11.5 on the reference machine), since it does not
  depend on acceptance.

The tasks in `frozen/` were built by `build_bench.py` from the public dataset
`harness-hub/UltraTerminal` at commit `bcf9795` (`frozen/manifest.json` lists the task ids and
checksums). They are included so results are comparable; the dataset stays under its own licence.

## sweep.py: concurrency sweep

```bash
python3 bench/sweep.py http://127.0.0.1:8000 runs/sweep.json            # 1 to 16 streams
python3 bench/sweep.py http://127.0.0.1:8000 runs/sweep.json 1 2 4 8    # chosen levels
```

- Per level: up to three waves of N simultaneous short prompts, 1,700 forced tokens each, under a
  minute per level. Prints one JSON line per level: `per_stream`, `total`, `ttft`.
- The server must admit that many requests (`SEQS=16 QWEN4_CONTEXT=475000`); otherwise the extra
  streams queue and the figures measure the queue.
- Short prose and code prompts accept fewer drafted tokens than the replay benchmark, so one
  stream reads about 270 here against about 450 there.

Reference results on the machine this was measured on (16 requests allowed):

| Streams | Per stream | Total |
|---|---|---|
| 1 | 269.6 | 270 |
| 2 | 197.7 | 363 |
| 4 | 160.6 | 570 |
| 8 | 115.0 | 834 |
| 12 | 84.3 | 918 |
| 16 | 74.6 | 836 |
