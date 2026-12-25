#!/usr/bin/env python3
"""Replay the frozen benchmark against a live endpoint.   replay.py URL OUTDIR [ctx ...]
Speed = completion tokens received / wall seconds for the whole turn (connect to last byte).
Writes OUTDIR/requests.jsonl (one row per request), OUTDIR/summary.json, raw SSE tails, GPU samples.
"""
import http.client
import json
import os
import subprocess
import sys
import threading
import time
import urllib.parse

HERE = os.path.dirname(os.path.abspath(__file__))
URL, OUT = sys.argv[1], sys.argv[2]
CTXS = [int(x) for x in sys.argv[3:]] or [50000, 150000, 250000, 430000]
MODEL = "Qwen4-35B-A3B"
os.makedirs(OUT, exist_ok=False)
u = urllib.parse.urlparse(URL)
rows = []
OUT_TOKENS = 1700
lock = threading.Lock()


def call(task, name, msgs, max_tokens, forced=True, timeout=900):
    body = {"model": MODEL, "messages": msgs, "tools": task["tools"], "stream": True,
            "stream_options": {"include_usage": True}, "max_tokens": max_tokens,
            "temperature": 1.0, "top_p": 0.95, "top_k": 20, "seed": task["seeds"].get(name, 7)}
    if forced:
        body["min_tokens"] = max_tokens
    raw = json.dumps(body).encode()
    row = {"ctx": task["ctx"], "name": name, "expected_prompt": task["prompt_tokens"].get(name), "forced": forced}
    t0 = time.perf_counter()
    try:
        c = http.client.HTTPConnection(u.hostname, u.port, timeout=timeout)
        c.request("POST", "/v1/chat/completions", raw, {"Content-Type": "application/json"})
        r = c.getresponse()
        row["http"] = r.status
        first = None; content = []; reasoning = []; calls = {}; usage = metrics = None; finish = None; tail = []
        if r.status != 200:
            row["error"] = r.read(2000).decode(errors="replace")
        else:
            for line in r:
                if not line.startswith(b"data: "):
                    continue
                d = line[6:].strip()
                if d == b"[DONE]":
                    break
                tail.append(d); tail = tail[-3:]
                j = json.loads(d)
                if j.get("usage"):
                    usage = j["usage"]; metrics = j.get("metrics", metrics)
                for ch in j.get("choices") or []:
                    de = ch.get("delta") or {}
                    got = False
                    if de.get("content"):
                        content.append(de["content"]); got = True
                    rc = de.get("reasoning_content") or de.get("reasoning")
                    if rc:
                        reasoning.append(rc); got = True
                    for tc in de.get("tool_calls") or []:
                        e = calls.setdefault(tc.get("index", 0), {"name": "", "arguments": ""})
                        f = tc.get("function") or {}
                        e["name"] += f.get("name") or ""; e["arguments"] += f.get("arguments") or ""; got = True
                    if got and first is None:
                        first = time.perf_counter()
                    if ch.get("finish_reason"):
                        finish = ch["finish_reason"]
        t1 = time.perf_counter()
        c.close()
        row.update(wall_s=t1 - t0, client_ttft_s=(first - t0) if first else None, finish=finish, usage=usage, metrics=metrics,
                   content_chars=sum(map(len, content)), reasoning_chars=sum(map(len, reasoning)),
                   tool_calls=list(calls.values()))
        if usage:
            row["speed_tps"] = usage["completion_tokens"] / (t1 - t0)
        if not forced:
            ok = bool(calls)
            for tc in calls.values():
                try:
                    a = json.loads(tc["arguments"]); ok &= isinstance(a, dict) and bool(tc["name"])
                except Exception:
                    ok = False
            txt = "".join(content) + "".join(reasoning)
            leak = "<tool_call>" in "".join(content) or "<function=" in "".join(content) or "</tool_call>" in txt.split("</think>")[-1]
            row["tool_parse"] = {"calls": len(calls), "all_parse": ok, "raw_markup_leaked": leak}
        with open(f"{OUT}/{task['ctx']}-{name}.tail", "wb") as f:
            f.write(b"\n".join(tail))
    except Exception as e:  # recorded, never retried
        row["error"] = repr(e); row["wall_s"] = time.perf_counter() - t0
    with lock:
        rows.append(row)
        open(f"{OUT}/requests.jsonl", "a").write(json.dumps(row) + "\n")
    m = (row.get("metrics") or {}); sd = m.get("speculative_decoding") or {}; us = row.get("usage") or {}
    print(f"  {task['ctx']:>6} {name:8s} prompt {us.get('prompt_tokens')} cached {(us.get('prompt_tokens_details') or {}).get('cached_tokens')} "
          f"out {us.get('completion_tokens')} wall {row.get('wall_s', 0):.2f}s speed {row.get('speed_tps', 0):.1f} tok/s "
          f"ttft {m.get('time_to_first_token_ms', 0) / 1000:.2f}s gen {m.get('generation_time_ms', 0) / 1000:.2f}s "
          f"acc_len {sd.get('mean_acceptance_length')} steps {sd.get('num_spec_steps')} {row.get('finish')} {row.get('error', '')}"
          + (f" tool_parse {row['tool_parse']}" if 'tool_parse' in row else ""), flush=True)
    return row


smi = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,power.draw,temperature.gpu,clocks.sm,clocks.mem,utilization.gpu,memory.used,clocks_event_reasons.active",
                        "--format=csv,noheader,nounits", "-l", "1"], stdout=open(f"{OUT}/gpu.csv", "w"), stderr=subprocess.DEVNULL)
try:
    for ctx in CTXS:
        task = json.load(open(f"{HERE}/frozen/task-{ctx}.json"))
        base, main, br = task["base"], task["main"], task["branches"]
        print(f"task {ctx}", flush=True)
        if call(task, "cold", base, 1, forced=False).get("error"):
            continue
        for k in (1, 2, 3):
            call(task, f"c1-t{k}", base + main[:2 * k], task["output_tokens"])
        call(task, "toolprobe", base + main, 4096, forced=False)
        for k in (1, 2):
            th = [threading.Thread(target=call, args=(task, f"c2-w{k}-{b}", base + main + br[b][:2 * k], task["output_tokens"])) for b in "AB"]
            [t.start() for t in th]; [t.join() for t in th]
finally:
    smi.terminate(); smi.wait()

# ---- summary -------------------------------------------------------------------------------
S = {}
for ctx in CTXS:
    R = [r for r in rows if r["ctx"] == ctx]
    def agg(pref):
        x = [r for r in R if r["name"].startswith(pref) and r.get("usage") and not r.get("error")]
        if not x:
            return None
        g = lambda r, k: (r.get("metrics") or {}).get(k) or 0
        sd = [(r["metrics"] or {}).get("speculative_decoding") or {} for r in x]
        steps = sum(s.get("num_spec_steps") or 0 for s in sd); acc = sum(s.get("num_accepted_draft_tokens") or 0 for s in sd)
        out = sum(r["usage"]["completion_tokens"] for r in x); gen = sum(g(r, "generation_time_ms") for r in x) / 1000
        new = sum(r["usage"]["prompt_tokens"] - ((r["usage"].get("prompt_tokens_details") or {}).get("cached_tokens") or 0) for r in x)
        ttft = sum(g(r, "time_to_first_token_ms") - g(r, "queue_time_ms") for r in x) / 1000
        return {"n": len(x), "speed_tps": round(out / sum(r["wall_s"] for r in x), 1), "speed_min": round(min(r["speed_tps"] for r in x), 1),
                "decode_tps": round((out - len(x)) / gen, 1) if gen else None,
                "prefill_tps_proxy": round(new / ttft) if ttft > 0 else None, "new_prompt_tokens_mean": round(new / len(x)),
                "ttft_s": round(sum(g(r, "time_to_first_token_ms") for r in x) / 1000 / len(x), 3),
                "sec_per_turn": round(sum(r["wall_s"] for r in x) / len(x), 2),
                "accepted_per_draft": round(acc / steps, 2) if steps else None,
                "ms_per_step": round(1000 * gen / steps, 2) if steps else None,
                "all_full_length": all(r["usage"]["completion_tokens"] == OUT_TOKENS and r["finish"] == "length" for r in x),
                "prompt_tokens_match": all(abs(r["usage"]["prompt_tokens"] - r["expected_prompt"]) <= 64 for r in x)}
    cold = next((r for r in R if r["name"] == "cold"), {})
    tp = next((r for r in R if r["name"] == "toolprobe"), {})
    S[ctx] = {"c1": agg("c1-"), "c2": agg("c2-"),
              "cold_s": round(cold.get("wall_s", 0), 1), "cold_prompt": (cold.get("usage") or {}).get("prompt_tokens"),
              "cold_prefill_tps": round(((cold.get("usage") or {}).get("prompt_tokens") or 0) / cold["wall_s"]) if cold.get("wall_s") and not cold.get("error") else None,
              "tool_parse": tp.get("tool_parse"), "tool_finish": tp.get("finish"),
              "errors": [f"{r['name']}: {r['error'][:200]}" for r in R if r.get("error")],
              "complete": len([r for r in R if not r.get("error") and r.get("usage")]) == 9
                          and all((agg(p) or {}).get("all_full_length") and (agg(p) or {}).get("prompt_tokens_match") for p in ("c1-", "c2-"))
                          and (agg("c1-") or {}).get("n") == 3 and (agg("c2-") or {}).get("n") == 4}
flags = {}
for l in open(f"{OUT}/gpu.csv"):
    p = [a.strip() for a in l.split(",")]
    if len(p) >= 8 and p[7].startswith("0x") and len(p[7]) == 18:
        flags[p[7]] = flags.get(p[7], 0) + 1
        S.setdefault("gpu", {"peak_w": 0, "peak_c": 0})
        S["gpu"]["peak_w"] = max(S["gpu"]["peak_w"], float(p[1])); S["gpu"]["peak_c"] = max(S["gpu"]["peak_c"], int(p[2]))
S.setdefault("gpu", {})["event_flags"] = flags
json.dump(S, open(f"{OUT}/summary.json", "w"), indent=1)
print(f"\n{'ctx':>7} {'c1 tok/s':>9} {'min':>6} {'decode':>7} {'acc/dr':>6} {'ms/step':>7} {'ttft':>6} {'s/turn':>6} | {'c2/stream':>9} {'min':>6} {'acc/dr':>6} {'ms/step':>7} | cold s (tok/s)  tool")
for ctx in CTXS:
    s = S[ctx]; a = s["c1"] or {}; b = s["c2"] or {}
    print(f"{ctx:>7} {a.get('speed_tps', '-'):>9} {a.get('speed_min', '-'):>6} {a.get('decode_tps', '-'):>7} {a.get('accepted_per_draft', '-')!s:>6} {a.get('ms_per_step', '-')!s:>7} {a.get('ttft_s', '-'):>6} {a.get('sec_per_turn', '-'):>6} | "
          f"{b.get('speed_tps', '-'):>9} {b.get('speed_min', '-'):>6} {b.get('accepted_per_draft', '-')!s:>6} {b.get('ms_per_step', '-')!s:>7} | {s['cold_s']} ({s['cold_prefill_tps']})  {s['tool_parse']} {'' if s['complete'] else 'INCOMPLETE ' + str(s['errors'])}")
print("gpu:", S.get("gpu"))
