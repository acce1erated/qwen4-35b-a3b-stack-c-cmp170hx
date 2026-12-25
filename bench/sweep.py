#!/usr/bin/env python3
"""sweep.py URL OUT.json [N...]  -- per concurrency N: waves of N streams, 1,700 forced tokens each, <=55 s per N.
Speed per stream = completion tokens / wall seconds (connect to last byte), same definition as bench/replay.py."""
import http.client, json, sys, threading, time, urllib.parse
URL, OUT = sys.argv[1], sys.argv[2]
NS = [int(x) for x in sys.argv[3:]] or list(range(1, 17))
u = urllib.parse.urlparse(URL)
TOK = 1700
TOPICS = ["a thread-safe LRU cache in Python with tests", "the causes and course of the Thirty Years' War",
 "a B-tree implementation in Rust with insertion and search", "how TCP congestion control evolved from Tahoe to BBR",
 "a recursive-descent JSON parser in Go", "the life cycle of a massive star, from cloud to remnant",
 "a rate limiter service in TypeScript with a token bucket", "how the Krebs cycle works, step by step",
 "a SQL schema and queries for an inventory system", "the design of the Apollo guidance computer",
 "an A* pathfinding implementation in C++ on a grid", "the economics of container shipping",
 "a Raft leader election walkthrough with pseudocode", "how vaccines train adaptive immunity",
 "a tokenizer and Pratt parser for arithmetic in Python", "the history of the transistor from 1947 to FinFETs"]

def one(i, wave, n, rows):
    body = {"model": "Qwen4-35B-A3B", "stream": True, "stream_options": {"include_usage": True},
            "messages": [{"role": "user", "content": f"Write a long, detailed, well-structured piece on {TOPICS[i % 16]}. Be thorough and keep going. (run {n}-{wave}-{i})"}],
            "max_tokens": TOK, "min_tokens": TOK, "temperature": 1.0, "top_p": 0.95, "top_k": 20, "seed": 1000 + n * 100 + wave * 20 + i}
    row = {"n": n, "wave": wave, "i": i}
    t0 = time.perf_counter()
    try:
        c = http.client.HTTPConnection(u.hostname, u.port, timeout=120)
        c.request("POST", "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
        r = c.getresponse(); row["http"] = r.status
        first = None; usage = None; met = None
        if r.status != 200:
            row["error"] = r.read(500).decode(errors="replace")
        else:
            for line in r:
                if not line.startswith(b"data: "): continue
                d = line[6:].strip()
                if d == b"[DONE]": break
                j = json.loads(d)
                if j.get("usage"): usage = j["usage"]; met = j.get("metrics", met)
                for ch in j.get("choices") or []:
                    de = ch.get("delta") or {}
                    if first is None and (de.get("content") or de.get("reasoning_content") or de.get("reasoning")):
                        first = time.perf_counter()
        t1 = time.perf_counter()
        out = (usage or {}).get("completion_tokens", 0)
        row.update(wall=t1 - t0, ttft=(first - t0) if first else None, out=out, tps=out / (t1 - t0),
                   decode_tps=(out / (t1 - first)) if first and t1 > first else None, metrics=met)
    except Exception as e:
        row["error"] = repr(e)
    rows.append(row)

res = []
one(0, 0, 0, [])  # warm-up, not counted
for n in NS:
    start = time.perf_counter(); waves = []; wave = 0
    while True:
        wave += 1; rows = []
        t0 = time.perf_counter()
        th = [threading.Thread(target=one, args=(i, wave, n, rows)) for i in range(n)]
        [t.start() for t in th]; [t.join() for t in th]
        dt = time.perf_counter() - t0
        waves.append({"wall": dt, "rows": rows})
        el = time.perf_counter() - start
        if wave >= 3 or el + dt * 1.15 > 52: break
    ok = [r for w in waves for r in w["rows"] if "tps" in r]
    errs = [r for w in waves for r in w["rows"] if "tps" not in r]
    s = {"n": n, "waves": wave, "requests": len(ok), "errors": len(errs), "secs": round(time.perf_counter() - start, 1)}
    if ok:
        s.update(per_stream=round(sum(r["tps"] for r in ok) / len(ok), 1), per_stream_min=round(min(r["tps"] for r in ok), 1),
                 total=round(sum(sum(r.get("out", 0) for r in w["rows"]) / w["wall"] for w in waves) / len(waves), 1),
                 ttft=round(sum(r["ttft"] or 0 for r in ok) / len(ok), 2), full=all(r["out"] == TOK for r in ok))
    res.append({"summary": s, "waves": waves})
    print(json.dumps(s), flush=True)
    json.dump(res, open(OUT, "w"))
