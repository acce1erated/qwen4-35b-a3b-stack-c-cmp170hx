"""Build the frozen Agent Zero-shaped replay benchmark from UltraTerminal (pinned commit bcf9795).

Runs inside the vLLM image, CPU only, offline:  python3 -I build_bench.py /data /model /out
Writes /out/task-<ctx>.json (one per context size) and /out/manifest.json.

Each task is one scripted conversation: system prompt, tool definitions, a first user task, then
"steps" (assistant tool call + tool result, STEP tokens together). Requests are prefixes of it:
  cold   : prompt ~ ctx - 3*STEP          (builds the prefix; reported separately)
  c1 t1-3: + 1, 2, 3 steps                (scored, 1 stream; the last is ~ctx tokens)
  c2 w1-2: two branches A/B off c1 t3, each + 1 then + 2 steps (scored, 2 streams, shared prefix)
History is scripted, never the model's own output, so every configuration sees identical prompts.
"""
import hashlib
import json
import random
import sys

from transformers import AutoTokenizer

DATA, MODEL, OUT = sys.argv[1:4]
SEED = 20261210
CTXS = [50_000, 150_000, 250_000, 430_000]
STEP = 2400          # new prompt tokens per turn
OUT_TOKENS = 1700
ASSIST_NOTE = 220    # approx tokens of scripted assistant text per step

tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
ntok = lambda s: len(tok(s, add_special_tokens=False).input_ids)

TOOLS = [
    {"type": "function", "function": {"name": "code_execution", "description": "Run a shell command or a Python or Node.js snippet in the task sandbox and return its combined output.", "parameters": {"type": "object", "properties": {"runtime": {"type": "string", "enum": ["terminal", "python", "nodejs"]}, "code": {"type": "string", "description": "The command or source code to run."}, "session": {"type": "integer", "description": "Terminal session number; 0 is the default."}}, "required": ["runtime", "code"]}}},
    {"type": "function", "function": {"name": "read_file", "description": "Read a text file from the sandbox, optionally a line range.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "start_line": {"type": "integer"}, "end_line": {"type": "integer"}}, "required": ["path"]}}},
    {"type": "function", "function": {"name": "write_file", "description": "Create or overwrite a text file in the sandbox.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]}}},
    {"type": "function", "function": {"name": "search_engine", "description": "Search the web and return result titles, links and snippets.", "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}},
    {"type": "function", "function": {"name": "memory_save", "description": "Save a fact or solution to long-term memory.", "parameters": {"type": "object", "properties": {"text": {"type": "string"}, "area": {"type": "string", "enum": ["main", "fragments", "solutions"]}}, "required": ["text"]}}},
    {"type": "function", "function": {"name": "memory_load", "description": "Query long-term memory by similarity.", "parameters": {"type": "object", "properties": {"query": {"type": "string"}, "threshold": {"type": "number"}, "limit": {"type": "integer"}}, "required": ["query"]}}},
    {"type": "function", "function": {"name": "call_subordinate", "description": "Delegate a sub-task to a subordinate agent and return its answer.", "parameters": {"type": "object", "properties": {"message": {"type": "string"}, "reset": {"type": "boolean"}}, "required": ["message"]}}},
    {"type": "function", "function": {"name": "response", "description": "Send the final answer to the user and end the task.", "parameters": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}}},
]
SYSTEM = (
    "You are Agent Zero, an autonomous agent working in a Linux sandbox. You solve the user's task step by step: "
    "inspect the environment, run commands, read and edit files, verify the result, and only then reply with the "
    "`response` tool. Use exactly one tool call per message. Think before each call about what the previous output "
    "showed and what to do next. Never invent file contents or command output. Keep a running list of the tasks in "
    "the backlog and their state, because the operator queues several tasks in one session and each new tool "
    "result may contain the next task's ticket."
)
FIRST_USER = (
    "This session works through a backlog of terminal tasks from the task tracker. For each ticket: read it, plan the "
    "fix, and carry it out in the sandbox. After every tool result, write a thorough analysis of the newest ticket shown "
    "(root cause hypotheses, files to inspect, exact commands, verification plan, risks) before your next tool call."
)


def load():
    rows = [json.loads(l) for l in open(f"{DATA}/tasks.jsonl")]
    rows.sort(key=lambda r: r["task_id"])
    random.Random(SEED).shuffle(rows)
    return rows


def ticket(r):
    src = r.get("source_record_json") or "{}"
    try:
        src = json.dumps(json.loads(src), indent=1)
    except Exception:
        pass
    return (f"### Ticket {r['task_id']}\npool: {r['pool']}  image: {r['docker_image']}  path: {r['task_path']}\n\n"
            f"{r['instruction']}\n\n--- tracker record ---\n{src}\n")


class Feed:
    def __init__(self, rows):
        self.rows, self.i, self.used = rows, 0, []

    def text(self, tokens):
        """Ticket text of exactly `tokens` tokens (cut on a token boundary)."""
        ids = []
        while len(ids) < tokens:
            r = self.rows[self.i]; self.i += 1; self.used.append(r["task_id"])
            ids += tok(ticket(r), add_special_tokens=False).input_ids
        return tok.decode(ids[:tokens])


def step(feed, n, call_id):
    """One scripted step: assistant tool call + tool result, about STEP tokens when rendered."""
    note = (f"The previous output is recorded. Backlog position {n}. I will pull the next ticket from the tracker, "
            "then analyse it: reproduce the failure, find the faulty function, patch it, and run the task's tests. "
            "I keep earlier tickets in mind because fixes can interact.")
    a = {"role": "assistant", "content": note, "tool_calls": [{"id": call_id, "type": "function", "function": {
        "name": "code_execution", "arguments": json.dumps({"runtime": "terminal", "code": f"tracker next --position {n} --format md && git -C /workspace status --short", "session": 0})}}]}
    t = {"role": "tool", "tool_call_id": call_id, "content": feed.text(STEP - ASSIST_NOTE)}
    return [a, t]


def render(msgs):
    return tok.apply_chat_template(msgs, tools=TOOLS, tokenize=False, add_generation_prompt=True, reasoning_effort="high")


rows = load()
manifest = {"dataset": "harness-hub/UltraTerminal", "commit": "bcf9795872190c41f407e20f54dbb053e0b2c298", "file": "data/tasks.jsonl",
            "seed": SEED, "step_tokens": STEP, "output_tokens": OUT_TOKENS, "tasks": {}}
cursor = 0
for ctx in CTXS:
    feed = Feed(rows[cursor:])
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": FIRST_USER}]
    n = 0
    base_target = ctx - 3 * STEP
    cur = ntok(render(msgs))
    while cur + STEP <= base_target:          # count step by step: exact, and linear in total size
        s = step(feed, n, f"call_{ctx}_{n}"); n += 1
        cur += ntok(render(msgs[:2] + s)) - ntok(render(msgs[:2]))
        msgs += s
    base_len = len(msgs)
    main = []
    for k in range(3):
        main += step(feed, n, f"call_{ctx}_{n}"); n += 1
    branches = {}
    for b in "AB":
        br = []
        for k in range(2):
            br += step(feed, f"{n + k}{b}", f"call_{ctx}_{n + k}{b}")
        branches[b] = br
    reqs = {"cold": msgs[:base_len]}
    for k in (1, 2, 3):
        reqs[f"c1-t{k}"] = msgs[:base_len] + main[:2 * k]
    for b in "AB":
        for k in (1, 2):
            reqs[f"c2-w{k}-{b}"] = msgs[:base_len] + main + branches[b][:2 * k]
    counts = {k: ntok(render(v)) for k, v in reqs.items()}
    # store once: shared base + tails
    task = {"ctx": ctx, "tools": TOOLS, "base": msgs[:base_len], "main": main, "branches": branches,
            "prompt_tokens": counts, "output_tokens": OUT_TOKENS,
            "seeds": {k: 1000 + i for i, k in enumerate(sorted(reqs))}}
    blob = json.dumps(task, sort_keys=True)
    open(f"{OUT}/task-{ctx}.json", "w").write(blob)
    manifest["tasks"][str(ctx)] = {"prompt_tokens": counts, "sha256": hashlib.sha256(blob.encode()).hexdigest(),
                                   "ultraterminal_task_ids": feed.used, "steps_in_base": (base_len - 2) // 2}
    cursor += feed.i
    print(ctx, counts, "tickets", len(feed.used), flush=True)
json.dump(manifest, open(f"{OUT}/manifest.json", "w"), indent=1)
