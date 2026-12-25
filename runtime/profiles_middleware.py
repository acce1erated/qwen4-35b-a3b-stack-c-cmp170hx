"""Profile aliases for the vLLM OpenAI server (Qwen4-35B-A3B).

Qwen recommends two sampling/thinking profiles. A vLLM server has one set of default
sampling parameters, so this middleware maps a model name to a profile:

    Qwen4-35B-A3B                 thinking profile (also Qwen4-35B-A3B/thinking)
    Qwen4-35B-A3B-nonthinking     non-thinking profile (also Qwen4-35B-A3B/nonthinking)

For a chat completion it rewrites `model` to the served name and fills in only the
sampling fields and the reasoning effort the request left out; whatever the client sent
wins. GET /v1/models lists the aliases beside the served name. On any unexpected error the
request passes through unchanged.

ProfileMiddleware is a pure ASGI middleware (vLLM adds it with app.add_middleware through
--middleware). It is not the function form on purpose: Starlette's BaseHTTPMiddleware
replays the body it cached before the function ran, so a function cannot rewrite a body.

Environment: QWEN4_SERVED_NAME (the --served-model-name) and QWEN4_PROFILES (the path of
config/profiles.json inside the container).
"""

import json
import logging
import os
import re

logger = logging.getLogger(__name__)

SAMPLING_FIELDS = ("temperature", "top_p", "top_k", "min_p", "presence_penalty",
                   "frequency_penalty", "repetition_penalty", "max_tokens", "seed")


def load_profiles(path=None):
    """(served name, {profile name: profile}) from profiles.json."""
    path = path or os.environ.get("QWEN4_PROFILES", "/app/profiles.json")
    with open(path) as f:
        profiles = {k: v for k, v in json.load(f).items() if not k.startswith("_")}
    return os.environ.get("QWEN4_SERVED_NAME", ""), profiles


def alias_names(served, name, profile):
    """The model names that select one profile."""
    suffix = profile.get("served_name_suffix", "-" + name)
    names = [f"{served}/{name}"]
    if suffix:
        names.append(f"{served}{suffix}")
    return names


def resolve(model, served, profiles):
    """The profile a model name selects, or None when the name is not one of ours."""
    default = next((k for k, v in profiles.items() if v.get("served_name_suffix", "-" + k) == ""), None)
    if model == served:
        return default
    for name, profile in profiles.items():
        if model in alias_names(served, name, profile):
            return name
    return None


def rewrite_chat(body, served, profiles):
    """Apply the body's model profile in place. Returns the profile name, or None to leave it."""
    if not isinstance(body, dict) or not isinstance(body.get("model"), str):
        return None
    name = resolve(body["model"], served, profiles)
    if name is None:
        return None
    profile = profiles[name]
    body["model"] = served
    for field, value in profile.get("sampling", {}).items():
        body.setdefault(field, value)
    kwargs = body.get("chat_template_kwargs")
    if not isinstance(kwargs, dict):
        kwargs = {}
        body["chat_template_kwargs"] = kwargs
    effort = profile.get("reasoning_effort")
    # An explicit effort, on the request or in the template arguments, is the client's choice.
    if effort and "reasoning_effort" not in kwargs and body.get("reasoning_effort") is None:
        if "enable_thinking" not in kwargs:
            kwargs["reasoning_effort"] = effort
    return name


def model_list(data, served, profiles):
    """GET /v1/models body with one entry per profile alias, each marked as an alias."""
    entries = []
    for entry in data.get("data", []):
        entries.append(entry)
        if entry.get("id") != served:
            continue
        for name, profile in profiles.items():
            for alias in alias_names(served, name, profile):
                if alias == served:
                    continue
                row = dict(entry)
                row["id"] = alias
                row["root"] = f"{entry.get('root', '')}#profile={name}"
                entries.append(row)
    return dict(data, data=entries)


async def read_body(receive):
    chunks = []
    while True:
        message = await receive()
        if message["type"] == "http.disconnect":
            break
        chunks.append(message.get("body", b""))
        if not message.get("more_body", False):
            break
    return b"".join(chunks)


class ProfileMiddleware:
    """Pure ASGI middleware; vLLM instantiates it with the wrapped app."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        path = re.sub(r"/+$", "", scope.get("path", ""))
        method = scope.get("method", "")
        if method == "POST" and path == "/v1/chat/completions":
            body = await read_body(receive)
            try:
                data = json.loads(body)
                served, profiles = load_profiles()
                if rewrite_chat(data, served, profiles) is not None:
                    body = json.dumps(data).encode()
            except Exception:  # anything unexpected: the body passes through as it came
                logger.exception("profile middleware: chat request left unchanged")
            replayed = False

            async def replay():
                nonlocal replayed
                if not replayed:
                    replayed = True
                    return {"type": "http.request", "body": body, "more_body": False}
                return await receive()  # afterwards the client's own messages, e.g. a disconnect

            return await self.app(scope, replay, send)
        if method == "GET" and path == "/v1/models":
            state = {"start": None, "chunks": []}

            async def collect(message):
                if message["type"] == "http.response.start":
                    state["start"] = dict(message)
                    return
                if message["type"] != "http.response.body":
                    return await send(message)
                state["chunks"].append(message.get("body", b""))
                if message.get("more_body", False):
                    return
                content = b"".join(state["chunks"])
                try:
                    served, profiles = load_profiles()
                    content = json.dumps(model_list(json.loads(content), served, profiles)).encode()
                    start = state["start"] or {}
                    headers = [(k, v) for k, v in start.get("headers", []) if k.lower() != b"content-length"]
                    start["headers"] = headers + [(b"content-length", str(len(content)).encode())]
                    state["start"] = start
                except Exception:
                    logger.exception("profile middleware: model list left unchanged")
                    content = b"".join(state["chunks"])
                if state["start"] is not None:
                    await send(state["start"])
                await send({"type": "http.response.body", "body": content, "more_body": False})

            return await self.app(scope, receive, collect)
        return await self.app(scope, receive, send)
