"""Minimal Ollama HTTP client (standard library only)."""
import json
import os
import urllib.error
import urllib.request

BASE = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
if not BASE.startswith("http"):
    BASE = "http://" + BASE


class OllamaError(Exception):
    pass


def _req(method, path, body=None, timeout=900, stream=False):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(BASE + path, data=data, method=method, headers={"Content-Type": "application/json"})
    try:
        r = urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as e:
        raise OllamaError(f"{method} {path}: HTTP {e.code} {e.read().decode(errors='replace')[:300]}")
    except (urllib.error.URLError, OSError) as e:
        raise OllamaError(f"cannot reach Ollama at {BASE} ({e}). Is `ollama serve` running?")
    if stream:
        return r
    with r:
        raw = r.read().decode()
    return json.loads(raw) if raw.strip() else {}


def version():
    return _req("GET", "/api/version", timeout=5).get("version")


def installed():
    return [m["name"] for m in _req("GET", "/api/tags", timeout=10).get("models", [])]


def show(model):
    return _req("POST", "/api/show", {"model": model}, timeout=30)


def capabilities(model):
    try:
        return show(model).get("capabilities") or []
    except OllamaError:
        return []


def model_setup(model):
    """How Ollama serves this model, for the results file: capabilities, the thinking values it
    accepts (None on Ollama versions that don't report them), and its renderer, parser and runner.
    Two runs are comparable only when these match."""
    try:
        d = show(model)
    except OllamaError:
        return {"capabilities": [], "thinking_values": None}
    th = d.get("thinking") if isinstance(d.get("thinking"), dict) else {}
    det = d.get("details") or {}
    out = {"capabilities": d.get("capabilities") or [],
           "thinking_values": th.get("values") if isinstance(th.get("values"), list) else None,
           "thinking_default": th.get("default")}
    for k in ("renderer", "parser", "template_source", "requires"):
        if d.get(k):
            out[k] = d[k]
    for k in ("runner", "quantization_level", "parameter_size"):
        if det.get(k):
            out[k] = det[k]
    try:
        for m in _req("GET", "/api/tags", timeout=10).get("models", []):
            if m.get("name") in (model, model + ":latest"):
                out["digest"] = (m.get("digest") or "")[:12]
    except OllamaError:
        pass
    return out


def running():
    return _req("GET", "/api/ps", timeout=10).get("models", [])


def unload(model):
    try:
        _req("POST", "/api/generate", {"model": model, "keep_alive": 0}, timeout=60)
    except OllamaError:
        pass


def pull(model, on_progress=None):
    r = _req("POST", "/api/pull", {"model": model, "stream": True}, timeout=24 * 3600, stream=True)
    with r:
        for line in r:
            if not line.strip():
                continue
            ev = json.loads(line)
            if "error" in ev:
                raise OllamaError(f"pull {model}: {ev['error']}")
            if on_progress:
                on_progress(ev)


def chat(model, messages, tools=None, options=None, think=None, keep_alive="10m", timeout=900):
    body = {"model": model, "messages": messages, "stream": False, "keep_alive": keep_alive,
            "options": options or {}}
    if tools:
        body["tools"] = tools
    if think is not None:
        body["think"] = think
    return _req("POST", "/api/chat", body, timeout=timeout)
