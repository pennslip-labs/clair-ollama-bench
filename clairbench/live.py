"""Live mode: talk to a real anytype-cli bot over the native MCP, only in the dedicated bench spaces.

Never used by the default code path. Every entry point first resolves the two bench spaces by
name ("ZZ Bench Home", "ZZ Bench Personal") and refuses to go on without both. The key comes from
the ANYTYPE_API_KEY environment variable and is never printed or written to a file.

Stage 1 (this file today): the MCP client, the bench-space guard and `inspect`, a read-only look
at what the two spaces hold, so seeding can be written against what the server really serves.
Stage 2: seeding the fixture, reseeding before each task, the model-facing proxy and snapshot-diff
scoring.
"""
import json
import os
import urllib.error
import urllib.request

BENCH_SPACES = {"bench1": "ZZ Bench Home", "bench2": "ZZ Bench Personal"}
DEFAULT_BASE = "http://127.0.0.1:31012"


class LiveError(Exception):
    pass


def _key():
    k = os.environ.get("ANYTYPE_API_KEY", "").strip()
    if not k:
        raise LiveError("ANYTYPE_API_KEY is not set: export the bot's key in this shell first "
                        "(it is read from the environment only, never from a file or the command line)")
    return k


class MCP:
    """A minimal streamable-HTTP MCP client for one tier (small, large or full) of the bot."""

    def __init__(self, tier, base=None, timeout=60):
        self.url = f"{(base or os.environ.get('ANYTYPE_API_BASE_URL') or DEFAULT_BASE).rstrip('/')}/mcp/{tier}"
        self.tier, self.timeout, self.sid, self.n = tier, timeout, None, 0
        self._key = _key()
        self.rpc("initialize", {"protocolVersion": "2025-06-18", "capabilities": {},
                                "clientInfo": {"name": "clair-ollama-bench", "version": "0"}})
        self.rpc("notifications/initialized", None, notify=True)

    def rpc(self, method, params, notify=False):
        body = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            body["params"] = params
        if not notify:
            self.n += 1
            body["id"] = self.n
        h = {"Authorization": "Bearer " + self._key, "Content-Type": "application/json",
             "Accept": "application/json, text/event-stream"}
        if self.sid:
            h["Mcp-Session-Id"] = self.sid
        req = urllib.request.Request(self.url, json.dumps(body).encode(), h)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                self.sid = r.headers.get("Mcp-Session-Id") or self.sid
                raw = r.read().decode()
        except urllib.error.HTTPError as e:
            raise LiveError(f"{self.tier} {method}: HTTP {e.code} {e.read().decode(errors='replace')[:300]}")
        except (urllib.error.URLError, OSError) as e:
            raise LiveError(f"can't reach the bot at {self.url} ({e}); is anytype-cli running? (anytype serve)")
        if notify or not raw.strip():
            return None
        if not raw.lstrip().startswith("{"):
            data = [ln[5:] for ln in raw.splitlines() if ln.startswith("data:")]
            raw = data[-1] if data else "{}"
        return json.loads(raw)

    def call(self, name, args):
        """(text, is_error) of one tool call, as the model would see it."""
        d = self.rpc("tools/call", {"name": name, "arguments": args})
        if "error" in d:
            return "RPC error: " + json.dumps(d["error"]), True
        res = d.get("result", {})
        text = "\n".join(c.get("text", "") for c in res.get("content", []) if isinstance(c, dict))
        return text, bool(res.get("isError"))

    def call_json(self, name, args):
        """A full-tier call whose answer is JSON; raises on a tool error."""
        text, err = self.call(name, args)
        if err:
            raise LiveError(f"{name} {json.dumps(args)[:200]}: {text[:400]}")
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return {"text": text}

    def tools(self):
        return self.rpc("tools/list", {})["result"]["tools"]


def _rows(d):
    """The list inside a list_* answer, whatever the member is called."""
    if isinstance(d, list):
        return d
    for k in ("data", "items", "objects", "spaces", "types", "properties", "results"):
        if isinstance(d.get(k), list):
            return d[k]
    return []


def list_all(full, tool, space_id=None, page=100):
    out, offset = [], 0
    while True:
        args = {"limit": page, "offset": offset, **({"space_id": space_id} if space_id else {})}
        rows = _rows(full.call_json(tool, args))
        out += rows
        if len(rows) < page:
            return out
        offset += page


def bench_spaces(full):
    """{"bench1": live id, "bench2": live id}, or LiveError naming what's missing."""
    spaces = list_all(full, "list_spaces")
    by_name = {}
    for s in spaces:
        by_name.setdefault(s.get("name"), []).append(s.get("id"))
    found, problems = {}, []
    for fid, name in BENCH_SPACES.items():
        ids = by_name.get(name, [])
        if len(ids) == 1:
            found[fid] = ids[0]
        else:
            problems.append(f'"{name}": {"not found" if not ids else f"{len(ids)} spaces have this name"}')
    if problems:
        raise LiveError("bench spaces not ready: " + "; ".join(problems) +
                        ". Create them in the app, invite the bot as editor, and accept with "
                        "`anytype space join \"<invite link>\"`")
    return found


def inspect(base=None):
    """Read-only: the bot's tiers, the bench spaces' types, properties and objects."""
    full = MCP("full", base)
    small = MCP("small", base)
    ids = bench_spaces(full)
    me = {}
    out = {"small_tools": [t["name"] for t in small.tools()], "spaces": {}}
    for fid, sid in ids.items():
        try:
            me = full.call_json("get_member_me", {"space_id": sid})
        except LiveError as e:
            me = {"error": str(e)}
        types = list_all(full, "list_types", sid)
        props = list_all(full, "list_properties", sid)
        objs = list_all(full, "list_objects", sid)
        out["spaces"][fid] = {
            "name": BENCH_SPACES[fid], "id": sid, "member_me": me,
            "types": types, "properties": props, "objects": objs,
            "sample": {"list_types": types[:1], "list_objects": objs[:1]},
        }
    return out
