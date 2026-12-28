"""Live mode: run the tasks against a real anytype-cli bot, only in the one dedicated test space.

Never used by the default code path. The space is resolved by its exact name (BENCH_SPACE) and
nothing else is ever read or written. The key comes from the ANYTYPE_API_KEY environment variable
and is never printed or written to a file.

- `inspect`  read-only look at the test space.
- `seed`     shape the types and seed the fixture's objects.
- `check`    replay the scripted reference solutions, so a failing model isn't blamed for the harness.
- `run`      models on the tasks. The space is put back to the seed before each task that needs it.

The model talks to the real small tier through LiveSpace, which hides every other space and refuses
calls to them. Scoring uses what changed in the space (a snapshot before and after), not what the
model or the server said.

Safety: reset deletes for good, but only objects this bench recorded as its own in the state file.
Any other object in the space stops the run before anything is deleted.
"""
import atexit
import copy
import datetime
import json
import os
import re
import time
import urllib.error
import urllib.request

from .mockspace import ToolError, _num_ok

BENCH_SPACE = "claude testing grounds"  # the one space live mode may read or write
FIXTURE_SPACE = "bench1"                # the fixture space seeded into it
DEFAULT_BASE = "http://127.0.0.1:31012"


class LiveError(Exception):
    """The bot, the space or the guard failed: stop the run, never score it as the model's fault."""
    fatal = True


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
        atexit.register(self.close)  # also after an error, so sessions don't pile up on the server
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

    def close(self):
        """End the session: the server allows only a few per key (HTTP 429 beyond that)."""
        if self.sid:
            req = urllib.request.Request(self.url, headers={"Authorization": "Bearer " + self._key, "Mcp-Session-Id": self.sid}, method="DELETE")
            try:
                urllib.request.urlopen(req, timeout=10).close()
            except OSError:
                pass  # it expires on its own
            self.sid = None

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


def _short(sid):
    """The short id the small tier shows for a space (the end of the first part of the full id)."""
    return sid.split(".")[0][-6:]


def bench_space(full):
    """The full id of the test space, or LiveError."""
    ids = [s.get("id") for s in list_all(full, "list_spaces") if s.get("name") == BENCH_SPACE]
    if len(ids) != 1:
        raise LiveError(f'test space "{BENCH_SPACE}" ' + ("not found: create it in the app and invite the bot as editor"
                                                             if not ids else f"is ambiguous: {len(ids)} spaces have this name"))
    return ids[0]


def inspect(base=None):
    """Read-only: the small tier's tools and the test space's types, properties and objects."""
    full, small = MCP("full", base), MCP("small", base)
    sid = bench_space(full)
    return {"small_tools": [t["name"] for t in small.tools()], "name": BENCH_SPACE, "id": sid,
            "member_me": full.call_json("get_member_me", {"space_id": sid}),
            "types": list_all(full, "list_types", sid), "properties": list_all(full, "list_properties", sid),
            "objects": list_all(full, "list_objects", sid)}


# ---------------------------------------------------------------------- the guard
class LiveSpace:
    """The small tier as the model sees it: same interface as MockSpace, limited to one space."""

    def __init__(self, small, sid):
        self.small, self.sid, self.short = small, sid, _short(sid)
        self.schemas = {t["name"]: t["inputSchema"] for t in small.tools()}
        self.writes, self.bad_values = [], []  # filled from the snapshots after the run

    def call(self, name, args):
        if name not in self.schemas:
            raise ToolError(f'unknown tool "{name}" — available: {", ".join(self.schemas)}')
        if not isinstance(args, dict):
            raise ToolError("arguments must be a JSON object")
        args = copy.deepcopy(args)
        if name == "spaces":
            return f"{BENCH_SPACE} — {self.short}\n1 spaces\npass the id after the dash as space to find, describe and create"
        space = args.get("space")
        if space is not None and space not in (self.short, self.sid):
            # Refused here, in the server's words, and never sent: it could name another real space.
            raise ToolError(f'space "{space}" not found\n  space_id: no space with this id is open on this account (list spaces with the `spaces` tool)')
        if space is None and "space" in self.schemas[name].get("properties", {}):
            refs = [r.strip() for r in str(args.get("object", "")).split(",")]
            if "object" not in args or not all(r.isdigit() for r in refs):
                if name in ("find", "describe", "create"):
                    raise ToolError(f'{name}: "space" is required — run spaces to list space ids')
                args["space"] = self.short  # an object id: look it up in the test space only
        text, err = self.small.call(name, args)
        if err:
            raise ToolError(text)
        return text


# ------------------------------------------------------------ seed, snapshot, reset
_SYSTEM = {"name", "created_date", "creator", "created_by", "origin", "resolved_layout", "last_modified_by",
           "last_modified_date", "last_modified_via", "last_opened_date", "links", "backlinks", "added_date"}


class Bench:
    def __init__(self, fixture_dir, state_path, base=None):
        self.base, self.state_path = base, state_path
        self.full = MCP("full", base)
        self.sid = bench_space(self.full)
        with open(os.path.join(fixture_dir, "space.json")) as f:
            fx = json.load(f)
        self.fx_types = fx["types"][FIXTURE_SPACE]
        self.fx_objects = [o for o in fx["objects"] if o["space"] == FIXTURE_SPACE]
        for o in self.fx_objects:
            # Already Done in the fixture, so a write to this look-alike would change nothing and
            # the before/after comparison would miss it. The fixture file itself stays frozen.
            if o["id"] == "obj-garden-old":
                o["properties"]["Status"] = "To do"
        self.seeded = None     # snapshot right after seeding
        self.dirty = True
        self.keys = {}         # (type, property name) -> property key
        try:
            with open(state_path) as f:
                self.state = json.load(f)
        except FileNotFoundError:
            self.state = {"ids": []}

    def _f(self, tool, **args):
        return self.full.call_json(tool, {"space_id": self.sid, **args})

    def _save_state(self, ids):
        self.state = {"ids": sorted(ids)}
        os.makedirs(os.path.dirname(self.state_path), exist_ok=True)
        with open(self.state_path, "w") as f:
            json.dump(self.state, f)

    def small(self):
        """A fresh session, so find numbers never carry over from another task."""
        return LiveSpace(MCP("small", self.base), self.sid)

    def _ids(self):
        return {o["id"]: o for o in list_all(self.full, "list_objects", self.sid)}

    def guard(self):
        """Stop if the space holds anything this bench didn't make."""
        foreign = [o.get("name") for i, o in self._ids().items() if i not in self.state["ids"]]
        if foreign:
            raise LiveError(f'"{BENCH_SPACE}" holds {len(foreign)} object(s) this bench did not record as its own: '
                            f'{", ".join(map(str, foreign[:10]))}. Nothing was deleted. Move or delete them in the app first')

    def schema(self):
        """Shape the built-in types like the fixture's. Custom types with the same names would lose:
        `create` with type "Task" picks the built-in key even when it isn't in the space yet."""
        self.guard()
        small = self.small()
        have = {t["key"] for t in list_all(self.full, "list_types", self.sid)}
        for t in self.fx_types:
            if t.lower() not in have:  # creating an object installs the built-in type
                small.call("create", {"space": small.short, "type": t, "name": f"ZZ Bench {t}"})
                self._save_state(set(self.state["ids"]) | {i for i, o in self._ids().items() if o.get("name") == f"ZZ Bench {t}"})
        small.small.close()
        props = list_all(self.full, "list_properties", self.sid)
        for t, spec in self.fx_types.items():
            defs = []
            for name, p in spec.items():
                same = [x for x in props if x["name"].lower() == name.lower()]
                hit = next((x for x in same if x["format"] == p["format"]), None)
                if hit is None:
                    key = "zzbench_" + name.lower().replace(" ", "_")
                    self._f("create_property", name=name, key=key, format=p["format"])
                    hit = {"key": key, "name": name, "format": p["format"]}
                    props.append(hit)
                for x in same:
                    if x["format"] != p["format"]:  # e.g. the built-in Author, an objects property
                        self._f("delete_property", key=x["key"])
                        props.remove(x)
                self.keys[t, name] = hit["key"]
                d = {"property": hit["key"]}
                if "options" in p:
                    got = {o["name"] for o in _rows(self._f("list_property_options", key=hit["key"], limit=100))}
                    if not set(p["options"]) <= got:
                        d = {"name": hit["name"], "format": p["format"], "options": [{"name": o} for o in p["options"]]}
                defs.append(d)
            if defs:
                self._f("update_type", type=t.lower(), property_definitions=defs, create_missing_options=True)

    def reset(self, force=False):
        """Put the space back to the seed (about 10 s, mostly search indexing). Does nothing when the last task changed nothing."""
        if not self.dirty and not force:
            return False
        self.guard()
        for i in self._ids():
            self._f("delete_object", object_id=i, permanent=True)
        self._wait(set())
        ids = {}
        for o in self.fx_objects:
            pr = {self.keys[o["type"], k]: ([ids[x] for x in v] if self.fx_types[o["type"]][k]["format"] == "objects" else v)
                  for k, v in o["properties"].items()}
            ids[o["id"]] = self._f("create_object", type=o["type"].lower(), name=o["name"], properties=pr, markdown=o["markdown"])["id"]
            self._save_state(set(self.state["ids"]) | {ids[o["id"]]})
        self._wait(set(ids.values()))
        self._wait_search()
        self._save_state(ids.values())
        self.seeded = self.snapshot()
        self.dirty = False
        return True

    def _wait(self, want, seconds=20):
        end = time.time() + seconds
        while True:
            got = set(self._ids())
            if got == want:
                return
            if time.time() > end:
                raise LiveError(f"the space didn't settle: {len(got)} objects listed, {len(want)} expected")
            time.sleep(0.3)

    def _wait_search(self, seconds=60):
        """Text search indexes new objects a few seconds late: until then `find` with a query answers
        "no matches", which would be scored against the model."""
        space, end = self.small(), time.time() + seconds
        try:
            left = [o["name"] for o in self.fx_objects]
            while left:
                left = [n for n in left if n not in space.small.call("find", {"space": space.short, "query": n})[0]]
                if left and time.time() > end:
                    raise LiveError(f"search still doesn't find {', '.join(left)} after {seconds} s")
                if left:
                    time.sleep(0.5)
        finally:
            space.small.close()

    def snapshot(self):
        out = {}
        for i in self._ids():
            d = self._f("get_object", object_id=i, ids="full")
            out[i] = {"type": d["type"], "name": d["properties"].get("name"),
                      "properties": {k: v for k, v in d["properties"].items() if k not in _SYSTEM},
                      "lines": [f'{b.get("type")}: {b.get("text", "")}' for b in d.get("blocks", [])]}
        return out

    def finish(self, space):
        """Compare with the seed and fill space.writes and space.bad_values the way the mock does."""
        space.small.close()
        after = self.snapshot()
        self._save_state(set(self.state["ids"]) | set(after))
        props = {p["key"]: p for p in list_all(self.full, "list_properties", self.sid)}
        types = {t["key"]: t["name"] for t in list_all(self.full, "list_types", self.sid)}
        space.writes, space.bad_values = diff(self.seeded, after, props, types)
        self.dirty = after != self.seeded


def _bad(fmt, v):
    if v in (None, "", []):
        return False
    if fmt == "number":
        return not _num_ok(v)
    if fmt == "date":
        try:
            datetime.date.fromisoformat(str(v)[:10])
            return False
        except ValueError:
            return True
    if fmt == "url":
        return not str(v).startswith(("http://", "https://"))
    if fmt == "checkbox":
        return not isinstance(v, bool)
    if fmt == "objects":
        return not all(str(x).startswith(("bafy", "participant-", "_")) for x in (v if isinstance(v, list) else [v]))
    return False


def diff(before, after, props, types):
    """(writes, bad_values) between two snapshots, in the shape checks.py reads."""
    writes, bad = [], []

    def fields(name, old, new):
        out = {}
        for k in sorted(set(old) | set(new)):
            if old.get(k) == new.get(k):
                continue
            p = props.get(k, {"name": k, "format": "text"})
            v = new.get(k)
            if _bad(p["format"], v):
                bad.append({"object": name, "property": p["name"], "value": v})
            if p["format"] == "select" and isinstance(v, list):
                v = v[0] if v else None
            if p["format"] == "date" and isinstance(v, str) and not _bad("date", v):
                v = v[:10]
            out[p["name"]] = v
        return out

    for i, o in after.items():
        old = before.get(i)
        if old is None:
            writes.append({"tool": "create", "object": o["name"], "type": types.get(o["type"], o["type"]),
                           "properties": fields(o["name"], {}, o["properties"]), "markdown": "\n".join(o["lines"])})
            continue
        ch = fields(old["name"], old["properties"], o["properties"])
        if o["name"] != old["name"]:
            ch["Name"] = o["name"]
        if o["type"] != old["type"]:
            ch["__type"] = types.get(o["type"], o["type"])
        if ch:
            writes.append({"tool": "set_properties", "object": old["name"], "changes": ch})
        if o["lines"] != old["lines"]:
            writes.append({"tool": "add_blocks", "object": old["name"],
                           "markdown": "\n".join(x for x in o["lines"] if x not in old["lines"]),
                           "removed": [x for x in old["lines"] if x not in o["lines"]]})
    writes += [{"tool": "delete", "object": o["name"]} for i, o in before.items() if i not in after]
    return writes, bad


# ------------------------------------------------------------------------- tasks
def live_tasks(tasks, today=None):
    """The mock's tasks, worded for the one live space and the real date. ms-other-space needs a
    second space, so it is left out."""
    tomorrow = ((today or datetime.date.today()) + datetime.timedelta(days=1)).isoformat()
    out = []
    for t in tasks:
        if t["id"] == "ms-other-space":
            continue
        t = json.loads(json.dumps(t).replace("ZZ Bench Home", BENCH_SPACE).replace("2026-12-19", tomorrow))
        if t["id"] == "tc-spaces":
            t["checks"][1]["words"] = [BENCH_SPACE]
        out.append(t)
    return out


def replay(space, calls, mock):
    """Run scripted [name, args] calls. The fixture's space id becomes the live one. Find numbers were
    written for the mock's ranking, so each is mapped by name: the mock runs alongside."""
    out, live_names = [], []
    for name, args in calls:
        live_args = {k: (space.short if v == FIXTURE_SPACE else v) for k, v in args.items()}
        ref = str(args.get("object", ""))
        if ref.isdigit() and 0 < int(ref) <= len(mock.handles):
            want = next(o["name"] for o in mock.objects if o["id"] == mock.handles[int(ref) - 1])
            if want in live_names:
                live_args["object"] = str(live_names.index(want) + 1)
        try:
            mock.call(name, args)
        except ToolError:
            pass
        try:
            r, err = space.call(name, live_args), False
        except ToolError as e:
            r, err = str(e), True
        if name == "find":
            live_names = [m.group(1) for m in re.finditer(r"^\d+\. (.*) \([^()]*\)$", r, re.M)]
        out.append({"name": name, "args": live_args, "error": err, "result": r})
    return out


# --------------------------------------------------------------- offline self-test
def selftest(fixture_dir):
    """The guard and the scoring, without a server. Returns a list of failures."""
    with open(os.path.join(fixture_dir, "tools-small.json")) as f:
        tools = json.load(f)["result"]["tools"]

    class Fake:
        sent = []

        def tools(self):
            return tools

        def call(self, name, args):
            self.sent.append((name, args))
            return "ok", False

    fake, bad = Fake(), []
    sid = "bafyother0lr5sfu.abc"
    sp = LiveSpace(fake, sid)
    refused = [("find", {"space": "h56yaq", "type": "Task"}), ("find", {"query": "x"}), ("find", {"space": ""}), ("find", {"space": ["lr5sfu"]}),
               ("create", {"space": "Desk", "type": "Task", "name": "x"}), ("read", {"object": "1", "space": "h56yaq"}),
               ("set_properties", {"object": "1", "space": "h56yaq", "set": {}}), ("delete_object", {}), ("find", "x")]
    for name, args in refused:
        try:
            sp.call(name, args)
            bad.append(f"live guard let through {name} {args}")
        except ToolError:
            pass
    if fake.sent:
        bad.append(f"live guard sent refused calls: {fake.sent}")
    if BENCH_SPACE not in sp.call("spaces", {}) or fake.sent:
        bad.append("live guard: spaces must be answered locally")
    sp.call("find", {"space": sp.short, "type": "Task"})
    sp.call("read", {"object": "1"})
    sp.call("read", {"object": "bafyelsewhere"})
    sp.call("set_properties", {"object": "1,bafyelsewhere", "set": {}})
    want = [sp.short, None, sp.short, sp.short]
    if [a.get("space") for _, a in fake.sent] != want:
        bad.append(f"live guard: calls went out as {fake.sent}")

    props = {"r": {"name": "Rating", "format": "number"}, "s": {"name": "Status", "format": "select"}, "d": {"name": "Due date", "format": "date"}}
    a = {"1": {"type": "book", "name": "Dune", "properties": {"r": 4}, "lines": ["paragraph: a"]},
         "2": {"type": "task", "name": "Gone", "properties": {}, "lines": []}}
    b = {"1": {"type": "book", "name": "Dune", "properties": {"r": "excellent"}, "lines": ["paragraph: a", "paragraph: b"]},
         "3": {"type": "task", "name": "New", "properties": {"s": ["Done"], "d": "2026-12-27T00:00:00Z"}, "lines": []}}
    w, v = diff(a, b, props, {"task": "Task"})
    if diff(a, a, props, {}) != ([], []):
        bad.append("live diff: an unchanged space must give no writes")
    if v != [{"object": "Dune", "property": "Rating", "value": "excellent"}]:
        bad.append(f"live diff: bad values {v}")
    if [x["tool"] for x in w] != ["set_properties", "add_blocks", "create", "delete"] or w[1]["markdown"] != "paragraph: b" \
            or w[2]["properties"] != {"Status": "Done", "Due date": "2026-12-27"} or w[2]["type"] != "Task":
        bad.append(f"live diff: writes {w}")
    return bad
