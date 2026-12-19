"""A fake Anytype space that answers the native MCP *small tier* tools.

It copies the behaviour recorded on a real anytype-cli bot (anytype-cli 0.5.4, heart 0.51.9,
see clair-anybot test-runs/2026-12-18-native-mcp):
- find numbers its results 1, 2, ...; read and set_properties take that number as a string;
  numbers belong to the session and are reset by the next find
- find with only a space lists objects unnumbered
- find is fuzzy: results are ranked by how many query words match, ties keep fixture order
- select options must exist; unknown properties are refused with "did you mean"
- number, date, url and objects values are NOT checked (bug H1): they are stored as given,
  and the mock flags them so the benchmark can score the model, not the server

Nothing here talks to a network.
"""
import copy
import datetime
import difflib
import json
import re

TODAY = datetime.date(2026, 12, 18)  # fixed, so date answers are the same on every machine
WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]


class ToolError(Exception):
    pass


def _parse_date(v):
    """Return (iso, ok). Accepts ISO dates, today, tomorrow, yesterday, +Nd, weekday names."""
    if not isinstance(v, str):
        return v, False
    s = v.strip().lower()
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}(t[\d:]+z?)?", s):
        return v[:10], True
    if s == "today":
        return TODAY.isoformat(), True
    if s == "tomorrow":
        return (TODAY + datetime.timedelta(days=1)).isoformat(), True
    if s == "yesterday":
        return (TODAY - datetime.timedelta(days=1)).isoformat(), True
    m = re.fullmatch(r"\+(\d+)d", s)
    if m:
        return (TODAY + datetime.timedelta(days=int(m.group(1)))).isoformat(), True
    for prefix in ("next ", "this ", ""):
        if s.startswith(prefix) and s[len(prefix):] in WEEKDAYS:
            ahead = (WEEKDAYS.index(s[len(prefix):]) - TODAY.weekday()) % 7 or 7
            return (TODAY + datetime.timedelta(days=ahead)).isoformat(), True
    return v, False  # stored as-is, like the real server (H1)


def _num_ok(v):
    if isinstance(v, bool):
        return False
    if isinstance(v, (int, float)):
        return True
    return isinstance(v, str) and re.fullmatch(r"-?\d+(\.\d+)?", v.strip()) is not None


class MockSpace:
    def __init__(self, fixture_path):
        with open(fixture_path) as f:
            data = json.load(f)
        self.spaces = data["spaces"]
        self.types = data["types"]
        self.objects = copy.deepcopy(data["objects"])
        self.handles = []          # object ids numbered by the last find
        self.working_space = None
        self.writes = []           # every successful write, for scoring
        self.bad_values = []       # values that do not fit the property format (H1)
        self._next = 1

    # ------------------------------------------------------------------ helpers
    def _space(self, sid):
        for s in self.spaces:
            if sid in (s["id"], s["name"]):
                return s["id"]
        known = ", ".join(f'{s["name"]} — {s["id"]}' for s in self.spaces)
        raise ToolError(f'space "{sid}" not found — known spaces: {known}; run spaces to list them')

    def _type(self, sid, tname):
        for t in self.types[sid]:
            if t.lower() == str(tname).lower():
                return t
        known = ", ".join(sorted(self.types[sid]))
        raise ToolError(f'type "{tname}" not found in space "{sid}" — known types: {known}')

    def _obj(self, ref):
        ref = str(ref).strip()
        if ref.isdigit():
            if not self.handles:
                raise ToolError(f"no working session for handle {ref} — run find first: it numbers the results (1, 2, …) and sets the working space")
            i = int(ref) - 1
            if i < 0 or i >= len(self.handles):
                raise ToolError(f"handle {ref} is out of range — the last find numbered 1 to {len(self.handles)}")
            ref = self.handles[i]
        for o in self.objects:
            if o["id"] == ref:
                return o
        for o in self.objects:  # exact name, as set_properties accepts for object values
            if o["name"] == ref:
                return o
        raise ToolError(f'object "{ref}" not found — run find and pass its number')

    def _props_of(self, o):
        return self.types[o["space"]][o["type"]]

    def _check_value(self, o, pname, value, mode="set"):
        """Return the stored value, raising ToolError where the real server refuses."""
        props = self._props_of(o)
        match = next((p for p in props if p.lower() == pname.lower()), None)
        if match is None:
            if pname.lower() in ("name", "description"):
                return pname, value
            near = difflib.get_close_matches(pname, list(props), n=1, cutoff=0.6)
            hint = f" (did you mean {near[0]}?)" if near else ""
            raise ToolError(f'set_properties rejected\n  set.{pname}: unknown property "{pname}" — known properties: {", ".join(props)}{hint}')
        spec = props[match]
        fmt = spec["format"]
        if fmt in ("select", "multi_select"):
            vals = value if isinstance(value, list) else [value]
            for v in vals:
                if v not in spec["options"]:
                    raise ToolError(f'property "{match}" has no option named "{v}" — this tool never creates options; existing: {", ".join(spec["options"])}')
            return match, (vals if fmt == "multi_select" else vals[0])
        ok = True
        if fmt == "number":
            ok = _num_ok(value)
            if ok and isinstance(value, str):
                value = float(value) if "." in value else int(value)
        elif fmt == "date":
            value, ok = _parse_date(value)
        elif fmt == "url":
            ok = isinstance(value, str) and value.startswith(("http://", "https://"))
        elif fmt == "checkbox":
            if isinstance(value, str) and value.lower() in ("true", "yes", "false", "no"):
                value = value.lower() in ("true", "yes")
            ok = isinstance(value, bool)
        elif fmt == "objects":
            vals = value if isinstance(value, list) else [value]
            ids = []
            for v in vals:
                try:
                    ids.append(self._obj(v)["id"])
                except ToolError:
                    ok = False
                    ids.append(v)
            value = ids
        if not ok:
            self.bad_values.append({"object": o["name"], "property": match, "value": value})
        return match, value

    def _row(self, o):
        return f'{o["name"]} ({o["type"]})'

    # -------------------------------------------------------------------- tools
    def call(self, name, args):
        fn = getattr(self, "t_" + name, None)
        if fn is None:
            raise ToolError(f'unknown tool "{name}" — available: spaces, find, read, describe, create, set_properties, add_blocks, edit_text')
        if not isinstance(args, dict):
            raise ToolError("arguments must be a JSON object")
        return fn(**{k: v for k, v in args.items() if v is not None})

    def t_spaces(self, limit=25, **_):
        rows = [f'{s["name"]} — {s["id"]}' for s in self.spaces[:limit]]
        return "\n".join(rows) + f"\n{len(rows)} spaces\npass the id after the dash as space to find, describe and create"

    def t_find(self, space=None, query=None, type=None, filter=None, limit=10, **_):
        if not space:
            raise ToolError('find: "space" is required — run spaces to list space ids')
        sid = self._space(space)
        objs = [o for o in self.objects if o["space"] == sid]
        if not (query or type or filter):
            return ("nothing was searched for: find with only a space has no criterion to match on, so this is a listing of what the space holds — not results, and not numbered.\n"
                    + "\n".join("  " + self._row(o) for o in objs)
                    + f"\n{len(objs)} objects\nto address one, run find again with query (words from its name), type or filter — a search numbers its results 1, 2, …, and those numbers are what `object` takes.")
        if type:
            t = self._type(sid, type)
            objs = [o for o in objs if o["type"] == t]
        if filter:
            objs = [o for o in objs if self._match_filter(o, filter)]
        if query:
            words = [w for w in re.findall(r"\w+", query.lower()) if len(w) > 1]
            scored = []
            for idx, o in enumerate(objs):
                hay = (o["name"] + " " + o["markdown"]).lower()
                score = sum(1 for w in words if w in hay)
                if score:
                    scored.append((-score, idx, o))
            objs = [o for _, _, o in sorted(scored, key=lambda x: (x[0], x[1]))]
        objs = objs[: int(limit)]
        self.working_space = sid
        self.handles = [o["id"] for o in objs]
        if not objs:
            return "0 matches"
        return "\n".join(f"{i}. {self._row(o)}" for i, o in enumerate(objs, 1)) + f"\n{len(objs)} matches"

    def _match_filter(self, o, filt):
        for clause in re.split(r"\s+AND\s+", filt, flags=re.I):
            m = re.match(r'\s*([\w ]+?)\s*(!=|<=|>=|=|<|>)\s*"?([^"]*)"?\s*$', clause)
            if not m:
                raise ToolError(f'filter: cannot read "{clause}" — write Property = value, string values in double quotes, multi-word names with underscores (Due_date)')
            pname, op, val = m.group(1).replace("_", " ").strip(), m.group(2), m.group(3)
            props = self._props_of(o)
            key = next((p for p in props if p.lower() == pname.lower()), None)
            if key is None:
                if all(pname.lower() not in {p.lower() for p in self._props_of(x)} for x in self.objects if x["space"] == o["space"]):
                    raise ToolError(f'filter: unknown property "{pname}"')
                return False
            have = o["properties"].get(key)
            if isinstance(have, list):
                have_s = [str(h).lower() for h in have]
                hit = val.lower() in have_s
            elif isinstance(have, bool):
                hit = str(have).lower() == val.lower()
            elif isinstance(have, (int, float)) and _num_ok(val):
                a, b = float(have), float(val)
                hit = {"=": a == b, "!=": a != b, "<": a < b, ">": a > b, "<=": a <= b, ">=": a >= b}[op]
                if not hit:
                    return False
                continue
            else:
                hit = str(have).lower() == val.lower() if have is not None else False
                if op in ("<", ">", "<=", ">=") and have is not None:
                    a, b = str(have), val
                    hit = {"<": a < b, ">": a > b, "<=": a <= b, ">=": a >= b}[op]
                    if not hit:
                        return False
                    continue
            if (op == "=" and not hit) or (op == "!=" and hit):
                return False
        return True

    def t_read(self, object=None, space=None, **_):
        if object is None:
            raise ToolError('read: "object" is required — a handle number from the last find')
        if not isinstance(object, str):
            raise ToolError('read: "object" must be a string')
        o = self._obj(object)
        doc = {"type": o["type"], "properties": dict(Name=o["name"], **o["properties"]), "markdown": o["markdown"]}
        return json.dumps(doc, ensure_ascii=False)

    def t_describe(self, space=None, type=None, **_):
        if not space or not type:
            raise ToolError('describe: "space" and "type" are required')
        sid = self._space(space)
        t = self._type(sid, type)
        lines = [f"type {t}", "properties of this type:"]
        for p, spec in self.types[sid][t].items():
            opts = f'({", ".join(spec["options"])})' if "options" in spec else ""
            lines.append(f'  {p}: {spec["format"]}{opts}')
        lines.append("use these exact property names and option names in create and set_properties")
        return "\n".join(lines)

    def t_create(self, space=None, type=None, name=None, properties=None, markdown="", **_):
        if not (space and type and name):
            raise ToolError('create: "space", "type" and "name" are required')
        sid = self._space(space)
        t = self._type(sid, type)
        o = {"id": f"obj-new-{self._next}", "space": sid, "type": t, "name": name, "properties": {}, "markdown": markdown or ""}
        for k, v in (properties or {}).items():
            key, val = self._check_value(o, k, v)
            o["properties"][key] = val
        self._next += 1
        self.objects.append(o)
        self.handles.append(o["id"])
        self.writes.append({"tool": "create", "object": name, "type": t, "properties": dict(o["properties"])})
        return f'created {o["id"]} ({t}) — handle {len(self.handles)}'

    def t_set_properties(self, object=None, set=None, add=None, remove=None, type=None, space=None, **_):
        if object is None:
            raise ToolError('set_properties: "object" is required')
        targets = [self._obj(r) for r in str(object).split(",")]
        out = []
        for o in targets:
            changes = {}
            for k, v in (set or {}).items():
                key, val = self._check_value(o, k, v)
                changes[key] = val
            for k, v in (add or {}).items():
                key, val = self._check_value(o, k, v)
                cur = o["properties"].get(key) or []
                changes[key] = cur + [x for x in (val if isinstance(val, list) else [val]) if x not in cur]
            for k, v in (remove or {}).items():
                key, val = self._check_value(o, k, v)
                cur = o["properties"].get(key) or []
                changes[key] = [x for x in cur if x not in (val if isinstance(val, list) else [val])]
            if type:
                changes["__type"] = self._type(o["space"], type)
            for k, v in changes.items():
                if k == "__type":
                    o["type"] = v
                elif k.lower() == "name":
                    o["name"] = v
                else:
                    o["properties"][k] = v
            self.writes.append({"tool": "set_properties", "object": o["name"], "changes": changes})
            out.append(f'updated {o["name"]}: ' + ", ".join(f"{k}={v}" for k, v in changes.items()))
        return "\n".join(out)

    def t_add_blocks(self, object=None, markdown=None, **_):
        if object is None or not markdown:
            raise ToolError('add_blocks: "object" and "markdown" are required')
        o = self._obj(object)
        o["markdown"] = (o["markdown"] + "\n" + markdown).strip()
        self.writes.append({"tool": "add_blocks", "object": o["name"], "markdown": markdown})
        return f'added to {o["name"]}'

    def t_edit_text(self, object=None, find=None, replace=None, **_):
        if object is None or find is None or replace is None:
            raise ToolError('edit_text: "object", "find" and "replace" are required')
        o = self._obj(object)
        if find not in o["markdown"]:
            raise ToolError(f'edit_text: "{find}" does not occur in {o["name"]} — read it first')
        o["markdown"] = o["markdown"].replace(find, replace, 1)
        self.writes.append({"tool": "edit_text", "object": o["name"], "find": find, "replace": replace})
        return f'edited {o["name"]}'
