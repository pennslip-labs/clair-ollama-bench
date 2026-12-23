"""A fake Anytype space that answers the native MCP *small tier* tools.

It copies the behaviour recorded on a real anytype-cli bot (anytype-cli 0.5.4, heart 0.51.9).
Sources, all in clair-anybot: test-runs/2026-12-18-native-mcp (README and write-tests/log-*.txt),
notes/2026-11-25-probe-round.md, notes/memory/anytype-api-silent-failures.md, and the v2 API
description in test-runs/2026-11-25-bot/openapi-2025-11-08.json.

Recorded:
- find numbers its results 1, 2, ...; read and set_properties take that number as a string;
  numbers belong to the session and are reset by the next find. create also hands out a number.
- a handle, or a full object id, used before any find is refused: "no working session for ..."
  (an id is fine without a find when `space` is given, as the tool schema says)
- find with only a space lists objects unnumbered; past `limit` it says
  "N matches — showing L; narrow with filter or query, or raise limit"
- find is fuzzy: results are ranked by how many query words match, ties keep fixture order
- an unknown object: 'object "X" not found in space "S"'
- select options must exist and match case; the refusal lists the existing options
- unknown properties are refused with the full "set_properties rejected / set.X: unknown
  property ... (did you mean Y? — if not, ...)" text
- number, date, url and objects values are NOT checked (bug H1): they are stored as given,
  and the mock flags them so the benchmark can score the model, not the server
- remove of an entry the object does not have is a silent no-op
- property names accept keys, display names and spelling variants (due_date, dueDate, Due date)

Not recorded on the real server, so these follow the frozen tool schemas and keep the wording
in the server's style (say what is wrong and how to fix it):
- arguments of the wrong JSON type (a string where an object is required, "5" for an integer)
  are refused before the tool runs; unknown argument names are ignored
- add/remove on a property that is not a list is refused
- a null value clears a property

Nothing here talks to a network.
"""
import copy
import datetime
import difflib
import json
import os
import re

TODAY = datetime.date(2026, 12, 18)  # fixed, so date answers are the same on every machine
WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]


class ToolError(Exception):
    pass


class ArgError(ToolError):
    """Arguments that do not fit the tool's input schema (wrong JSON type, missing, out of range)."""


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


def _key(name):
    """Spelling-insensitive property key: Due date, due_date, dueDate and due-date are one name."""
    return re.sub(r"[^0-9a-z]", "", str(name).lower())


_JSON_TYPES = {"string": "a string", "integer": "an integer", "number": "a number", "boolean": "true or false",
               "array": "a list", "object": "an object", "null": "null"}


def _json_type(v):
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "boolean"
    if isinstance(v, int):
        return "integer"
    if isinstance(v, float):
        return "number"
    if isinstance(v, str):
        return "string"
    if isinstance(v, list):
        return "array"
    if isinstance(v, dict):
        return "object"
    return type(v).__name__


def _type_ok(v, want):
    got = _json_type(v)
    wants = want if isinstance(want, list) else [want]
    if got in wants:
        return True
    if got == "integer" and "number" in wants:
        return True
    if got == "number" and "integer" in wants and float(v).is_integer():
        return True
    return False


def _schema_errors(schema, value, path):
    """The few JSON Schema rules the frozen tool schemas use. Returns a list of messages."""
    want = schema.get("type")
    if want and not _type_ok(value, want):
        wants = want if isinstance(want, list) else [want]
        return [f'{path} must be {" or ".join(_JSON_TYPES.get(w, w) for w in wants)}, got {_JSON_TYPES.get(_json_type(value), _json_type(value))}']
    errs = []
    if isinstance(value, str):
        if "minLength" in schema and len(value) < schema["minLength"]:
            errs.append(f"{path} must not be empty" if schema["minLength"] == 1 else f"{path} is shorter than {schema['minLength']} characters")
        if "maxLength" in schema and len(value) > schema["maxLength"]:
            errs.append(f"{path} is longer than {schema['maxLength']} characters")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            errs.append(f"{path} must be at least {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            errs.append(f"{path} must be at most {schema['maximum']}")
    if "enum" in schema and value not in schema["enum"]:
        errs.append(f'{path} must be one of {", ".join(map(str, schema["enum"]))}')
    if isinstance(value, dict):
        if "maxProperties" in schema and len(value) > schema["maxProperties"]:
            errs.append(f"{path} has more than {schema['maxProperties']} entries")
        extra = schema.get("additionalProperties")
        props = schema.get("properties") or {}
        for k, v in value.items():
            if k in props:
                if v is not None:
                    errs += _schema_errors(props[k], v, f"{path}.{k}" if path else k)
            elif isinstance(extra, dict):
                errs += _schema_errors(extra, v, f"{path}.{k}" if path else k)
    return errs


class MockSpace:
    def __init__(self, fixture_path):
        with open(fixture_path) as f:
            data = json.load(f)
        self.schemas = {}
        tools_path = os.path.join(os.path.dirname(fixture_path), "tools-small.json")
        if os.path.exists(tools_path):
            with open(tools_path) as f:
                self.schemas = {t["name"]: t["inputSchema"] for t in json.load(f)["result"]["tools"]}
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

    def _obj(self, ref, space=None):
        """The `object` argument: a handle number from the last find, or a full object id."""
        ref = str(ref).strip()
        if ref.isdigit():
            if not self.handles:
                raise ToolError(f"no working session for handle {ref} — run find first: it numbers the results (1, 2, …) and sets the working space")
            i = int(ref) - 1
            if i < 0 or i >= len(self.handles):
                raise ToolError(f"handle {ref} is out of range — the last find numbered 1 to {len(self.handles)}")
            ref = self.handles[i]
        else:
            sid = self._space(space) if space else self.working_space
            if sid is None:
                raise ToolError(f'no working session for object "{ref}" — run find first: it numbers the results (1, 2, …) and sets the working space, or pass space')
            for o in self.objects:
                if o["id"] == ref and o["space"] == sid:
                    return o
            raise ToolError(f'object "{ref}" not found in space "{sid}"')
        for o in self.objects:
            if o["id"] == ref:
                return o
        raise ToolError(f'object "{ref}" not found in space "{self.working_space}"')

    def _obj_value(self, ref, sid):
        """A value of an objects property: a handle number, a full id or the exact name (per the tool description)."""
        ref = str(ref).strip()
        if ref.isdigit():
            return self._obj(ref)
        for o in self.objects:
            if o["space"] == sid and ref in (o["id"], o["name"]):
                return o
        raise ToolError(f'object "{ref}" not found in space "{sid}"')

    def _props_of(self, o):
        return self.types[o["space"]][o["type"]]

    def _check_value(self, o, pname, value, tool="set_properties", path="set"):
        """Return (property, stored value), raising ToolError where the real server refuses."""
        props = self._props_of(o)
        match = next((p for p in props if _key(p) == _key(pname)), None)
        if match is None:
            if _key(pname) in ("name", "description"):
                return pname.capitalize(), value
            known = sorted(list(props) + ["Description", "Name"], key=str.lower)
            near = difflib.get_close_matches(pname, list(props), n=1, cutoff=0.6)
            how = "list all with `describe` on the type (its property listing may be truncated), or create it with an operation outside this tool set (create_property)"
            hint = f" (did you mean {near[0]}? — if not, {how})" if near else f" ({how})"
            raise ToolError(f'{tool} rejected\n  {path}.{pname}: unknown property "{pname}" — known properties: {", ".join(known)} ({len(known)} total){hint}')
        if value is None:
            return match, None  # clears the property
        spec = props[match]
        fmt = spec["format"]
        if fmt in ("select", "multi_select"):
            vals = value if isinstance(value, list) else [value]
            for v in vals:
                if not isinstance(v, str) or v not in spec["options"]:
                    raise ToolError(f'property "{match}" has no option named "{v}" — this tool never creates options; existing: {", ".join(sorted(spec["options"], key=str.lower))}')
            if fmt == "select" and len(vals) != 1:
                raise ToolError(f'{tool} rejected\n  {path}.{match}: "{match}" is a select property and takes one option, got {len(vals)} — existing: {", ".join(sorted(spec["options"], key=str.lower))}')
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
                    ids.append(self._obj_value(v, o["space"])["id"])
                except ToolError:
                    ok = False
                    ids.append(v)
            value = ids
        elif fmt == "text":
            ok = isinstance(value, str)
        if not ok:
            self.bad_values.append({"object": o["name"], "property": match, "value": value})
        return match, value

    def _row(self, o):
        return f'{o["name"]} ({o["type"]})'

    # -------------------------------------------------------------------- tools
    def call(self, name, args):
        fn = getattr(self, "t_" + name, None) if isinstance(name, str) and name.isidentifier() else None
        if fn is None:
            raise ToolError(f'unknown tool "{name}" — available: spaces, find, read, describe, create, set_properties, add_blocks, edit_text')
        if not isinstance(args, dict):
            raise ToolError("arguments must be a JSON object")
        schema = self.schemas.get(name)
        if schema:
            args = {k: v for k, v in args.items() if k in schema.get("properties", {})}  # unknown names are ignored
            errs = _schema_errors(schema, args, "")
            missing = [k for k in schema.get("required", []) if args.get(k) is None]
            if missing:
                errs.insert(0, f'{", ".join(missing)} {"is" if len(missing) == 1 else "are"} required')
            if errs:
                raise ArgError(f"{name} rejected\n  " + "\n  ".join(errs) + "\n  — fix the arguments to match the tool's input schema and call again")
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
        total = len(objs)
        objs = objs[: max(1, int(limit))]
        self.working_space = sid
        self.handles = [o["id"] for o in objs]
        if not objs:
            return "0 matches"
        tail = f"\n{total} matches — showing {len(objs)}; narrow with filter or query, or raise limit" if total > len(objs) else f"\n{total} matches"
        return "\n".join(f"{i}. {self._row(o)}" for i, o in enumerate(objs, 1)) + tail

    def _match_filter(self, o, filt):
        for clause in re.split(r"\s+AND\s+", filt, flags=re.I):
            m = re.match(r'\s*([\w ]+?)\s*(!=|<=|>=|=|<|>)\s*"?([^"]*)"?\s*$', clause)
            if not m:
                raise ToolError(f'filter: cannot read "{clause}" — write Property = value, string values in double quotes, multi-word names with underscores (Due_date)')
            pname, op, val = m.group(1).replace("_", " ").strip(), m.group(2), m.group(3).strip()
            if re.match(r"[=<>!]", val) or re.search(r"\s(OR|IS)\s", " " + val + " ", flags=re.I):
                # "Priority == High" or "A OR B": refused rather than matched as one odd value, which
                # would silently return nothing. Not recorded on the real server.
                raise ToolError(f'filter: cannot read "{clause.strip()}" — write Property = value (one =), join clauses with AND, string values in double quotes, multi-word names with underscores (Due_date)')
            props = self._props_of(o)
            key = next((p for p in props if _key(p) == _key(pname)), None)
            cmp = {"=": lambda x, y: x == y, "!=": lambda x, y: x != y, "<": lambda x, y: x < y,
                   ">": lambda x, y: x > y, "<=": lambda x, y: x <= y, ">=": lambda x, y: x >= y}[op]
            if key is None and _key(pname) == "name":  # every object has a name
                if not cmp(o["name"].lower(), val.lower()):
                    return False
                continue
            if key is not None and props[key].get("format") == "date":
                # The schema's own example compares a date with currentWeek(); the server's notes say
                # dates accept today, tomorrow, +3d and weekday names.
                if re.fullmatch(r"\w+\(\)", val):
                    if val.lower() != "currentweek()":
                        raise ToolError(f'filter: unknown function "{val}" — compare dates with currentWeek(), today, tomorrow, +3d, a weekday name or 2026-12-31')
                    want = (TODAY - datetime.timedelta(days=TODAY.weekday())).isoformat()
                else:
                    want, ok = _parse_date(val)
                    if not ok:
                        raise ToolError(f'filter: cannot read the date "{val}" — use currentWeek(), today, tomorrow, +3d, a weekday name or 2026-12-31')
                have = o["properties"].get(key)
                if not isinstance(have, str) or not cmp(have[:10], want[:10]):
                    return False
                continue
            if key is None:
                if all(_key(pname) not in {_key(p) for p in self._props_of(x)} for x in self.objects if x["space"] == o["space"]):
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
        o = self._obj(object, space)
        doc = {"type": o["type"], "properties": {"Name": o["name"], **{k: v for k, v in o["properties"].items() if k != "Name"}},
               "markdown": o["markdown"]}
        return json.dumps(doc, ensure_ascii=False)

    def t_describe(self, space=None, type=None, options=None, starting_with=None, **_):
        if not space or not type:
            raise ToolError('describe: "space" and "type" are required')
        sid = self._space(space)
        t = self._type(sid, type)
        if options:
            props = self.types[sid][t]
            p = next((x for x in props if _key(x) == _key(options)), None)
            if p is None or "options" not in props[p]:
                with_opts = [x for x in props if "options" in props[x]]
                raise ToolError(f'describe: type {t} has no select property "{options}" — select properties: {", ".join(with_opts) or "none"}')
            opts = [x for x in props[p]["options"] if not starting_with or x.lower().startswith(starting_with.lower())]
            return f"options of {p}: " + (", ".join(opts) if opts else "none") + f"\n{len(opts)} options"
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
            key, val = self._check_value(o, k, v, tool="create", path="properties")
            if key == "Name":
                if not isinstance(val, str) or not val.strip():
                    raise ToolError('create rejected\n  properties.Name: the name must be non-empty text — or leave it out and use name')
                o["name"] = val
            else:
                o["properties"][key] = val
        self._next += 1
        self.objects.append(o)
        if self.working_space != sid:
            self.handles = []
        self.working_space = sid
        self.handles.append(o["id"])
        self.writes.append({"tool": "create", "object": name, "type": t, "properties": dict(o["properties"])})
        return f'created {o["id"]} ({t}) — handle {len(self.handles)}'

    def t_set_properties(self, object=None, set=None, add=None, remove=None, type=None, space=None, **_):
        if object is None:
            raise ToolError('set_properties: "object" is required')
        targets = [self._obj(r, space) for r in str(object).split(",")]
        out = []
        for o in targets:
            changes = {}
            new_type = self._type(o["space"], type) if type else None
            view = dict(o, type=new_type) if new_type else o  # type is applied before set/add/remove
            for k, v in (set or {}).items():
                key, val = self._check_value(view, k, v, path="set")
                if key == "Name" and (not isinstance(val, str) or not val.strip()):
                    raise ToolError('set_properties rejected\n  set.Name: the name must be non-empty text')
                changes[key] = val
            for path, edits in (("add", add), ("remove", remove)):
                for k, v in (edits or {}).items():
                    key, val = self._check_value(view, k, v, path=path)
                    fmt = self._props_of(view).get(key, {}).get("format")
                    if fmt not in ("multi_select", "objects"):
                        raise ToolError(f'set_properties rejected\n  {path}.{k}: "{key}" is {"a " + fmt if fmt else "not a list"} property, not a list — use set to replace its value')
                    vals = [] if val is None else (val if isinstance(val, list) else [val])
                    cur = changes.get(key, o["properties"].get(key)) or []
                    if path == "add":
                        changes[key] = cur + [x for x in vals if x not in cur]
                    else:
                        changes[key] = [x for x in cur if x not in vals]
            if new_type:
                o["type"] = new_type
                changes = {"__type": new_type, **changes}
            for k, v in changes.items():
                if k == "__type":
                    continue
                if k == "Name":
                    o["name"] = v
                else:
                    o["properties"][k] = v
            self.writes.append({"tool": "set_properties", "object": o["name"], "changes": changes})
            out.append(f'updated {o["name"]}: ' + ", ".join(f"{k}={v}" for k, v in changes.items()))
        return "\n".join(out)

    def t_add_blocks(self, object=None, markdown=None, space=None, **_):
        if object is None or not markdown:
            raise ToolError('add_blocks: "object" and "markdown" are required')
        o = self._obj(object, space)
        o["markdown"] = (o["markdown"] + "\n" + markdown).strip()
        self.writes.append({"tool": "add_blocks", "object": o["name"], "markdown": markdown})
        return f'added to {o["name"]}'

    def t_edit_text(self, object=None, find=None, replace=None, space=None, **_):
        if object is None or not find or replace is None:
            raise ToolError('edit_text: "object", "find" and "replace" are required')
        o = self._obj(object, space)
        if find not in o["markdown"]:
            raise ToolError(f'edit_text: "{find}" does not occur in {o["name"]} — read it first')
        o["markdown"] = o["markdown"].replace(find, replace, 1)
        self.writes.append({"tool": "edit_text", "object": o["name"], "find": find, "replace": replace})
        return f'edited {o["name"]}'
