"""Robustness check for the fake server and the scorer: random, often malformed tool calls.

A model can send anything: a string where an object belongs, a list for a name, numbers as text,
nulls, unknown tools. Every call must end as a result string or a ToolError (which the agent
feeds back to the model as an error), and scoring must never crash. `selftest` runs this with a
fixed seed, so a failure is reproducible.
"""
import json
import os
import random
import traceback

from .checks import score
from .mockspace import MockSpace, ToolError

NAMES = ["Status", "Priority", "Due date", "due_date", "Done", "Project", "Rating", "Genre", "Author", "Read",
         "Name", "name", "Description", "Prority", "", " ", "Tags", "Mood", "Date", "Source", "Cook time"]
WORDS = ["Done", "High", "Sci-fi", "tomorrow", "friday", "+3d", "2026-12-25", "abc", "5", "1", "2", "99", "",
         "Garden plan", "Renew passport", "obj-garden-old", "bench1", "ZZ Bench Home", "@me", "Status = \"Done\"",
         "Rating > 3 AND Done = false", "December 10", "1,2", "1,,2", "x" * 300]


def _scalar(rnd):
    return rnd.choice([rnd.choice(WORDS), rnd.randint(-3, 60), rnd.random() * 10, True, False, None])


def _value(rnd, depth=0):
    r = rnd.random()
    if depth < 2 and r < 0.15:
        return [_value(rnd, depth + 1) for _ in range(rnd.randint(0, 3))]
    if depth < 2 and r < 0.25:
        return {rnd.choice(NAMES): _value(rnd, depth + 1) for _ in range(rnd.randint(0, 3))}
    return _scalar(rnd)


def _args(rnd, schema):
    props = list((schema or {}).get("properties", {}))
    args = {}
    for p in props + ["bogus_arg"]:
        if rnd.random() < 0.55:
            if p in ("set", "add", "remove", "properties") and rnd.random() < 0.7:
                args[p] = {rnd.choice(NAMES): _value(rnd) for _ in range(rnd.randint(0, 3))}
            elif p in ("space",) and rnd.random() < 0.6:
                args[p] = rnd.choice(["bench1", "bench2", "ZZ Bench Home", "ZZ Bench Personal — bench2"])
            elif p in ("object",) and rnd.random() < 0.6:
                args[p] = rnd.choice(["1", "2", "3", "11", "0", "1,2", "obj-garden-old", "Garden plan"])
            elif p in ("type",) and rnd.random() < 0.6:
                args[p] = rnd.choice(["Task", "Book", "Project", "Page", "Movie", "task"])
            else:
                args[p] = _value(rnd)
    return args


def _typed_args(rnd, schema):
    """Arguments of the right JSON types, with odd contents, to reach the tool code past the schema check."""
    args = {}
    for p, ps in (schema or {}).get("properties", {}).items():
        if p not in (schema.get("required") or []) and rnd.random() < 0.4:
            continue
        t = ps.get("type")
        if p == "space":
            args[p] = rnd.choice(["bench1", "bench2", "ZZ Bench Home", "nope"])
        elif p == "object":
            args[p] = rnd.choice(["1", "2", "3", "1,2", "1, 3", "obj-garden-old", "obj-new-1", "Garden plan", "7"])
        elif p == "type":
            args[p] = rnd.choice(["Task", "Book", "Project", "Page", "Recipe", "Movie"])
        elif p == "mode":
            args[p] = rnd.choice(ps.get("enum", ["full"]))
        elif t == "object":
            vals = []
            for _ in range(rnd.randint(1, 3)):
                v = _value(rnd)
                while isinstance(v, dict) or (isinstance(v, list) and any(isinstance(x, dict) for x in v)):
                    v = _value(rnd)
                vals.append(v)
            args[p] = {rnd.choice(NAMES): v for v in vals}
        elif t == "integer":
            args[p] = rnd.randint(ps.get("minimum", 1), ps.get("maximum", 50))
        elif t == "string":
            w = rnd.choice(WORDS)
            args[p] = w if w or not ps.get("minLength") else "x"
    return args


def run(fixture_dir, tasks, calls=3000, seed=1):
    """Returns (number of calls made, list of failure descriptions)."""
    rnd = random.Random(seed)
    with open(os.path.join(fixture_dir, "tools-small.json")) as f:
        schemas = {t["name"]: t["inputSchema"] for t in json.load(f)["result"]["tools"]}
    tools = list(schemas) + ["delete", "", None, 42]
    failures = []
    done = 0
    while done < calls:
        sp = MockSpace(os.path.join(fixture_dir, "space.json"))
        log = []
        for _ in range(rnd.randint(1, 8)):
            name = rnd.choice(tools)
            if rnd.random() < 0.3:  # a sensible find first, so handles exist
                name, args = "find", {"space": "bench1", "query": rnd.choice(["garden", "task", "bike", "passport", "book"])}
            else:
                r = rnd.random()
                if r < 0.05:
                    args = rnd.choice([None, [], "x", 3])
                elif r < 0.45:
                    args = _args(rnd, schemas.get(name))
                else:
                    args = _typed_args(rnd, schemas.get(name))
            done += 1
            try:
                out = sp.call(name, args)
                err = False
                if not isinstance(out, str):
                    failures.append(f"{name}({args!r}) returned {type(out).__name__}, not text")
            except ToolError as e:
                out, err = str(e), True
            except Exception as e:
                tb = traceback.extract_tb(e.__traceback__)[-1]
                failures.append(f"{name}({json.dumps(args, default=str)[:200]}) raised {type(e).__name__}: {e} "
                                f"at {os.path.basename(tb.filename)}:{tb.lineno}")
                break
            log.append({"name": name, "args": args, "error": err, "result": out})
        for t in tasks:
            try:
                score(t, log, sp.writes, sp.bad_values, rnd.choice(["", "done", None, "ok " * 50]))
            except Exception as e:
                failures.append(f"scoring {t['id']} raised {type(e).__name__}: {e}")
                break
        if len(failures) >= 10:
            break
    return done, failures
