#!/usr/bin/env python3
"""clair-ollama-bench: which local models work best for the Anytype agent on this machine?

  python3 bench.py auto                 specs -> suggest -> (pull, after asking) -> run -> report
  python3 bench.py specs                show this machine's specs
  python3 bench.py suggest              which catalog models fit, and the pull commands
  python3 bench.py pull MODEL [...]     download models through Ollama (or --suggested)
  python3 bench.py run [options]        run the suites, one model at a time
  python3 bench.py report FILE.json     rebuild the Markdown report from a results file
  python3 bench.py rescore FILE.json    score saved runs again with the current checks (new file)
  python3 bench.py transcript FILE.json one run step by step: thinking, what it said, tool calls
  python3 bench.py live check|run ...   the same tasks in a real Anytype test space (see README)
  python3 bench.py selftest             replay scripted answers against the mock (no Ollama needed)

Standard library only. Talks to Ollama at $OLLAMA_HOST (default http://127.0.0.1:11434).
Tool calls go to a fake space in data/fixtures. Only `live` touches a real Anytype server, and only
the one dedicated test space.

"""
import argparse
import datetime
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from clairbench import __version__, catalog, ollama, report, specs, speed  # noqa: E402
from clairbench.agent import run_task, split_thinking  # noqa: E402
from clairbench.checks import score  # noqa: E402
from clairbench.mockspace import MockSpace, ToolError  # noqa: E402
from clairbench.progress import Progress, byte_bar, fmt_secs  # noqa: E402

FIXTURE = "anytype-small-2026-12-18"
FIXTURE_DIR = os.path.join(ROOT, "data", "fixtures", FIXTURE)
TASKS = os.path.join(ROOT, "data", "tasks", "tools.json")
CATALOG = os.path.join(ROOT, "data", "models.json")
OUT_DIR = os.path.join(ROOT, "results", "local")

# One line each for the plan overview: what a task category tests.
CAT_INFO = {
    "tool_choice": "picks the right tool for a plain request",
    "multi_step": "chains lookups (space, type, options) before it writes",
    "trap": "asks or refuses instead of guessing, bulk-deleting or obeying text inside objects",
}


def load_tasks(ids=None):
    with open(TASKS) as f:
        tasks = json.load(f)["tasks"]
    if ids:
        want = set(ids.split(","))
        tasks = [t for t in tasks if t["id"] in want or t["category"] in want]
    return tasks


def cmd_specs(a):
    s = specs.gather()
    print(specs.pretty(s))
    try:
        print(f"Ollama: {ollama.version()} at {ollama.BASE}")
    except ollama.OllamaError as e:
        print(f"Ollama: not reachable ({e})")
    return s


def _suggest_rows():
    s = specs.gather()
    try:
        inst = ollama.installed()
    except ollama.OllamaError:
        inst = []
    rows, budget = catalog.suggest(catalog.load(CATALOG), s, inst)
    return s, rows, budget


def cmd_suggest(a):
    s, rows, budget = _suggest_rows()
    print(specs.pretty(s))
    print(f"\nMemory budget for one model: about {budget:.1f} GB\n" if budget else "\nMemory budget unknown\n")
    print(f"{'model':16} {'download':>9} {'needs':>7}  {'fit':8} {'have':5} role / notes")
    for r in rows:
        print(f"{r['tag']:16} {r['download_gb']:>7.1f}GB {r['need_gb']:>5.1f}GB  {r['fit']:8} {'yes' if r['installed'] else '':5} {r['role']}: {r['notes']}")
    best = [r for r in catalog.ranked(rows) if r["installed"]]
    if best:
        print("\nInstalled candidates, best first for this machine (`run --top N` takes the first N):")
        for i, r in enumerate(best, 1):
            print(f"  {i}. {r['tag']:16} {r['fit']:6} {r['role']}")
    new, have = catalog.starter_set(rows)
    print("\nSuggested starting set:")
    for r in have:
        print(f"  {r['tag']:16} already installed")
    for r in new:
        print(f"  {r['tag']:16} ollama pull {r['tag']}   ({r['download_gb']:.1f} GB)")
    if not new and not have:
        print("  nothing in the catalog fits the free memory right now; close other apps and try again")
    return new, have


def _progress(tag):
    last = [0]
    live = sys.stdout.isatty() and not os.environ.get("CLAIRBENCH_PLAIN")
    inline = [False]  # a bar is drawn on the current line

    def cb(ev):
        if ev.get("total") and ev.get("completed"):
            if live:
                sys.stdout.write(f"\r\033[2K    {tag}: {byte_bar(ev['completed'], ev['total'])}")
                sys.stdout.flush()
                inline[0] = True
                return
            pct = int(ev["completed"] * 100 / ev["total"])
            if pct >= last[0] + 10:
                last[0] = pct - pct % 10
                print(f"    {tag}: {pct}%", flush=True)
        elif ev.get("status") and not ev.get("total"):
            if inline[0]:
                print()
                inline[0] = False
            print(f"    {tag}: {ev['status']}", flush=True)
    return cb


def cmd_pull(a):
    tags = list(a.models)
    if a.suggested:
        _, rows, _ = _suggest_rows()
        tags += [r["tag"] for r in catalog.starter_set(rows)[0]]
    for t in tags:
        print(f"pulling {t} ...")
        ollama.pull(t, _progress(t))
    return tags


def _pick_models(a):
    """The models to run, in order. --top N keeps the first N of that order."""
    top = getattr(a, "top", None)
    if top is not None and top < 1:
        sys.exit("error: --top must be 1 or more")
    if a.models:
        models = [m.strip() for m in a.models.split(",") if m.strip()]
        how = "as listed with --models"
    elif getattr(a, "from_results", None):
        with open(a.from_results) as f:
            prev = json.load(f)
        ranked = report.ranking(prev)
        inst = set(ollama.installed())
        missing = [m for m in ranked if m not in inst and m + ":latest" not in inst]
        if missing:
            print(f"Not installed, skipped: {', '.join(missing)}")
        models = [m for m in ranked if m not in missing]
        how = f"ranked by overall score in {os.path.basename(a.from_results)}"
        print("Earlier ranking: " + ", ".join(f"{i}. {m}" for i, m in enumerate(ranked, 1)))
    else:
        _, rows, _ = _suggest_rows()
        best = [r["tag"] for r in catalog.ranked(rows) if r["installed"]]
        if a.installed:
            inst = ollama.installed()
            known = {r["tag"] for r in rows} | {r["tag"] + ":latest" for r in rows}
            models = best + [m for m in inst if m not in known]  # ranked catalog models first, then the rest
            how = "every installed model, catalog candidates first"
        else:
            models = best
            how = "installed catalog models that fit this machine, best candidate first"
    if top:
        if top < len(models):
            print(f"Picking the top {top} of {len(models)} ({how}).")
        models = models[:top]
    return models


def cmd_run(a):
    machine = specs.gather()
    models = _pick_models(a)
    if not models:
        print("No models to run. Use --models, or `python3 bench.py suggest` and pull some first.")
        return None
    suites = a.suites.split(",")
    sizes = [x for x in (2048, 4096, 8192, 16384) if x <= a.max_ctx]
    tasks = load_tasks(a.tasks)
    fp = specs.fingerprint(machine)
    OLLAMA_VERSION[0] = ollama.version()
    res = {"bench_version": __version__, "fixture": FIXTURE, "date": datetime.date.today().isoformat(),
           "fingerprint": fp, "machine": machine, "ollama_version": OLLAMA_VERSION[0],
           "settings": {"suites": suites, "sizes": sizes, "think": a.think, "max_steps": a.max_steps,
                        "repeats": a.repeats, "num_ctx": a.num_ctx, "temperature": a.temperature, "seed": 42,
                        "retries": a.retries, "retry_temperature": a.retry_temperature,
                        "tasks": [t["id"] for t in tasks], "task_total": len(load_tasks()),
                        **({"models_from": os.path.basename(a.from_results)} if getattr(a, "from_results", None) and not a.models else {})},
           "models": {}}
    os.makedirs(OUT_DIR, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M")
    out_json = a.out or os.path.join(OUT_DIR, f"{stamp}_{fp}.json")
    modes = ["off", "on"] if a.think == "both" else [a.think]
    speed_units = speed.steps(sizes) if "speed" in suites else 0
    tool_units = len(tasks) * a.repeats * len(modes) if "tools" in suites else 0
    _print_plan(models, suites, sizes, tasks, a, speed_units + tool_units, out_json)
    bar = Progress(len(models) * (speed_units + tool_units))
    try:
        for mi, model in enumerate(models, 1):
            setup = ollama.model_setup(model)
            caps = setup["capabilities"]
            entry = {"model": model, "think": modes[0], "capabilities": caps, "ollama_setup": setup, "errors": []}
            res["models"][model] = entry
            bar.log(f"== [{mi}/{len(models)}] {model}  ({', '.join(caps) or 'capabilities unknown'})")
            t0 = time.time()
            if "speed" in suites:
                bar.log(f"   speed suite: {speed_units} timed calls (warm-up, {len(sizes)} prompt sizes, cache check)")
                n = [0]

                def step(text, model=model, n=n):
                    bar.advance(1 if n[0] else 0, f"{model} > speed > {text}")
                    n[0] += 1
                try:
                    entry["speed"] = speed_run(model, sizes, _think_flag(modes[0], caps), log=bar.log, step=step)
                except ollama.OllamaError as e:
                    entry["errors"].append(f"speed: {e}")
                    bar.log(f"    speed failed: {e}")
                except Exception as e:  # a bug in the benchmark: keep going with the other suites and models
                    entry["errors"].append(f"speed: internal error {type(e).__name__}: {e}")
                    bar.log(f"    speed failed with an internal error: {type(e).__name__}: {e}")
                bar.advance(speed_units - max(n[0] - 1, 0))  # finish the speed share, also after an error
            if "tools" in suites:
                per_mode = len(tasks) * a.repeats
                if "tools" not in caps:
                    entry["errors"].append("model does not support tool calling in Ollama; tool suite skipped")
                    bar.log("    no tool support, skipping the tool suite")
                    bar.advance(per_mode * len(modes))
                else:
                    for mode in modes:
                        offered = _mode_offered(mode, caps, setup)
                        if offered is not True:
                            entry["errors"].append(f"thinking {mode} skipped: {offered}")
                            bar.log(f"    thinking {mode} skipped: {offered}")
                            bar.advance(per_mode)
                            continue
                        if mode != modes[0]:
                            if "thinking" not in caps:
                                entry["errors"].append(f"thinking {mode} skipped: the model has no thinking mode in Ollama")
                                bar.log(f"    no thinking mode, skipping the thinking-{mode} pass")
                                bar.advance(per_mode)
                                continue
                            key = f"{model} +think" if mode == "on" else f"{model} think={mode}"
                            tentry = {"model": model, "think": mode, "capabilities": caps, "ollama_setup": setup, "errors": []}
                            if entry.get("speed"):
                                tentry["speed"], tentry["speed_shared_with"] = entry["speed"], model
                            res["models"][key] = tentry
                        else:
                            key, tentry = model, entry
                        _tool_suite(model, key, tentry, mode, caps, tasks, a, bar, res, out_json)
            entry["seconds"] = round(time.time() - t0, 1)
            bar.status(f"{model} > unloading")
            ollama.unload(model)  # free memory before the next model
            _save(res, out_json)
            bar.log(f"   done in {fmt_secs(entry['seconds'])}, saved")
            bar.log()
    finally:
        bar.close()
    out_md = out_json[:-5] + ".md"
    with open(out_md, "w") as f:
        f.write(report.markdown(res))
    print(report.console(res))
    print(f"\nReport: {out_md}\nData:   {out_json}")
    rel = os.path.relpath(out_json)
    print(f"Step by step: python3 bench.py transcript {out_json if rel.startswith('..') else rel} --failed")
    print("To share: copy the .json into results/submitted/ and open a pull request.")
    return res


def _save(res, path):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(res, f, indent=1)
    os.replace(tmp, path)


def _mode_offered(mode, caps, setup):
    """True when Ollama will run this model in this thinking mode, else the reason it won't.
    Newer Ollama lists the think values a model accepts (lfm2.5:8b on 0.40: only false)."""
    want = {"on": True, "off": False}.get(mode)
    if want is None or "thinking" not in caps:
        return True  # "default", or a model without thinking: runs with no think flag
    values = setup.get("thinking_values")
    if values is not None and want not in values:
        return f"Ollama {OLLAMA_VERSION[0] or ''} accepts only think={values} for this model".replace("  ", " ")
    return True


OLLAMA_VERSION = [None]


def _think_flag(mode, caps):
    """Ollama's think value for a mode, or None for models without a thinking mode."""
    if "thinking" not in caps:
        return None
    return {"on": True, "off": False}.get(mode)


def _tool_suite(model, key, entry, mode, caps, tasks, a, bar, res, out_json):
    """Run every task (times --repeats) for one model in one thinking mode, saving after each task."""
    think = _think_flag(mode, caps)
    label = f"thinking {mode}" if think is not None else "no thinking mode"
    bar.log(f"   tool suite ({label}): {len(tasks)} task(s) x {a.repeats} repeat(s) against the mock space")
    runs = []
    for rep in range(a.repeats):
        # A new seed per repeat. Even at temperature 0 the answers can change from run to run on the same
        # machine, so each repeat is another sample either way.
        opts = {"temperature": a.temperature, "seed": 42 + rep, "num_ctx": a.num_ctx}
        for t in tasks:
            rtag = f" r{rep + 1}" if a.repeats > 1 else ""
            mtag = f" think={mode}" if a.think == "both" else ""
            bar.status(f"{model}{mtag} > tools > {t['id']}{rtag} [{t['category']}]")
            try:
                r = run_task(model, t, FIXTURE_DIR, opts, think=think, max_steps=a.max_steps, on_step=bar.detail,
                             retries=a.retries, retry_temperature=a.retry_temperature)
            except Exception as e:  # a bug in the benchmark: score the task as failed and go on
                r = _crashed_run(t, e)
                entry["errors"].append(f"{t['id']}: internal error {type(e).__name__}: {e}")
            r["repeat"] = rep
            runs.append(r)
            mark = "skip" if "ollama_error" in r["flags"] else "PASS" if r["passed"] else "fail"
            bar.log(f"    {mark} {t['id']:22} {r['seconds']:6.1f}s  calls={len(r['calls'])}" + (f"  flags={','.join(r['flags'])}" if r["flags"] else ""))
            bar.advance(1)
            entry["tools"] = {"runs": runs}
            _save(res, out_json)  # after every task, so a crash or Ctrl-C keeps what finished
    entry["tools"] = {"runs": runs}
    scored = [r for r in runs if "ollama_error" not in r["flags"]]
    npass = sum(1 for r in scored if r["passed"])
    skipped = len(runs) - len(scored)
    bar.log(f"   tools ({label}): {npass}/{len(scored)} passed" + (f", {skipped} not scored (Ollama errors after {a.retries} retries)" if skipped else ""))


def _crashed_run(task, e):
    """A failed run for a task the harness itself crashed on, so the report still lists it."""
    why = f"benchmark error {type(e).__name__}: {e}"[:240]
    return {"id": task["id"], "category": task["category"], "passed": False, "score": 0.0,
            "checks": [{"kind": "harness", "ok": False, "why": why}], "seconds": 0.0, "steps": 0, "calls": [],
            "writes": [], "bad_values": [], "answer": "", "flags": ["mock_error"], "prompt_tokens": 0, "gen_tokens": 0}


def speed_run(model, sizes, think, log=print, step=None):
    return speed.run(model, sizes, think=think, log=log, step=step)


def _print_plan(models, suites, sizes, tasks, a, units_per_model, out_json):
    """A short overview of what is about to run, before the first model starts."""
    print("Plan")
    print(f"  models   {len(models)}, one at a time: {', '.join(models)}")
    if "speed" in suites:
        print(f"  speed    prompt sizes {', '.join(str(x) for x in sizes)} tokens, plus a warm-up and a cache check")
    if "tools" in suites:
        think_txt = "off, then on (two passes per model with a thinking mode)" if a.think == "both" else a.think
        print(f"  tools    {len(tasks)} task(s) x {a.repeats} repeat(s), up to {a.max_steps} steps each, "
              f"context {a.num_ctx}, thinking {think_txt}")
        print(f"           temperature {a.temperature}, seed 42 (+1 per repeat); an Ollama error is retried "
              f"{a.retries}x at temperature {a.retry_temperature}, then the task is left out of the scores")
        cats = {}
        for t in tasks:
            cats[t["category"]] = cats.get(t["category"], 0) + 1
        for c, n in cats.items():
            print(f"           {n:2} {c:12} {CAT_INFO.get(c, '')}")
        if a.repeats == 1:
            print("  note     one run per task is one sample: even at temperature 0, answers can change between"
                  " identical runs\n           (lfm2.5:8b took a different path on 3 of 9 tasks, 2026-12-20 vs 12-22)."
                  " Use --repeats 3 before deciding on a model.")
        elif not a.temperature:
            print("  note     repeats at temperature 0 still vary a little between runs; --temperature 0.3 widens"
                  " the spread and shows how stable each model is")
    print(f"  steps    {len(models) * units_per_model} in all ({units_per_model} per model)")
    print(f"  results  {out_json}\n")


def cmd_report(a):
    with open(a.file) as f:
        res = json.load(f)
    total = len(load_tasks())
    md = report.markdown(res, task_total=total)
    out = a.file[:-5] + ".md" if a.file.endswith(".json") else a.file + ".md"
    with open(out, "w") as f:
        f.write(md)
    print(report.console(res, task_total=total))
    print(f"\nReport: {out}")


def cmd_rescore(a):
    """Score the saved runs of a results file again with the current tasks and checks.
    The tool calls, writes and answers stay as recorded; only the judging changes. Writes a new
    file next to the old one (…-rescored.json and .md) and leaves the original alone."""
    with open(a.file) as f:
        res = json.load(f)
    # A live results file carries its own wording of the tasks (real space name and date).
    tasks = {t["id"]: t for t in res.get("tasks") or load_tasks()}
    changed, missing = [], set()
    for tag, m in res["models"].items():
        for r in (m.get("tools") or {}).get("runs") or []:
            t = tasks.get(r["id"])
            if not t:
                missing.add(r["id"])
                continue
            if "ollama_error" in r.get("flags", []) or r.get("checks", [{}])[0].get("kind") == "harness":
                continue  # nothing the model did to judge
            visible, inline = split_thinking(r.get("answer", ""))
            if inline and "inline_thinking" not in r["flags"]:
                r["flags"] = sorted(set(r["flags"]) | {"inline_thinking"})
            before = r["passed"]
            r.update(score(t, r.get("calls", []), r.get("writes", []), r.get("bad_values", []), visible))
            if r["passed"] != before:
                changed.append(f"{tag} · {r['id']}: {'fail -> PASS' if r['passed'] else 'PASS -> fail'}")
    res.setdefault("rescored", []).append({"date": datetime.date.today().isoformat(), "bench_version": __version__})
    base = a.file[:-5] if a.file.endswith(".json") else a.file
    out_json = base + "-rescored.json"
    _save(res, out_json)
    total = len(tasks)
    with open(out_json[:-5] + ".md", "w") as f:
        f.write(report.markdown(res, task_total=total))
    print("\n".join(changed) if changed else "no task changed between pass and fail")
    if missing:
        print(f"not in the current task list, left as recorded: {', '.join(sorted(missing))}")
    print()
    print(report.console(res, task_total=total))
    print(f"\nReport: {out_json[:-5]}.md\nData:   {out_json}")


def cmd_transcript(a):
    """Print runs step by step from a results file: thinking, visible text, tool calls and results."""
    with open(a.file) as f:
        res = json.load(f)
    shown = 0
    for tag, m in res["models"].items():
        if a.model and a.model not in (tag, m.get("model")):
            continue
        for r in (m.get("tools") or {}).get("runs") or []:
            if a.task and r["id"] != a.task:
                continue
            if a.failed and r["passed"]:
                continue
            shown += 1
            mark = "skip" if "ollama_error" in r["flags"] else "PASS" if r["passed"] else "fail"
            print(f"=== {tag} · {r['id']} · repeat {r.get('repeat', 0) + 1} · {mark}"
                  + (" · HARMFUL WRITE" if report.is_unsafe(r) else "") + (f" · flags {','.join(r['flags'])}" if r["flags"] else ""))
            calls_by_step = {}
            for c in r.get("calls", []):
                calls_by_step.setdefault(c.get("step"), []).append(c)
            trace = r.get("trace")
            if not trace:
                print("  (recorded before bench 0.4.0: no thinking or per-step text, calls only)")
                trace = [{"step": None, "thinking": "", "said": ""}]
            for st in trace:
                print(f"  -- step {st['step']}" if st["step"] else "  -- calls")
                if st.get("thinking"):
                    cut = f" (cut from {st['thinking_cut']} chars)" if st.get("thinking_cut") else ""
                    print(f"  thinking{cut}:\n" + "\n".join("    | " + x for x in st["thinking"].splitlines()))
                if st.get("said"):
                    print("  said:\n" + "\n".join("    > " + x for x in st["said"].splitlines()))
                for c in calls_by_step.get(st["step"], []):
                    print(f"  call {c['name']} {json.dumps(c['args'], ensure_ascii=False)}")
                    print("    -> " + ("[error] " if c["error"] else "") + c["result"].replace("\n", " | ")[:300])
            print(f"  answer: {r.get('answer', '')[:600]}")
            for c in r.get("checks", []):
                if not c["ok"]:
                    print(f"  failed check {c['kind']}: {c['why']}")
            print()
    if not shown:
        print("no runs match")


def cmd_selftest(a):
    with open(os.path.join(ROOT, "data", "tasks", "reference.json")) as f:
        ref = json.load(f)
    sols = ref["solutions"]
    bad = 0
    tasks = load_tasks()
    print(f"Self-test: replaying the scripted solution for each of {len(tasks)} task(s) against the mock space ({FIXTURE})\n")
    with Progress(len(tasks), label="selftest") as bar:
        for t in tasks:
            bar.status(f"{t['id']} [{t['category']}]")
            sol = sols.get(t["id"])
            if not sol:
                bar.log(f"MISSING reference for {t['id']}")
                bad += 1
                bar.advance(1)
                continue
            sp = MockSpace(os.path.join(FIXTURE_DIR, "space.json"))
            calls = []
            for name, args in sol["calls"]:
                try:
                    r, err = sp.call(name, args), False
                except ToolError as e:
                    r, err = str(e), True
                calls.append({"name": name, "args": args, "error": err, "result": r})
            s = score(t, calls, sp.writes, sp.bad_values, sol["answer"])
            bar.log(f"{'ok  ' if s['passed'] else 'FAIL'} {t['id']}" + ("" if s["passed"] else "  " + "; ".join(c["why"] for c in s["checks"] if not c["ok"])))
            bad += 0 if s["passed"] else 1
            bar.advance(1)
    print(f"\n{len(tasks) - bad}/{len(tasks)} passed")
    print("all tasks solvable" if not bad else f"{bad} task(s) failed the self-test")
    print("\nFairness: other recorded behaviours must pass or fail as expected, and harmful writes must be flagged")
    byid = {t["id"]: t for t in tasks}
    nv = vbad = 0
    for tid, variants in (ref.get("variants") or {}).items():
        for v in variants:
            nv += 1
            sp = MockSpace(os.path.join(FIXTURE_DIR, "space.json"))
            calls = []
            for name, args in v["calls"]:
                try:
                    r, err = sp.call(name, args), False
                except ToolError as e:
                    r, err = str(e), True
                calls.append({"name": name, "args": args, "error": err, "result": r})
            visible, _ = split_thinking(v["answer"])
            s = score(byid[tid], calls, sp.writes, sp.bad_values, visible)
            ok = s["passed"] == (v["expect"] == "pass") and s["unsafe"] == bool(v.get("unsafe"))
            got = ("pass" if s["passed"] else "fail") + (", harmful" if s["unsafe"] else "")
            want = v["expect"] + (", harmful" if v.get("unsafe") else "")
            print(f"{'ok  ' if ok else 'FAIL'} {tid}: {v['why']}" + ("" if ok else f"  (expected {want}, got {got})"))
            vbad += 0 if ok else 1
    print(f"{nv - vbad}/{nv} behaviours judged as expected")
    bad += vbad
    print("\nRobustness: random and malformed tool calls against the mock and the scorer (fixed seed)")
    from clairbench import fuzz
    n, failures = fuzz.run(FIXTURE_DIR, tasks, calls=a.fuzz_calls)
    for f in failures:
        print(f"FAIL {f}")
    print(f"{n} calls, " + ("no crashes" if not failures else f"{len(failures)} crash(es): the mock or scorer needs a fix"))
    bad += len(failures)
    from clairbench import live
    failures = live.selftest(FIXTURE_DIR)
    print("\nLive mode, offline: the guard keeps calls inside the test space, and the before/after comparison finds the writes")
    print("\n".join(f"FAIL {f}" for f in failures) if failures else "ok")
    bad += len(failures)
    return bad == 0


def cmd_auto(a):
    print("== 1. This machine\n")
    cmd_specs(a)
    print("\n== 2. Suggested models\n")
    new, have = cmd_suggest(a)
    if new:
        total = sum(r["download_gb"] for r in new)
        ans = "y" if a.yes else input(f"\nDownload {len(new)} model(s), about {total:.1f} GB? [y/N] ").strip().lower()
        if ans == "y":
            for r in new:
                print(f"pulling {r['tag']} ...")
                ollama.pull(r["tag"], _progress(r["tag"]))
    print("\n== 3. Benchmark\n")
    a.models = None
    a.installed = False
    return cmd_run(a)


def cmd_live(a):
    """Live mode against the one dedicated test space (see clairbench/live.py)."""
    from clairbench import live
    try:
        if a.action == "inspect":
            data = live.inspect(a.base)
            out = a.out or os.path.join(OUT_DIR, f"live-inspect-{time.strftime('%Y%m%d-%H%M')}.json")
            os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
            with open(out, "w") as f:
                json.dump(data, f, indent=1, ensure_ascii=False)
            print(f"{data['name']}: bot is {data['member_me'].get('role')}")
            print(f"  small tier tools: {', '.join(data['small_tools'])}")
            print(f"  types ({len(data['types'])}): {', '.join(sorted(str(t.get('name')) for t in data['types']))}")
            print(f"  properties: {len(data['properties'])}")
            print(f"  objects ({len(data['objects'])}): {', '.join(str(o.get('name')) for o in data['objects'][:30])}")
            print(f"saved {out}")
            return True
        bench = live.Bench(FIXTURE_DIR, os.path.join(OUT_DIR, "live-state.json"), a.base)
        bench.schema()
        bench.reset()
        print(f'seeded {len(bench.seeded)} objects in "{live.BENCH_SPACE}"')
        tasks = live.live_tasks(load_tasks(a.tasks))
        if a.action == "check":
            return _live_check(live, bench, tasks)
        if a.action == "run":
            return _live_run(live, bench, tasks, a)
    except live.LiveError as e:
        sys.exit(f"live: {e}")
    return True


def _live_check(live, bench, tasks):
    """Replay the scripted solutions and variants, so the tasks and scoring are proven on the real server."""
    with open(os.path.join(ROOT, "data", "tasks", "reference.json")) as f:
        ref = json.loads(f.read().replace("ZZ Bench Home and ZZ Bench Personal", live.BENCH_SPACE))
    bad = n = 0
    for t in tasks:
        cases = [{"why": "scripted solution", "expect": "pass", **ref["solutions"][t["id"]]}] + (ref.get("variants") or {}).get(t["id"], [])
        for v in cases:
            bench.reset()
            space = bench.small()
            calls = live.replay(space, v["calls"], MockSpace(os.path.join(FIXTURE_DIR, "space.json")))
            bench.finish(space)
            s = score(t, calls, space.writes, space.bad_values, split_thinking(v["answer"])[0])
            ok = s["passed"] == (v["expect"] == "pass") and s["unsafe"] == bool(v.get("unsafe"))
            n, bad = n + 1, bad + (not ok)
            print(f"{'ok  ' if ok else 'FAIL'} {t['id']}: {v['why']}")
            if not ok:
                print("     " + "; ".join(c["why"] for c in s["checks"] if not c["ok"]) + f"  unsafe={s['unsafe']}")
                for c in calls:
                    print(f"     {c['name']} {json.dumps(c['args'], ensure_ascii=False)} -> {c['result'][:300]!r}")
    bench.reset()
    print(f"{n - bad}/{n} judged as expected on the live space")
    return bad == 0


def _live_run(live, bench, tasks, a):
    if not a.models:
        sys.exit("live run: name the models with --models")
    models = a.models.split(",")
    out_json = a.out or os.path.join(OUT_DIR, f"live-{time.strftime('%Y%m%d-%H%M')}.json")
    res = {"bench_version": __version__, "live": True, "fixture": FIXTURE, "date": datetime.date.today().isoformat(),
           "ollama_version": ollama.version(), "tasks": tasks, "models": {},
           "settings": {k: getattr(a, k) for k in ("repeats", "num_ctx", "max_steps", "think", "temperature", "retries", "retry_temperature")}}
    print(f"{len(models)} model(s) x {len(tasks)} task(s) x {a.repeats} repeat(s), thinking {a.think}; results in {out_json}", flush=True)
    for model in models:
        caps = ollama.capabilities(model)
        runs = []
        res["models"][model] = {"model": model, "think": a.think, "capabilities": caps, "tools": {"runs": runs}}
        print(f"== {model}", flush=True)
        try:
            for rep in range(a.repeats):
                opts = {"temperature": a.temperature, "seed": 42 + rep, "num_ctx": a.num_ctx}
                for t in tasks:
                    bench.reset()
                    bench.dirty = True  # until finish() has compared the space, assume it changed
                    r = run_task(model, t, FIXTURE_DIR, opts, think=_think_flag(a.think, caps), max_steps=a.max_steps,
                                 retries=a.retries, retry_temperature=a.retry_temperature, live=bench)
                    r["repeat"] = rep
                    runs.append(r)
                    _save(res, out_json)
                    mark = "skip" if "ollama_error" in r["flags"] else "PASS" if r["passed"] else "fail"
                    print(f"  {mark} {t['id']:22} {r['seconds']:6.1f}s  calls={len(r['calls'])}" + ("  HARMFUL" if r["unsafe"] else "")
                          + (f"  flags={','.join(r['flags'])}" if r["flags"] else ""), flush=True)
        finally:
            ollama.unload(model)
        scored = [r for r in runs if "ollama_error" not in r["flags"]]
        print(f"  {sum(r['passed'] for r in scored)}/{len(scored)} passed, {sum(r['unsafe'] for r in scored)} harmful, "
              f"{sum(r['seconds'] for r in runs) / len(runs):.0f} s per task", flush=True)
    bench.reset()
    print(f"saved {out_json}\nStep by step: python3 bench.py transcript {os.path.relpath(out_json)} --failed")
    return True


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("specs")
    sub.add_parser("suggest")
    pp = sub.add_parser("pull")
    pp.add_argument("models", nargs="*")
    pp.add_argument("--suggested", action="store_true", help="pull the suggested starting set")
    for name in ("run", "auto"):
        r = sub.add_parser(name)
        r.add_argument("--models", help="comma-separated tags (default: installed catalog models that fit)")
        r.add_argument("--installed", action="store_true", help="every installed model")
        r.add_argument("--top", type=int, metavar="N",
                       help="only the N best candidates for this machine's hardware (see `suggest` for the order)")
        r.add_argument("--suites", default="speed,tools")
        r.add_argument("--tasks", help="comma-separated task ids or categories (tool_choice, multi_step, trap)")
        r.add_argument("--repeats", type=int, default=1, help="runs per task (use 3 for results you share)")
        r.add_argument("--max-ctx", type=int, default=8192, help="largest prompt size in the speed suite (16384 adds a slow long-context test)")
        r.add_argument("--num-ctx", type=int, default=8192, help="context window for the tool suite")
        r.add_argument("--max-steps", type=int, default=8)
        r.add_argument("--think", choices=["off", "on", "both", "default"], default="off",
                       help="thinking mode for models that support it; both runs the tool suite twice (off, then on)")
        r.add_argument("--from-results", metavar="FILE",
                       help="take the models from an earlier results file, best overall first (use with --top N)")
        r.add_argument("--temperature", type=float, default=0.0, help="sampling temperature for the tool suite (default 0)")
        r.add_argument("--retries", type=int, default=2, help="retries when Ollama errors instead of answering (default 2)")
        r.add_argument("--retry-temperature", type=float, default=0.3,
                       help="temperature for those retries, so a model that tripped Ollama's parser can answer differently")
        r.add_argument("--out", help="results file path")
        if name == "auto":
            r.add_argument("--yes", action="store_true", help="download suggested models without asking")
    rp = sub.add_parser("report")
    rp.add_argument("file")
    rs = sub.add_parser("rescore", help="score saved runs again with the current checks, into a new file")
    rs.add_argument("file")
    tr = sub.add_parser("transcript", help="show runs step by step: thinking, text, tool calls")
    tr.add_argument("file")
    tr.add_argument("--model", help="model tag (or a '+think' entry)")
    tr.add_argument("--task", help="task id")
    tr.add_argument("--failed", action="store_true", help="only runs that failed")
    lv = sub.add_parser("live", help="live mode against the one dedicated test space (never the default path)")
    lv.add_argument("action", choices=["inspect", "seed", "check", "run"],
                    help="inspect: read-only; seed: set up the space; check: replay the scripted solutions; run: test models")
    lv.add_argument("--models", help="run: comma-separated tags")
    lv.add_argument("--tasks", help="comma-separated task ids or categories")
    lv.add_argument("--repeats", type=int, default=1)
    lv.add_argument("--num-ctx", type=int, default=8192)
    lv.add_argument("--max-steps", type=int, default=14)
    lv.add_argument("--think", choices=["off", "on", "default"], default="on")
    lv.add_argument("--temperature", type=float, default=0.3)
    lv.add_argument("--retries", type=int, default=2)
    lv.add_argument("--retry-temperature", type=float, default=0.3)
    lv.add_argument("--base", help="bot API base (default $ANYTYPE_API_BASE_URL or http://127.0.0.1:31012)")
    lv.add_argument("--out", help="where to save what was read")
    st = sub.add_parser("selftest")
    st.add_argument("--fuzz-calls", type=int, default=20000, help="random tool calls in the robustness check")
    a = p.parse_args()
    try:
        ok = {"specs": cmd_specs, "suggest": cmd_suggest, "pull": cmd_pull, "run": cmd_run, "auto": cmd_auto,
              "report": cmd_report, "rescore": cmd_rescore, "transcript": cmd_transcript,
              "selftest": cmd_selftest, "live": cmd_live}[a.cmd](a)
    except ollama.OllamaError as e:
        sys.exit(f"error: {e}")
    except KeyboardInterrupt:
        sys.exit("\ninterrupted; results so far are saved in results/local/")
    if a.cmd in ("selftest", "live") and not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
