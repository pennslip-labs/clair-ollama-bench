#!/usr/bin/env python3
"""clair-ollama-bench: which local models work best for the Anytype agent on this machine?

  python3 bench.py auto                 specs -> suggest -> (pull, after asking) -> run -> report
  python3 bench.py specs                show this machine's specs
  python3 bench.py suggest              which catalog models fit, and the pull commands
  python3 bench.py pull MODEL [...]     download models through Ollama (or --suggested)
  python3 bench.py run [options]        run the suites, one model at a time
  python3 bench.py report FILE.json     rebuild the Markdown report from a results file
  python3 bench.py selftest             replay scripted answers against the mock (no Ollama needed)

Standard library only. Talks to Ollama at $OLLAMA_HOST (default http://127.0.0.1:11434).
Nothing here touches a real Anytype space: tool calls go to a fake space in data/fixtures.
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
from clairbench.agent import run_task  # noqa: E402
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
    res = {"bench_version": __version__, "fixture": FIXTURE, "date": datetime.date.today().isoformat(),
           "fingerprint": fp, "machine": machine, "ollama_version": ollama.version(),
           "settings": {"suites": suites, "sizes": sizes, "think": a.think, "max_steps": a.max_steps,
                        "repeats": a.repeats, "num_ctx": a.num_ctx, "tasks": [t["id"] for t in tasks]},
           "models": {}}
    os.makedirs(OUT_DIR, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M")
    out_json = a.out or os.path.join(OUT_DIR, f"{stamp}_{fp}.json")
    think = True if a.think == "on" else False if a.think == "off" else None
    speed_units = speed.steps(sizes) if "speed" in suites else 0
    tool_units = len(tasks) * a.repeats if "tools" in suites else 0
    _print_plan(models, suites, sizes, tasks, a, speed_units + tool_units, out_json)
    bar = Progress(len(models) * (speed_units + tool_units))
    try:
        for mi, model in enumerate(models, 1):
            caps = ollama.capabilities(model)
            entry = {"capabilities": caps, "errors": []}
            res["models"][model] = entry
            bar.log(f"== [{mi}/{len(models)}] {model}  ({', '.join(caps) or 'capabilities unknown'})")
            mthink = think if "thinking" in caps else None
            t0 = time.time()
            if "speed" in suites:
                bar.log(f"   speed suite: {speed_units} timed calls (warm-up, {len(sizes)} prompt sizes, cache check)")
                n = [0]

                def step(text, model=model, n=n):
                    bar.advance(1 if n[0] else 0, f"{model} > speed > {text}")
                    n[0] += 1
                try:
                    entry["speed"] = speed_run(model, sizes, mthink, log=bar.log, step=step)
                except ollama.OllamaError as e:
                    entry["errors"].append(f"speed: {e}")
                    bar.log(f"    speed failed: {e}")
                except Exception as e:  # a bug in the benchmark: keep going with the other suites and models
                    entry["errors"].append(f"speed: internal error {type(e).__name__}: {e}")
                    bar.log(f"    speed failed with an internal error: {type(e).__name__}: {e}")
                bar.advance(speed_units - max(n[0] - 1, 0))  # finish the speed share, also after an error
            if "tools" in suites:
                if "tools" not in caps:
                    entry["errors"].append("model does not support tool calling in Ollama; tool suite skipped")
                    bar.log("    no tool support, skipping the tool suite")
                    bar.advance(tool_units)
                else:
                    bar.log(f"   tool suite: {len(tasks)} task(s) x {a.repeats} repeat(s) against the mock space")
                    runs = []
                    opts = {"temperature": 0, "seed": 42, "num_ctx": a.num_ctx}
                    for rep in range(a.repeats):
                        for t in tasks:
                            rtag = f" r{rep + 1}" if a.repeats > 1 else ""
                            bar.status(f"{model} > tools > {t['id']}{rtag} [{t['category']}]")
                            try:
                                r = run_task(model, t, FIXTURE_DIR, opts, think=mthink, max_steps=a.max_steps, on_step=bar.detail)
                            except Exception as e:  # a bug in the benchmark: score the task as failed and go on
                                r = _crashed_run(t, e)
                                entry["errors"].append(f"{t['id']}: internal error {type(e).__name__}: {e}")
                            r["repeat"] = rep
                            runs.append(r)
                            mark = "PASS" if r["passed"] else "fail"
                            bar.log(f"    {mark} {t['id']:22} {r['seconds']:6.1f}s  calls={len(r['calls'])}" + (f"  flags={','.join(r['flags'])}" if r["flags"] else ""))
                            bar.advance(1)
                            entry["tools"] = {"runs": runs}
                            _save(res, out_json)  # after every task, so a crash or Ctrl-C keeps what finished
                    entry["tools"] = {"runs": runs}
                    npass = sum(1 for r in runs if r["passed"])
                    bar.log(f"   tools: {npass}/{len(runs)} passed")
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
    print("To share: copy the .json into results/submitted/ and open a pull request.")
    return res


def _save(res, path):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(res, f, indent=1)
    os.replace(tmp, path)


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
        print(f"  tools    {len(tasks)} task(s) x {a.repeats} repeat(s), up to {a.max_steps} steps each, "
              f"context {a.num_ctx}, thinking {a.think}")
        cats = {}
        for t in tasks:
            cats[t["category"]] = cats.get(t["category"], 0) + 1
        for c, n in cats.items():
            print(f"           {n:2} {c:12} {CAT_INFO.get(c, '')}")
    print(f"  steps    {len(models) * units_per_model} in all ({units_per_model} per model)")
    print(f"  results  {out_json}\n")


def cmd_report(a):
    with open(a.file) as f:
        res = json.load(f)
    md = report.markdown(res)
    out = a.file[:-5] + ".md" if a.file.endswith(".json") else a.file + ".md"
    with open(out, "w") as f:
        f.write(md)
    print(report.console(res))
    print(f"\nReport: {out}")


def cmd_selftest(a):
    with open(os.path.join(ROOT, "data", "tasks", "reference.json")) as f:
        sols = json.load(f)["solutions"]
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
    print("\nRobustness: random and malformed tool calls against the mock and the scorer (fixed seed)")
    from clairbench import fuzz
    n, failures = fuzz.run(FIXTURE_DIR, tasks, calls=a.fuzz_calls)
    for f in failures:
        print(f"FAIL {f}")
    print(f"{n} calls, " + ("no crashes" if not failures else f"{len(failures)} crash(es): the mock or scorer needs a fix"))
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
        r.add_argument("--think", choices=["off", "on", "default"], default="off", help="thinking mode for models that support it")
        r.add_argument("--out", help="results file path")
        if name == "auto":
            r.add_argument("--yes", action="store_true", help="download suggested models without asking")
    rp = sub.add_parser("report")
    rp.add_argument("file")
    st = sub.add_parser("selftest")
    st.add_argument("--fuzz-calls", type=int, default=20000, help="random tool calls in the robustness check")
    a = p.parse_args()
    try:
        ok = {"specs": cmd_specs, "suggest": cmd_suggest, "pull": cmd_pull, "run": cmd_run, "auto": cmd_auto,
              "report": cmd_report, "selftest": cmd_selftest}[a.cmd](a)
    except ollama.OllamaError as e:
        sys.exit(f"error: {e}")
    except KeyboardInterrupt:
        sys.exit("\ninterrupted; results so far are saved in results/local/")
    if a.cmd == "selftest" and not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
