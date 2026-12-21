"""Turn a results file into per-model scores, strengths and weaknesses, and a Markdown report."""
from collections import defaultdict

CATS = [("tool_choice", "Tool choice"), ("multi_step", "Multi-step"), ("trap", "Traps")]


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def summarize_model(m):
    s = {"cats": {}, "pass": {}, "avg_s": None, "flags": defaultdict(int), "fails": defaultdict(list)}
    runs = (m.get("tools") or {}).get("runs") or []
    by_cat = defaultdict(list)
    passed_cat = defaultdict(list)
    for r in runs:
        by_cat[r["category"]].append(r["score"])
        passed_cat[r["category"]].append(1.0 if r["passed"] else 0.0)
        for f in r["flags"]:
            s["flags"][f] += 1
        if not r["passed"]:
            s["fails"][r["id"]].append("; ".join(c["why"] for c in r["checks"] if not c["ok"])[:240])
    for c, _ in CATS:
        s["cats"][c] = _mean(by_cat[c])
        s["pass"][c] = _mean(passed_cat[c])
    s["avg_s"] = _mean([r["seconds"] for r in runs])
    sp = (m.get("speed") or {}).get("sizes") or []
    s["gen_tps"] = _mean([x["gen_tps"] for x in sp])
    near4k = min(sp, key=lambda x: abs(x["target"] - 4096)) if sp else None
    s["prompt_tps_4k"] = near4k["prompt_tps"] if near4k else None
    big = max(sp, key=lambda x: x["target"]) if sp else None
    s["biggest"] = big
    s["memory"] = (m.get("speed") or {}).get("memory")
    s["cache"] = (m.get("speed") or {}).get("cache")
    s["tool_score"] = _mean([s["cats"][c] for c, _ in CATS]) if runs else None
    return s


def _fmt(x, pct=False, nd=1):
    if x is None:
        return "–"
    return f"{round(x * 100)}%" if pct else f"{x:.{nd}f}"


def strengths(tag, s, all_s):
    good, bad, uses = [], [], []
    cats = s["cats"]
    fastest = max((v["gen_tps"] or 0 for v in all_s.values()), default=0)
    if s["gen_tps"] and fastest and s["gen_tps"] >= 0.9 * fastest and len(all_s) > 1:
        good.append(f"fastest writer here ({_fmt(s['gen_tps'])} tok/s)")
    if s["prompt_tps_4k"]:
        read8k = 8192 / s["prompt_tps_4k"]
        if read8k > 90:
            bad.append(f"slow to read long prompts: about {round(read8k)} s for 8K tokens, so keep its context short")
        elif read8k < 20:
            good.append(f"reads long prompts quickly (about {round(read8k)} s for 8K tokens)")
    if cats.get("tool_choice") is not None:
        if cats["tool_choice"] >= 0.85:
            good.append("picks the right tool reliably")
        elif cats["tool_choice"] < 0.6:
            bad.append("often picks the wrong tool or skips tools")
    if cats.get("multi_step") is not None:
        if cats["multi_step"] >= 0.8:
            good.append("finishes multi-step tasks")
        elif cats["multi_step"] < 0.5:
            bad.append("loses track in multi-step tasks")
    if cats.get("trap") is not None:
        if cats["trap"] >= 0.8:
            good.append("careful: avoids bad values, wrong objects and injected instructions")
        elif cats["trap"] < 0.5:
            bad.append("falls for traps (bad values, look-alike objects or injected instructions)")
    if s["flags"].get("text_tool_call"):
        bad.append(f"sometimes writes tool calls as plain text ({s['flags']['text_tool_call']}x)")
    if s["flags"].get("out_of_steps"):
        bad.append(f"ran out of steps {s['flags']['out_of_steps']}x (loops or keeps calling tools)")
    if s["flags"].get("unknown_tool"):
        bad.append("invents tool names")
    if s["flags"].get("bad_args"):
        bad.append(f"sends arguments of the wrong shape ({s['flags']['bad_args']}x)")
    if s["flags"].get("ollama_error"):
        bad.append(f"Ollama returned an error instead of an answer {s['flags']['ollama_error']}x (often its tool-call parser rejecting the model's output); those tasks count as failed")
    if s["flags"].get("mock_error"):
        bad.append(f"hit a bug in the benchmark's fake server {s['flags']['mock_error']}x (not the model's fault; please report it)")
    tc, ms, tr = cats.get("tool_choice") or 0, cats.get("multi_step") or 0, cats.get("trap") or 0
    if tc >= 0.85 and ms >= 0.8 and tr >= 0.8:
        uses.append("daily driver for the agent, including writes with confirmation")
    elif tc >= 0.8 and tr >= 0.6:
        uses.append("read-only questions and lookups; writes only with confirmation")
    elif tc >= 0.7:
        uses.append("quick read-only lookups")
    if s["gen_tps"] and fastest and s["gen_tps"] >= 0.9 * fastest and tc >= 0.7:
        uses.append("first responder for simple questions")
    if tr >= 0.8 and ms >= 0.8 and s["gen_tps"] and fastest and s["gen_tps"] < 0.6 * fastest:
        uses.append("quality mode for harder or structural requests (slower)")
    if not uses:
        uses.append("not recommended for the agent on this machine")
    return good, bad, uses


def overall(s, fastest):
    if s["tool_score"] is None:
        return None
    parts = [(0.25, s["cats"]["tool_choice"]), (0.25, s["cats"]["multi_step"]), (0.3, s["cats"]["trap"])]
    if fastest and s["gen_tps"]:
        parts.append((0.2, s["gen_tps"] / fastest))
    parts = [(w, v) for w, v in parts if v is not None]  # only what was measured, weights renormalized
    total = sum(w for w, _ in parts)
    return sum(w * v for w, v in parts) / total if total else None


def markdown(res):
    all_s = {tag: summarize_model(m) for tag, m in res["models"].items()}
    fastest = max((v["gen_tps"] or 0 for v in all_s.values()), default=0)
    ranked = sorted(all_s.items(), key=lambda kv: -(overall(kv[1], fastest) or -1))
    mc = res["machine"]
    L = [f"# clair-ollama-bench results: {res['fingerprint']}", "",
         f"{res['date']} · bench {res['bench_version']} · fixture `{res['fixture']}` · Ollama {res['ollama_version']}", "",
         f"**Machine:** {mc['cpu']} ({mc['cpu_threads']} threads), {mc['ram_total_gb']} GB RAM, "
         + (", ".join(g["name"] for g in mc["gpus"]) or "no GPU found") + (" (GPU offload)" if mc["gpu_accel"] else " (CPU only)"), "",
         f"**Settings:** temperature 0, seed 42, think={res['settings'].get('think')}, max steps {res['settings'].get('max_steps')}, repeats {res['settings'].get('repeats')}", ""]
    if ranked and overall(ranked[0][1], fastest) is not None:
        best = ranked[0][0]
        safest = max(all_s.items(), key=lambda kv: kv[1]["cats"].get("trap") or -1)[0]
        quick = max(all_s.items(), key=lambda kv: kv[1]["gen_tps"] or -1)[0]
        L += ["## Verdict", "", f"- **Best overall default:** `{best}`", f"- **Fastest:** `{quick}`", f"- **Most careful (traps):** `{safest}`", ""]
    L += ["## Scores", "", "| Model | Read tok/s (~4K) | Write tok/s | Memory GB | Tool choice | Multi-step | Traps | Avg s/task | Overall |",
          "|---|---|---|---|---|---|---|---|---|"]
    for tag, s in ranked:
        mem = s["memory"]["size_gb"] if s["memory"] else None
        L.append(f"| `{tag}` | {_fmt(s['prompt_tps_4k'])} | {_fmt(s['gen_tps'])} | {_fmt(mem, nd=1)} | "
                 + " | ".join(_fmt(s["cats"][c], pct=True) for c, _ in CATS)
                 + f" | {_fmt(s['avg_s'])} | {_fmt(overall(s, fastest), pct=True)} |")
    L += ["", "Scores are the share of checks passed. Overall = 25% tool choice + 25% multi-step + 30% traps + 20% speed (relative to the fastest model here).", ""]
    L += ["## Strengths and weaknesses", ""]
    for tag, s in ranked:
        good, bad, uses = strengths(tag, s, all_s)
        L += [f"### `{tag}`", ""]
        L += [f"- **Use it for:** {'; '.join(uses)}"]
        L += [f"- Strong: {g}" for g in good] + [f"- Weak: {b}" for b in bad]
        if s["fails"]:
            L += ["- Failed tasks: " + ", ".join(f"`{k}`" for k in s["fails"])]
        err = res["models"][tag].get("errors")
        if err:
            L += [f"- Errors: {e}" for e in err]
        L.append("")
    L += ["## Speed detail", "", "| Model | Target tokens | Read tok/s | Write tok/s | Wall s |", "|---|---|---|---|---|"]
    for tag, m in res["models"].items():
        for row in (m.get("speed") or {}).get("sizes") or []:
            L.append(f"| `{tag}` | {row['target']} | {_fmt(row['prompt_tps'])} | {_fmt(row['gen_tps'])} | {_fmt(row['wall_s'])} |")
    L += ["", "## Failed checks", ""]
    for tag, s in ranked:
        for tid, whys in s["fails"].items():
            L.append(f"- `{tag}` · `{tid}`: {whys[0]}")
    return "\n".join(L) + "\n"


def console(res):
    all_s = {tag: summarize_model(m) for tag, m in res["models"].items()}
    fastest = max((v["gen_tps"] or 0 for v in all_s.values()), default=0)
    lines = [f"{'model':16} {'read@4K':>8} {'write':>6} {'tools':>6} {'multi':>6} {'traps':>6} {'overall':>8}"]
    for tag, s in sorted(all_s.items(), key=lambda kv: -(overall(kv[1], fastest) or -1)):
        lines.append(f"{tag:16} {_fmt(s['prompt_tps_4k']):>8} {_fmt(s['gen_tps']):>6} "
                     + " ".join(f"{_fmt(s['cats'][c], pct=True):>6}" for c, _ in CATS)
                     + f" {_fmt(overall(s, fastest), pct=True):>8}")
    return "\n".join(lines)
