"""Speed suite: how fast a model reads a long prompt and writes an answer on this machine."""
import random
import time

from . import ollama

FILLER = ("The community garden committee met to discuss plot allocations, water usage, compost rotation, "
          "tool sharing, the spring planting calendar, volunteer shifts and a request for a new shed. ")


def _prompt(tokens, seed):
    rnd = random.Random(seed)
    words = FILLER.split()
    out, n = [], 0
    target_words = int(tokens * 0.75)  # about 0.75 words per token for English text
    while n < target_words:
        rnd.shuffle(words)
        out.append(" ".join(words))
        n += len(words)
    return f"[run {seed}]\n" + "\n".join(out) + "\n\nSummarize the notes above in one sentence."


def _one(model, prompt, num_ctx, think):
    t = time.time()
    r = ollama.chat(model, [{"role": "user", "content": prompt}],
                    options={"temperature": 0, "seed": 42, "num_ctx": num_ctx, "num_predict": 96}, think=think)
    ns = 1e9
    pe, pd = r.get("prompt_eval_count") or 0, (r.get("prompt_eval_duration") or 0) / ns
    ge, gd = r.get("eval_count") or 0, (r.get("eval_duration") or 0) / ns
    return {"prompt_tokens": pe, "prompt_s": round(pd, 2), "prompt_tps": round(pe / pd, 1) if pd else None,
            "gen_tokens": ge, "gen_tps": round(ge / gd, 1) if gd else None,
            "load_s": round((r.get("load_duration") or 0) / ns, 2), "wall_s": round(time.time() - t, 1)}


def steps(sizes):
    """How many model calls run() makes: warm-up, one per size, two for the cache check."""
    return len(sizes) + 3


def run(model, sizes, think=None, log=print, step=None):
    """step(text), if given, is called once before each model call (for a progress display)."""
    step = step or (lambda text: None)
    out = {"sizes": [], "cache": None, "memory": None}
    # warm-up: loads the model so load time is not counted in the first size
    step("warm-up: loading the model")
    _one(model, "Say ok.", 2048, think)
    for size in sizes:
        step(f"reading a {size}-token prompt")
        log(f"    speed @ {size} tokens ...")
        row = _one(model, _prompt(size, seed=size), size + 1024, think)
        row["target"] = size
        out["sizes"].append(row)
        log(f"      read {row['prompt_tokens']} tok at {row['prompt_tps']} tok/s, wrote at {row['gen_tps']} tok/s ({row['wall_s']} s)")
    # cache: the same prompt twice; the second should skip re-reading the shared prefix
    p = _prompt(min(4096, max(sizes)), seed=7)
    step("cache check: first read")
    a = _one(model, p, 5120, think)
    step("cache check: same prompt again")
    b = _one(model, p, 5120, think)
    out["cache"] = {"first_prompt_s": a["prompt_s"], "second_prompt_s": b["prompt_s"], "second_prompt_tokens": b["prompt_tokens"]}
    for m in ollama.running():
        if m.get("name") == model or m.get("model") == model:
            out["memory"] = {"size_gb": round(m.get("size", 0) / 1e9, 2), "vram_gb": round(m.get("size_vram", 0) / 1e9, 2),
                             "context": m.get("context_length")}
    return out
