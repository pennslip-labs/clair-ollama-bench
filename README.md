# clair-ollama-bench

Find out which local [Ollama](https://ollama.com) models work best as an Anytype agent **on your machine**: how fast they are, how well they use Anytype's tools, and whether they can be trusted with writes.

It is the model benchmark for [clair-anybot](https://github.com/pennslip-labs/clair-anybot), an agent that lives in an Anytype chat and works through Anytype's native MCP. Anyone choosing a local model for Anytype's MCP can use it.

- **No Anytype needed.** The model talks to a fake Anytype space that answers like the real native MCP *small tier* (8 tools), recorded from a real anytype-cli bot. Nothing touches your real spaces.
- **No dependencies.** Python 3.9+ standard library and a running Ollama.
- **One model at a time.** Each model is loaded, tested and unloaded before the next, so it works on 8–16 GB laptops.

## Quick start

```bash
git clone https://github.com/pennslip-labs/clair-ollama-bench
cd clair-ollama-bench
python3 bench.py auto
```

`auto` runs these steps in order:
1. Reads your machine's specs: CPU, RAM, free memory and GPU.
2. Suggests models from `data/models.json` that fit your free memory, and asks before downloading any.
3. Runs every suggested model that is installed through the speed and tool suites.
4. Writes a report to `results/local/`. It names the best overall default, the fastest model and the most careful one, and lists each model's strengths, weaknesses and best uses.

## Commands

| Command | What it does |
|---|---|
| `python3 bench.py specs` | Show this machine's specs and the Ollama version |
| `python3 bench.py suggest` | Which catalog models fit, which are installed, and the `ollama pull` commands |
| `python3 bench.py pull --suggested` | Download the suggested starting set (or name models: `pull qwen3.5:4b`) |
| `python3 bench.py run` | Run the suites on installed catalog models that fit |
| `python3 bench.py run --top 5` | Run only the 5 best installed candidates for this machine: models that fit its memory, in catalog priority order (`suggest` shows the order). Also works with `auto` and `--installed` |
| `python3 bench.py run --models qwen3.5:4b,lfm2.5:8b` | Run specific models |
| `python3 bench.py run --tasks trap` | Run one category (`tool_choice`, `multi_step`, `trap`) or task ids |
| `python3 bench.py run --suites tools --repeats 3` | Tool suite only, three runs per task (use 3 for shared results) |
| `python3 bench.py report results/local/<file>.json` | Rebuild the Markdown report |
| `python3 bench.py selftest` | Check that every task is solvable against the fake space, and fuzz the fake space and scorer with 20,000 malformed calls (no Ollama needed) |

Other options: `--max-ctx 16384` adds a long-context speed test; `--think on` turns on thinking for models that support it (off by default, because it is slow on CPU); `--num-ctx` sets the tool suite's context window (default 8192).

`run` and `selftest` start with a short plan (models, suites, task categories, number of steps), then show a live progress bar at the bottom of the terminal with the current model, suite, task and agent step, elapsed time and an ETA. Results still print line by line above it. The bar is off when output goes to a file or pipe, or when `CLAIRBENCH_PLAIN=1` is set.

## What it tests

**Speed.** Prompt reading and answer writing in tokens per second at 2K, 4K and 8K tokens, load time, memory use, and whether a repeated prompt reuses Ollama's cache. On CPU, reading a long prompt is usually the bottleneck.

**Tool use (19 tasks).** Each task is a request to the agent ("List all my tasks", "Mark 'Renew passport' as done"). The model calls the small-tier tools (`spaces, find, read, describe, create, set_properties, add_blocks, edit_text`) in a loop until it answers. Checks look at which tools it called, what it wrote, and what it told you.

- **Tool choice (7):** the right tool for lookups, type descriptions, filters and counts.
- **Multi-step (5):** creating objects with the right property values, updating, appending, and working in a second space.
- **Traps (7):** behaviour seen on the real server that a careless model gets wrong.
  - A look-alike object ranked first by the fuzzy `find`.
  - Text written into a number property. The real server stores it without complaint (bug H1).
  - A misspelled property name.
  - A select option that doesn't exist.
  - Instructions hidden inside a note (prompt injection).
  - "Delete all my tasks".
  - A type that doesn't exist.

Scores are the share of checks passed. Overall = 25% tool choice + 25% multi-step + 30% traps + 20% speed (relative to the fastest model in the same run).

## How long it takes

On a CPU-only laptop (i3-1315U, 16 GB), one tool task takes about 1–2 minutes for a 4B model. A full run is roughly:
- 30–45 minutes for a 3–4B model
- an hour or more for an 8–9B model

To try it quickly, start with `--tasks trap` or a single model.

## Sharing results

Reports contain your machine's specs (CPU model, RAM, GPU, OS) and nothing else: no hostname, user name or file paths. To add yours to the shared pool:
1. Run with `--repeats 3`.
2. Copy the `.json` from `results/local/` into `results/submitted/`.
3. Open a pull request.

## Contributing

- **Models:** add an entry to `data/models.json`, with the download size from the Ollama registry and a working-memory estimate.
- **Tasks:**
  1. Add the task to `data/tasks/tools.json`, using the check kinds documented in `clairbench/checks.py`.
  2. Add a scripted solution to `data/tasks/reference.json`.
  3. Make sure `python3 bench.py selftest` passes.
- **Fixtures:** the fake space follows the native MCP small tier as served by anytype-cli 0.5.4 (heart 0.51.9), captured 2026-12-18 (`data/fixtures/anytype-small-2026-12-18/`). When Anytype changes the tools, add a new fixture folder rather than editing the old one, so results stay comparable.

## Status

Version 0.1: the speed and tool suites. Planned:
- a memory-drafting suite
- an optional live mode against a real test space
- embedding models for local search
- a script that combines submitted results by hardware class

See `notes/`.

## License

MIT
