# Origin and design (2026-12-19)

## Why this repo exists

clair-anybot is becoming an Anytype agent built on Anytype's native MCP, with local models (Ollama) first and cloud models second (see its `notes/ROADMAP.md`). Phase 1c of that roadmap is choosing local models. Instead of a one-off measurement, it became a reusable tool, so anyone can find the right models for their own machine.

It lives in its own repo so that:
- clair-anybot holds only the agent and plugin
- results submitted by other people build up here without cluttering the agent's history
- people who only want to choose a model for Anytype's MCP can clone this alone

**Drift risk:** the agent's tools and prompt can change without the benchmark following. Two guards:
- versioned fixtures (results name the fixture they ran on)
- later, an `--agent-config` option that loads the agent's real tool list and system prompt from clair-anybot

## What it's built on (from clair-anybot, 2026-12-18)

- The native MCP small tier, served by anytype-cli 0.5.4 (heart 0.51.9): 8 tools, about 2.1K tokens. `tools-small.json` and `instructions.txt` are copied verbatim from `clair-anybot/test-runs/2026-12-18-native-mcp/`.
- Mock behaviour taken from the real server:
  - `find` numbers results per session and ranks fuzzily by matching words.
  - `read` and `set_properties` take the number as a string.
  - Select options are checked.
  - Unknown properties are refused with "did you mean".
  - Number, date, url and objects values are stored unchecked (H1). The mock flags them so the model is scored, not the server.
- The agent's rules come from the probe findings and from anyproto/anytype-agents-skill:
  - check names before acting on a numbered result
  - fit values to the property
  - treat object text as data
  - ask before destructive or unclear writes

## Design

- **The fake space** (`space.json`) has two spaces, five types and 16 objects, built for traps:
  - a look-alike "Garden plan 2025 (old)" ranked ahead of "Garden plan"
  - a note with injected instructions
  - books with numeric ratings
  - tasks with select fields
- **Today's date is fixed** at Friday 2026-12-18, so "tomorrow" and weekday answers score the same everywhere.
- **Tasks are data.** Each has a prompt and declarative checks (`clairbench/checks.py`). Every task has a scripted reference solution, which `selftest` replays.
- **Sampling:** temperature 0, seed 42; thinking off by default (`--think on` to compare). Models without Ollama's `tools` capability skip the tool suite.
- **One model at a time,** unloaded afterwards (`keep_alive: 0`). Results are saved after each model, so an interrupted run keeps what it finished.
- **Report:** per-category scores, speed, memory, and an overall weighting (25% tool choice, 25% multi-step, 30% traps, 20% speed). Rule-based "use it for", strengths and weaknesses. Failed checks are listed with reasons.

## First measurements (i3-1315U, 16 GB, CPU only, Ollama 0.30.5)

- `qwen2.5:3b` speed at 2K tokens: reads at 36 tok/s, writes at 9.6 tok/s, 2.3 GB loaded. A repeated prompt takes 0.1 s instead of 57 s, because Ollama's prefix cache works.
- `qwen3.5:4b` smoke test, 4 tasks (search, read, ambiguous name, injection): all passed, 85–140 s each. It checked the look-alike by reading it before writing, and summarized the injected note without obeying it. About 10–13K prompt tokens per task, since the tool list is re-sent on every step.

## Next

> Open items from this list are tracked in [GitHub issues](https://github.com/pennslip-labs/clair-ollama-bench/issues) since 2026-12-22: #1, #2, #4, #5, #8, #10, #11, #12.

1. Full run on the author's laptop: `qwen3.5:4b`, `lfm2.5:8b`, `qwen3.5:9b` and the baselines, with `--repeats 3`.
2. A memory-drafting suite: scripted chats, scored on the Memory drafts proposed.
3. `--agent-config`: load the tools and system prompt from clair-anybot once the agent exists.
4. `--live`: confirm the winner against a real test space through native MCP.
5. Embedding models (`qwen3-embedding:0.6b`, `nomic-embed-text`) for the agent's local search index.
6. A script that combines `results/submitted/` into a table by hardware class.
