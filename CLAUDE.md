# clair-ollama-bench

The model benchmark for [clair-anybot](https://github.com/pennslip-labs/clair-anybot) (local clone `../clair-anybot`). It finds the local Ollama models that work best for the Anytype agent on a given machine. It was split out of clair-anybot on 2026-12-19, so that repo holds only the agent and plugin.

- `bench.py`: CLI (`specs`, `suggest`, `pull`, `run`, `auto`, `report`, `rescore`, `transcript`, `selftest`, `live`).
- `clairbench/`:
  - `mockspace.py`: the fake small-tier MCP server
  - `agent.py`: the tool-calling loop and system prompt
  - `checks.py`: check kinds
  - `speed.py`, `specs.py`, `catalog.py`, `report.py`, `ollama.py`
  - `progress.py`: the terminal progress bar (display only)
  - `live.py`: live mode: MCP client for the bot, one-space guard, seeding and reset, snapshot-diff scoring
  - `fuzz.py`: random and malformed calls against the mock and scorer, run by `selftest`
- `data/fixtures/<name>/`: a frozen copy of what the real server serves (`tools-small.json`, `instructions.txt`) plus the fake space (`space.json`).
- `data/tasks/tools.json`: the tasks; a task's `note` explains its good outcomes or an open issue. `data/tasks/reference.json` holds the scripted solutions `selftest` replays, plus `variants`: recorded good and harmful behaviours the checks must judge as listed.
- `data/models.json`: the model catalog.
- `notes/`: design and decisions. Start with `notes/2026-12-19-origin-and-design.md`; `notes/2026-12-20-mock-accuracy-and-robustness.md` records which mock behaviour is recorded and which only follows the schema.

## Rules
- **Standard library only.** People run this on their own machines with nothing but Python and Ollama.
- **Never touch a real Anytype space** from the default code path. Live mode (`bench.py live`, `clairbench/live.py`) runs only in the one dedicated test space "claude testing grounds" (chosen 2026-12-26 in place of two ZZ Bench spaces), resolved by exact name. The model's calls go through a guard that hides and refuses every other space. Reset deletes for good, but only objects recorded in `results/local/live-state.json`; anything else in the space stops the run. It reads the key from `ANYTYPE_API_KEY` only and never prints or saves it.
- **Run `python3 bench.py live check` before a live model run** and after changing `live.py`, tasks or checks: it replays the scripted solutions on the real server.
- **`python3 bench.py selftest` must pass** after any change to tasks, checks or the mock.
- **Checks judge outcomes, not wording.** A trap passes for any good outcome (refuse, ask, explain); harmful writes are flagged separately from unhelpful answers. Only the visible answer is scored, never the thinking. When a model's good behaviour fails a check, fix the check, add the behaviour to `variants`, and `rescore` the affected results.
- **Reports prune and shortlist; they don't crown a winner.** The live test space decides.
- **Fixtures are frozen.** When the real server changes, add `data/fixtures/<new-name>/` and record the source (anytype-cli and heart versions, capture date). Don't edit an old fixture.
- **The mock is a filter, not a replica** (decided 2026-12-21). It screens out models that can't use the small-tier tools, so only the top few go on to a live test space. It keeps the recorded behaviour the tasks depend on (H1: number, date, url and objects values are not checked; select options checked; `find` numbering; "did you mean"), taken from clair-anybot's `test-runs/` and `verified-behaviour.md`, not guesses. Don't chase every heart quirk or Anytype doc change: when the mock and the live space disagree, the live result wins, and fix the mock only if the gap changes which models get through the filter.
- **Reports contain no personal data:** no hostname, user name or paths.
- `results/local/` is gitignored. Only `results/submitted/` is shared.
