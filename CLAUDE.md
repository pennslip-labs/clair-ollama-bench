# clair-ollama-bench

The model benchmark for [clair-anybot](https://github.com/pennslip-labs/clair-anybot) (local clone `../clair-anybot`). It finds the local Ollama models that work best for the Anytype agent on a given machine. It was split out of clair-anybot on 2026-12-19, so that repo holds only the agent and plugin.

- `bench.py`: CLI (`specs`, `suggest`, `pull`, `run`, `auto`, `report`, `selftest`).
- `clairbench/`:
  - `mockspace.py`: the fake small-tier MCP server
  - `agent.py`: the tool-calling loop and system prompt
  - `checks.py`: check kinds
  - `speed.py`, `specs.py`, `catalog.py`, `report.py`, `ollama.py`
  - `progress.py`: the terminal progress bar (display only)
  - `fuzz.py`: random and malformed calls against the mock and scorer, run by `selftest`
- `data/fixtures/<name>/`: a frozen copy of what the real server serves (`tools-small.json`, `instructions.txt`) plus the fake space (`space.json`).
- `data/tasks/tools.json`: the tasks. `data/tasks/reference.json` holds the scripted solutions `selftest` replays.
- `data/models.json`: the model catalog.
- `notes/`: design and decisions. Start with `notes/2026-12-19-origin-and-design.md`; `notes/2026-12-20-mock-accuracy-and-robustness.md` records which mock behaviour is recorded and which only follows the schema.

## Rules
- **Standard library only.** People run this on their own machines with nothing but Python and Ollama.
- **Never touch a real Anytype space** from the default code path. A future `--live` mode must follow clair-anybot's probe rules: the write space only, `ZZ Bench` names, and a snapshot diff afterwards.
- **`python3 bench.py selftest` must pass** after any change to tasks, checks or the mock.
- **Fixtures are frozen.** When the real server changes, add `data/fixtures/<new-name>/` and record the source (anytype-cli and heart versions, capture date). Don't edit an old fixture.
- **The mock copies the real server's behaviour,** including its bugs (H1: number, date, url and objects values are not checked). Behaviour comes from clair-anybot's `test-runs/` and `verified-behaviour.md`, not guesses.
- **Reports contain no personal data:** no hostname, user name or paths.
- `results/local/` is gitignored. Only `results/submitted/` is shared.
