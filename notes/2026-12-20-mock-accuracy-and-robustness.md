# Mock accuracy and robustness (2026-12-20), bench 0.2.0

## What started it

A full run crashed during `qwen3.5:2b` on `ms-create-task`. The model sent `set_properties` with `add` as a string (`"Tags: urgent"`), the schema asks for an object, and the mock called `.items()` on it. The `AttributeError` went up through `run_task` and ended the run. That model's results and the five models after it were lost.

## Cross-check against the real server

Sources, all in clair-anybot: `test-runs/2026-12-18-native-mcp/` (README, `write-tests/log-t1..t6`, `log-cleanup`), `notes/2026-11-25-probe-round.md`, `notes/memory/anytype-api-silent-failures.md`, and the v2 description in `test-runs/2026-11-25-bot/openapi-2025-11-08.json`. The small tier's own tool descriptions (`tools-small.json`) count as evidence too.

Changed to match recorded behaviour:

| Behaviour | Before | Now | Evidence |
|---|---|---|---|
| Full object id before any `find` | accepted | refused: `no working session for object "…" — run find first …`; accepted when `space` is passed | native-mcp README, `log-t4` |
| Unknown object | `object "X" not found — run find …` | `object "X" not found in space "S"` | `log-t3` |
| Object name as `object` | accepted | refused (only handles and ids, per the schema); names still work as *values* of objects properties | `tools-small.json` |
| `find` past `limit` | `N matches` (count after the cut) | `11 matches — showing 10; narrow with filter or query, or raise limit` | `log-t2` |
| Unknown property | short message | full text: `known properties: … (N total) (did you mean X? — if not, list all with describe …)`, path `set.` / `add.` / `remove.` / `properties.` | `log-t2` |
| Property spelling | case only | keys, display names and variants (`Due_date`, `due_date`, `dueDate`) | v2 docs "forgiving spelling variants" |
| Option list in refusals | fixture order | alphabetical (`Closed, Open` for options created as Open, Closed) | `log-t2` (one observation) |
| `set_properties` with `type` | type applied after the values | applied first, values checked against the new type | `tools-small.json` |
| `describe` with `options` | ignored | lists that property's options, filtered by `starting_with` | `tools-small.json` |
| `find` filter on a date | compared as text, so `Due_date >= currentWeek()` matched nothing (cost `qwen3.5:2b` the tc-filter task in a live check) | `currentWeek()` (Monday of the fixed week), ISO dates and the date words; an unknown function is refused | `tools-small.json` filter example, `instructions.txt` |
| `find` filter on `Name` | unknown property | compares the object name | real "known properties" list includes system properties (`log-t2`) |
| `find` filter `Priority == High`, `A OR B`, `IS NULL` | read as one odd value: silently 0 matches | refused with "cannot read" (unverified; better loud than silently wrong) | seen in a live `qwen3.5:2b` run |
| `create` hands out a handle | yes | yes, and sets the working space | `log-t2` (handles 1–5) |

Kept, because the records agree: H1 (number, date, url and objects values stored unchecked, flagged for scoring), case-sensitive select options, `remove` of a missing entry as a silent no-op, `today`/`tomorrow`/`+Nd`/weekday dates on the small tier (its tool descriptions say so; the "stored raw" note about `tomorrow` was the REST route).

Not recorded anywhere, so these follow the frozen schemas, with our own wording:
- Arguments of the wrong JSON type (a string for `add`, `"5"` for `limit`) are refused before the tool runs: `set_properties rejected / add must be an object, got a string`. heart is Go, where such a body fails to decode, so a refusal is the likely real outcome; the wording is ours.
- Unknown argument names are ignored (Go's decoder ignores unknown fields by default).
- `add`/`remove` on a property that is not a list is refused.
- A `null` value clears a property instead of being flagged as a bad value.

Worth probing on the bot next time, tracked in [#9](https://github.com/pennslip-labs/clair-ollama-bench/issues/9) (write space, `ZZ Probe` names): a wrongly typed argument on each small-tier tool, `add` on a non-list property, a select given two options, a `null` value, and filters with `OR`, `IS NULL` or date functions other than `currentWeek()` (the mock reads `A OR B` as one odd value).

## Robustness

- `agent.run_task`: a schema refusal is fed back as a tool error and flagged `bad_args`. Any other exception from the mock is fed back as `internal error`, flagged `mock_error` and recorded under `mock_errors` (outside `calls`, so it cannot change a score). Malformed responses (no `function`, `null` arguments, `content: null`) no longer crash the loop.
- `bench.py run`: a crash inside one task scores that task as failed and goes on; a crash in the speed suite is recorded and the tool suite still runs. Results are saved after every task, atomically.
- `checks.py`: arguments that are not an object no longer crash scoring.
- `selftest` now also runs `clairbench/fuzz.py`: 20,000 random and malformed calls (fixed seed) against the mock and the scorer. The 0.1.0 mock fails it within 50 calls; 0.2.0 passes.

Results from 0.1.0 and 0.2.0 are not directly comparable: a few model mistakes are now refused (name as `object`, id before `find`) and some spellings are now accepted (`Due_date`).
