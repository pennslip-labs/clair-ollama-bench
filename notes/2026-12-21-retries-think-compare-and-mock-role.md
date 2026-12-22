# Retries, thinking off vs on, and the mock's role (2026-12-21), bench 0.3.0

## Why

The 2026-12-20 run (`results/local/20261220-0955_…`) could name a provisional default (`qwen3.5:4b`) but not a quality model or a tool tier (clair-anybot ROADMAP, Phase 1c):
- `qwen3.5:9b` lost 5 of 19 tasks to `HTTP 500 "expected element type <function> but have <parameter>"`: Ollama's tool-call parser rejecting the model's output. The bench counted those as failures, so 9b's 63% measured an Ollama bug as much as the model.
- Every run used thinking off.
- Repeats used the same seed for every repeat. (Assumed here that temperature 0 would make them identical; the 2026-12-22 reruns showed it does not. See `2026-12-22-fair-checks-and-pruning.md`.)

## What changed

- **Retries** (`agent.chat_with_retry`). A chat call that raises `OllamaError` is retried (default 2x). At temperature 0 the same request gives the same output, so each retry uses `--retry-temperature` (default 0.3) and a new seed. Connection errors also wait before retrying. Each failed attempt is recorded under the run's `ollama_errors`.
- **Runs that still fail are not scored.** Flag `ollama_error`; the report leaves them out of the category scores and shows a "Scored runs" column (`14/19`). A run that recovers is scored and flagged `ollama_retry`.
- **`--think both`.** Per model: speed suite once (thinking off), then the tool suite with thinking off and again with it on. The thinking-on results are a second entry, `"<model> +think"`, with `model`, `think` and `speed_shared_with` fields. The report adds a "Thinking off vs on" table (category scores, tasks passed, out-of-steps, s/task, tokens written per task) and lists the tasks that pass in only one mode.
- **`--from-results FILE`** takes the model order from an earlier results file, best overall first, skipping models no longer installed. With `--top 2`, it is the follow-up run for the two best models.
- **`--temperature`** (default 0) and a seed per repeat (42 + repeat).

Rescored with 0.3.0's report, the 12-20 run puts `qwen3.5:9b` at 93% / 100% / 75% (tool choice / multi-step / traps) on its 14 scored runs, 76% overall. That's level with `qwen3.5:4b`. But four of the five lost tasks were traps or multi-step writes, so 9b's 75% trap score covers only 4 of the 7 trap tasks. A rerun is still needed.

## Suggested follow-up runs (this laptop, CPU)

    # 9b again, with retries; thinking both ways, since thinking may also avoid the parser bug
    python3 bench.py run --models qwen3.5:9b --suites tools --think both

    # the top 2 from the last full run, thinking off vs on, with run-to-run spread
    python3 bench.py run --from-results results/local/20261220-0955_intel-core-i3-1315u_16gb_cpu.json \
        --top 2 --suites tools --think both --repeats 3 --temperature 0.3

Rough time: about 2 minutes a task, thinking on slower, so the second command is about 19 × 3 × 2 × 2 runs, roughly 8–10 hours. To halve it, use `--repeats 2` or `--tasks trap,multi_step`. Consider `--max-steps 12` for the thinking runs, since many failures were loops that ran out of steps.

## The mock's role (decided 2026-12-21)

The mock is a **filter, not a replica** of heart. Its job is to weed out models that can't use the small-tier tools, so the few that get through can be tested in a dedicated live Anytype test space with no personal data, in the same way clair-anybot is tested in a "sandbox"-like space before being fully launched on personal data. The mock keeps the recorded behaviour the tasks rely on. It does not try to follow every heart quirk or Anytype documentation change. When the mock and the live space disagree, the live result wins, and the mock is changed only if the gap would change which models get through.

Live mode is not built yet (tracked in [#5](https://github.com/pennslip-labs/clair-ollama-bench/issues/5)). Plan: seed the fixture's objects as `ZZ Bench …` in the test space, reseed before each task, score from a snapshot diff, and check whether archived objects from earlier tasks show up in `find`.
