# standalone_eval.agisdk

Validates ADK-generated trajectory JSON files against **agisdk / REAL-benchmark**
tasks (`omnizon`, `dashdish`, `staynb`, `gomail`, `gocalendar`, `udriver`,
`zilloft`, `networkin`, `topwork`, `opendining`, `flyunified`), the same way
`standalone_eval.webarena` validates trajectories against WebArena tasks.

It follows the plugin architecture in `emnlp_docs/refactoring_report.md`:
`AGISDKEvaluator` subclasses `standalone_eval.base.BenchmarkEvaluator` and is
registered in `standalone_eval.BENCHMARK_REGISTRY["agisdk"]`.

**No evaluation logic is reimplemented here.** `evaluate.py` calls the benchmark
authors' own `TaskConfig` and `WebCloneEvaluator` classes
(`agisdk/src/agisdk/REAL/browsergym/webclones/{task_config,evaluate}.py`)
completely unmodified — the exact same objects/call the SDK's live harness uses
in `AbstractWebCloneTask.validate()`. This package only adds the glue needed to
drive that evaluator from a saved ADK trajectory instead of a live Playwright
session.

---

## Why this is different from `standalone_eval.webarena`

WebArena tasks are scored from the final page's HTML/URL/answer text — all of
which a trajectory can capture as a static snapshot after the fact.

agisdk tasks are scored from **`env_state`**: a JSON blob the REAL webclone app
serves at `<start_url>/finish`, describing everything the agent changed
server-side (cart contents, orders, calendar events, ...). That state is tied to
the live browser session that produced it, so it generally can't be
reconstructed after the browser has closed. This means, unlike WebArena,
**the ADK agent must capture `env_state` during the run**, not the validator
after the fact.

## Trajectory contract

In addition to the existing ADK trajectory fields (`task_id`, `final_answer`,
`steps`, ...), an agisdk trajectory must set:

```json
{
  "task_id": "v2.dashdish-1",
  "final_answer": "Ordered Spicy Noodles for $24.50.",
  "env_state": { "...": "the JSON returned by GET <start_url>/finish" },
  "steps": [ ... ]
}
```

* `task_id` must be a canonical agisdk task reference, e.g. `"v2.dashdish-1"`
  (or a bare name like `"dashdish-1"`, which defaults to `v1`). If omitted, it's
  inferred from the trajectory filename suffix (`..._v2.dashdish-1.json`).
* `env_state` should be captured **once, right before ending the episode**, by
  fetching `<start_url>/finish` and storing the parsed JSON. This mirrors what
  the SDK's own harness does in
  `AbstractWebCloneTask.get_finish_json()`/`validate()`.
* `env_state` may instead be attached to the metadata of any step
  (`step["metadata"]["env_state"]`) if that's more convenient for your
  instrumentation — the loader checks both locations (most recent step wins).

### Wiring this into `my_agent`

`my_agent/trajectory_logger.py`'s `SessionTrajectory` has a matching hook:

```python
session = get_trajectory_manager().get_or_create_session(session_id, task_id)
# Right before the agent's final answer / episode end, for agisdk tasks only:
finish_payload = await page.goto(f"{start_url.rstrip('/')}/finish")
env_state = json.loads(await page.locator("pre").inner_text())
session.set_env_state(env_state)
```

`set_env_state()` stores the dict and `to_dict()`/`save_json()` will include it
as the trajectory's top-level `env_state` field automatically.

### Best-effort fallback: live re-fetch

If a trajectory has no captured `env_state` and you pass `--allow-live-fetch`
(CLI) / `allow_live_fetch=True` (API), the loader will try a live re-fetch of
`<start_url>/finish` via a headless browser
(`trajectory_loader.fetch_env_state_live`, a line-for-line port of the SDK's own
`get_finish_json`). This is a diagnostic fallback only — it reflects whatever
state the *current* webclone deployment happens to be in, which is not
guaranteed to match the state produced by your specific run. Prefer capturing
`env_state` during the run whenever possible.

---

## Setup

The vendored SDK at `agisdk/src/agisdk` is used directly (no copy, no edits).
`standalone_eval/agisdk/vendor.py` puts `agisdk/src` on `sys.path` automatically
if `agisdk` isn't already installed — no extra install step needed for the
vendored checkout itself.

It does need two extra Python packages the vendored SDK imports at module load
time (now listed in the repo's `requirements.txt`):

```bash
pip install gymnasium openai
```

(`jmespath`, `rich`, `playwright`, `requests` are already required elsewhere in
this repo.) `ray` is optional — the SDK's own harness degrades gracefully
without it, and this plugin never needs it (we don't use the SDK's live
harness/parallel runner at all).

---

## Usage

### CLI — single trajectory

```bash
python -m standalone_eval.agisdk.run_eval \
    --trajectory eval_sets/my_run_trajectories/trajectory_..._v2.dashdish-1.json \
    --task-ref v2.dashdish-1

# Or point at a vendored task JSON file directly:
python -m standalone_eval.agisdk.run_eval \
    --trajectory my_trajectory.json \
    --config agisdk/src/agisdk/REAL/browsergym/webclones/v2/tasks/dashdish-1.json

# With the best-effort live env_state fallback:
python -m standalone_eval.agisdk.run_eval \
    --trajectory my_trajectory.json \
    --task-ref v2.dashdish-1 \
    --allow-live-fetch
```

### CLI — batch (directory → XLSX report)

```bash
python -m standalone_eval.agisdk.run_eval_dir \
    --trajectories-dir eval_sets/my_agisdk_run_trajectories

# Only specific tasks:
python -m standalone_eval.agisdk.run_eval_dir \
    --trajectories-dir eval_sets/my_agisdk_run_trajectories \
    --eval-ids "v2.dashdish-1, v2.omnizon-3"
```

Writes `<trajectories-dir>/agisdk_validation_report.xlsx` with one row per
trajectory: task ref, site, goal, model response, `env_state` provenance
(`captured` / `live_fetch` / `missing`), score, reward, points, elapsed time,
step count, and any error.

### Programmatic

```python
# High-level (recommended) — via the shared registry, like every other benchmark
from standalone_eval import BENCHMARK_REGISTRY

evaluator = BENCHMARK_REGISTRY["agisdk"]()
score = evaluator.evaluate("trajectory.json", "v2.dashdish-1")   # float in [0, 1]

# Full detail (per-criterion results, env_state provenance, points, message, ...)
from standalone_eval.agisdk import AGISDKEvaluator

evaluator = AGISDKEvaluator()
result = evaluator.evaluate_detailed("trajectory.json", "v2.dashdish-1")
print(result["score"], result["message"], result["info"])

# Low-level — direct access to the benchmark authors' own evaluator/task config
from standalone_eval.agisdk import TaskConfig, WebCloneEvaluator, load_adk_trajectory

task_config = TaskConfig("dashdish-1", "v2")
loaded = load_adk_trajectory("trajectory.json")
reward, done, message, info = WebCloneEvaluator(task_config).evaluate(
    loaded.env_state, loaded.final_answer
)
```

---

## Score normalization

`WebCloneEvaluator.evaluate()` returns `reward = task.points if all criteria pass
else 0.0` (points vary per task). To satisfy the shared `BenchmarkEvaluator`
contract (`evaluate() -> float` in `[0, 1]`), `run_single()` normalizes:
`score = reward / points` when `points` is set, else `1.0`/`0.0`. The raw
`reward` and `points` are still included in the detailed result dict.

## Evaluation types supported (unchanged from the SDK)

Exactly the three types `WebCloneEvaluator` supports, dispatched from each
task's `evals[].type` — nothing added or changed here:

| Type | What it does |
|---|---|
| `script` | Runs the task's `eval_scripts/<name>.py` as a subprocess against `env_state` (checks stdout for `SUCCESS`) |
| `jmespath` | Runs a JMESPath query against `env_state` and compares to `expected_value` |
| `llm_boolean` | Asks an LLM to grade `model_response` against a rubric (needs `OPENAI_API_KEY` unless using a local/compatible endpoint) |

## Limitations

* Full-fidelity scoring requires the trajectory to have captured `env_state`
  during the live run; see "Trajectory contract" above. Trajectories without it
  score `0.0` with `error: "missing_env_state"` unless `--allow-live-fetch`
  finds something.
* `llm_boolean` evals call an LLM (`generate_from_model`, unmodified from the
  SDK) and need `OPENAI_API_KEY` in the environment.
* `script` evals execute the task's own Python file as a subprocess
  (30s timeout, same as the SDK) — only run trajectories/tasks you trust.
