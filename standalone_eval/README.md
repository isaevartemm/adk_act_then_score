# standalone_eval

A self-contained, multi-benchmark evaluation harness. It scores ADK-generated
trajectory JSON files against each benchmark's own task configs, reusing the
benchmark authors' original evaluator logic unmodified wherever possible.

## Benchmarks

| Benchmark | Plugin | Trajectory source | Docs |
|---|---|---|---|
| WebArena | `standalone_eval.webarena` | live `ScriptBrowserEnv`-equivalent, string/URL/HTML snapshot | this file |
| Odysseys | `standalone_eval.odysseys` | screenshots + rubric judge (LLM) | `standalone_eval/odysseys/` |
| agisdk / REAL-benchmark | `standalone_eval.agisdk` | captured `env_state` + the SDK's own `WebCloneEvaluator` | `standalone_eval/agisdk/README.md` |

All three subclass `standalone_eval.base.BenchmarkEvaluator` and are available via
`standalone_eval.BENCHMARK_REGISTRY`. See `emnlp_docs/refactoring_report.md` for the
plugin architecture and how to add another benchmark.

The rest of this file documents the original WebArena pipeline specifically.

---

## Files

| File | Purpose |
|------|---------|
| `evaluators.py` | `StringEvaluator`, `URLEvaluator`, `HTMLContentEvaluator`, `evaluator_router` — unchanged logic, local imports only |
| `helper_functions.py` | `PseudoPage`, `llm_fuzzy_match`, `llm_ua_match`, generic page helpers — no Webarena site dependencies |
| `trajectory_loader.py` | Parses your trajectory JSON → fake stop-action + headless `PseudoPage` |
| `run_eval.py` | CLI entry point |
| `__init__.py` | Public re-exports |

---

## Trajectory JSON format

Your trajectory file must have at minimum:

```json
{
  "final_answer": "the agent's final answer string",
  "steps": [
    {
      "step_type": "page_description",
      "url": "http://last-visited-url/",
      "page_description": {
        "html": "<full page HTML>",
        "markdown": "...",
        "actions": []
      }
    }
  ]
}
```

`final_answer` feeds `StringEvaluator`.
The last `page_description` step's `url` feeds `URLEvaluator`.
Its `html` is loaded into a headless browser for `HTMLContentEvaluator`.

---

## Config file format (standard Webarena)

```json
{
  "intent": "What is the price range of teeth grinding mouth guard?",
  "eval": {
    "eval_types": ["string_match"],
    "reference_answers": {
      "must_include": ["1.46", "85"]
    },
    "reference_url": "",
    "program_html": []
  }
}
```

`eval_types` can be `string_match`, `url_match`, `program_html`, or any
combination — they are multiplied together just like in the original.

---

## Usage

### CLI

```bash
# from a standalone config file
conda run -n webarena python -m standalone_eval.run_eval \
    --trajectory my_trajectory.json \
    --config     config_files/125.json

# or resolve config_files/<task_id>.json (instantiated URLs for your host)
conda run -n webarena python -m standalone_eval.run_eval \
    --trajectory my_trajectory.json \
    --config-dir config_files \
    --task-id    125
```

### Programmatic — string / URL eval (no browser)

```python
from standalone_eval import evaluator_router

trajectory = [{}, {"answer": "the agent's final answer"}]
evaluator  = evaluator_router("config.json")
score = evaluator(trajectory, "config.json")   # page=None is fine
print(score)  # 0.0 or 1.0
```

### Programmatic — HTML eval (headless browser)

```python
from standalone_eval import evaluator_router, open_trajectory

with open_trajectory("my_trajectory.json") as (trajectory, page):
    evaluator = evaluator_router("config.json")
    score = evaluator(trajectory, "config.json", page)
# browser closed automatically
print(score)
```

`open_trajectory` launches a headless Chromium, loads the stored HTML via
`page.set_content()`, and wraps it in `PseudoPage` so that `.url`, `.content()`,
and `.evaluate(js)` all work against the captured snapshot — no live server needed.

---

## What changed from the original

| Original | Standalone |
|----------|-----------|
| `Action`, `StateInfo` from `browser_env` | Plain `dict`; only `["answer"]` key is required |
| `from evaluation_harness.helper_functions import …` | `from .helper_functions import …` |
| `EvaluatorComb` required non-`None` page | `page` defaults to `None` (safe for `string_match`) |
| `shopping_get_*` read `SHOPPING` from `browser_env.env_config` | Read `SHOPPING` directly from `os.environ` — same behaviour, no extra dependency |
| OpenAI wrapper from `llms/` | Inlined; supports both `openai>=1.0` and `0.x` |
| Live `ScriptBrowserEnv` / Playwright session | Headless browser pre-loaded with stored HTML; `program_html` targets with `url != "last"` get their own ephemeral headless session |

Evaluator logic (`exact_match`, `must_include`, `fuzzy_match`, URL parsing,
HTML content checks) is **not modified**.

---

## Limitations

- `program_html` targets with `url != "last"` open a dedicated headless
  Chromium session to navigate to that live URL.  The target server must be
  reachable; the stored-HTML page is left untouched.
- `func:` locators that call `shopping_get_*` require a running shopping server
  and the `SHOPPING` environment variable to be set (see below).
- LLM-based `fuzzy_match` / `ua_match` require `OPENAI_API_KEY` in the environment.

## Environment variables

| Variable | Used by | Default |
|----------|---------|---------|
| `SHOPPING` | `shopping_get_*` helpers | `""` |
| `SHOPPING_ADMIN` | (reserved) | `""` |
| `SHOPPING_ADMIN_USERNAME` | auth token request | `admin` |
| `SHOPPING_ADMIN_PASSWORD` | auth token request | `admin1234` |
| `OPENAI_API_KEY` | `llm_fuzzy_match`, `llm_ua_match` | — |
| `OPENAI_ORGANIZATION` | same | `""` |
