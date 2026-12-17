# ADK Act Then Score

ADK Act Then Score is a platform for running experiments with large language models (LLMs) in web environments. You can compare how different models, browser tools and context settings affect an agent’s ability to complete tasks on WebArena and REAL.

![Diagram showing how Google ADK and Playwright record browser actions and how WebArena and REAL evaluators score the saved trajectories](docs/figures/act-then-score.png)

*Figure 1 from the paper. In Phase A, the agent interacts with a website and saves a trajectory. In Phase B, the benchmark evaluator scores that trajectory.*

You can rescore a saved trajectory without running the browser agent again. Some REAL tasks use a separate paid judge.

Based on [adk_webarena_agent at f49a758](https://github.com/isaevartemm/adk_webarena_agent/tree/f49a7589fe339afc8ecedad6d36ee6e84c8ea909), with model profiles and REAL support from the later local implementation.

## Table of contents

- [Project layout](#project-layout)
- [Setup](#setup)
- [WebArena cloud environment](#webarena-cloud-environment)
- [Model selection](#model-selection)
- [Browser tools](#browser-tools)
- [Demo](#demo)
- [Running experiments](#running-experiments)
- [Inspecting trajectories](#inspecting-trajectories)
- [REAL benchmark](#real-benchmark)
- [Interpreting results](#interpreting-results)

## Project layout

The runner converts a task into an ADK session, then records what the agent saw and did. A separate validator reads that record and applies the benchmark's scoring rules. This lets you inspect an unexpected score or change the report without repeating browser actions.

```text
adk_act_then_score/
├── browser_env/
│   └── env_config.py                 Site URLs and benchmark account defaults
├── config_files/
│   └── 232.json                      Example intent, login state and expected answer
├── my_agent/
│   ├── agent.py                      Playwright sessions, tools and REAL state capture
│   ├── agent_instruction.py          Instructions for standard and planning modes
│   ├── model_profiles.yaml           OpenAI, Claude and local vLLM presets
│   ├── model_config.py               Resolve profile and environment overrides
│   ├── observation_extract.py        Extract page content and structure
│   ├── context_summarizer.py         Summarize earlier interactions
│   ├── context_compaction.py         Shorten the history sent to the model
│   └── trajectory_logger.py          Record actions, answers and environment state
├── scripts/
│   ├── auto_login.py                 Save authenticated browser sessions
│   ├── convert_configs_to_eval.py     Convert WebArena task IDs to ADK cases
│   ├── convert_agisdk_tasks_to_eval.py  Convert versioned REAL task references
│   ├── run_evaluation.py             Run cases and save trajectories
│   └── generate_trajectory_html.py    Render saved runs for inspection
├── eval_sets/                        Sample ID lists and local experiment output
├── standalone_eval/
│   ├── run_eval_dir.py               WebArena batch validation entry point
│   ├── webarena/                     Answer, URL and HTML checks
│   └── agisdk/                       REAL task loading and SDK scoring
├── agisdk/                           External REAL SDK, cloned separately
└── requirements.txt                  Python dependencies
```

## Setup

From the repository root, use Python 3.12 and a Bash or Zsh shell.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m playwright install chromium
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
```

## WebArena cloud environment

**Set up the WebArena benchmark on a cloud VM before running and validating WebArena tasks.** This repository contains the agent and task definitions. The VM supplies the websites, accounts and seeded data that those tasks expect. Skip this chapter for REAL.

### On the VM

1. Follow the [WebArena deployment instructions](https://github.com/web-arena-x/webarena/tree/main/environment_docker) to provision the services required by your tasks.
2. Check each task's `sites` and `start_url` fields. For the demo, start the shopping container. Larger samples may also need the admin site, forum, GitLab, map, Wikipedia or homepage.
3. Verify that the service responds. For an existing WebArena installation with a container named `shopping`, run the following on the VM.

```bash
sudo docker start shopping
sudo docker ps
curl -fsSL -o /dev/null -w 'Shopping HTTP %{http_code}\n' http://127.0.0.1:7770/
```

### On the agent machine

The bundled task files use loopback addresses. If the agent runs on your laptop, keep this SSH tunnel open in another terminal for the shopping demo. Replace the SSH destination with your VM login.

```bash
ssh -N -L 7770:127.0.0.1:7770 user@your-cloud-vm
```

Open <http://127.0.0.1:7770> from the agent machine and check that the storefront loads. If you run the agent on the VM itself, skip the tunnel. For other services, forward their ports too or configure directly reachable URLs.
 The demo needs the shopping site and a seeded customer account. The runner attempts login automatically and saves browser state in `.auth/`. See [account defaults](browser_env/env_config.py) for overrides.

```bash
export SHOPPING=http://127.0.0.1:7770
export SHOPPING_ADMIN=http://127.0.0.1:7780/admin
export REDDIT=http://127.0.0.1:9999
export GITLAB=http://127.0.0.1:8023
export MAP=http://127.0.0.1:32768
export WIKIPEDIA=http://127.0.0.1:8888
export HOMEPAGE=http://127.0.0.1:4399
```

For direct access without a tunnel, update both the environment variables and the URLs in the selected task JSON files before conversion. The converter reads start URLs directly from those files. REAL uses its own sites and can skip WebArena setup.

## Model selection

Set your key in the current shell or through a secret manager. For Claude Haiku 4.5, use the Anthropic profile.

```bash
export ANTHROPIC_API_KEY="replace-with-your-key"
export WEBAGENT_MODEL_PROFILE=claude-haiku
```

For OpenAI, replace the key placeholder and choose a model available to your account.

```bash
export WEBAGENT_MODEL_PROFILE=default
export OPENAI_API_BASE="https://api.openai.com/v1/"
export OPENAI_API_KEY="sk-..."
export WEBAGENT_MODEL_NAME="your-model-id"
```

Run `unset WEBAGENT_MODEL_NAME` before switching back to Claude. See [model profiles](my_agent/model_profiles.yaml) for local vLLM settings.

## Browser tools

The model calls these tools during a run. You can inspect the calls in a trajectory or in the ADK web UI.

| Tool | What it does | Example |
| --- | --- | --- |
| `page_description` | Reads the current page and identifies interactive elements. | Locate the order history link and the visible order rows. |
| `perform_action` | Clicks a target or fills it when given a value. | Click the order history link, then read the updated page. |
| `submit_plan` | Records a goal and proposed steps when reasoning is enabled. | Plan to open the order history, filter by status and compare dates. |
| `reflect_step` | Records progress and a proposed next action without changing the page. | Check whether the latest pending order is visible or another page is needed. |

For example, `perform_action(target="<field ID>", value="pizza")` fills a search field. A subsequent `perform_action(target="<button ID>")` clicks the search button. The agent gets both IDs from the current page description. They can change after navigation.

## Demo

### 1. Convert WebArena task 232

The agent must find the order number of the customer's most recent pending order.

```bash
python scripts/convert_configs_to_eval.py \
  --config-dir config_files/ \
  --output eval_sets/demo_task_232 \
  --task-ids "232"
```

### 2. Run the agent

```bash
python scripts/run_evaluation.py \
  --agent-module my_agent \
  --eval-file eval_sets/demo_task_232 \
  --eval-ids "task_232" \
  --trajectory-dir eval_sets/demo_task_232_trajectories \
  --output-file eval_sets/demo_task_232_trajectories/results_demo.txt
```

### 3. Validate the trajectory

```bash
python -m standalone_eval.run_eval_dir \
  --trajectories-dir eval_sets/demo_task_232_trajectories \
  --config-dir config_files \
  --return-error-types \
  --report-name validation_report.xlsx
```

Open `validation_report.xlsx` in the trajectory directory to inspect the score and error classification.

### 4. Try the interactive UI

This optional command disables URL restrictions. Use it only in an isolated browser with trusted tasks. Run it in a separate shell with the same environment, or run `unset ENABLE_URL_RESTRICTIONS` afterward.

```bash
export ENABLE_URL_RESTRICTIONS=0
adk web .
```

## Running experiments

### Build a small WebArena set

Tasks 231–233 use the same shopping site as the demo. Convert them once and reuse the file across runs.

```bash
python scripts/convert_configs_to_eval.py \
  --config-dir config_files/ \
  --output eval_sets/shopping.test.json \
  --task-ids "231,232,233"
```

For a reproducible sample across sites, run `python scripts/sample_tasks_without_program_html.py -n 10 --seed 42`. It prints IDs that exclude `program_html` checks. Pass the comma-separated numbers without brackets to `--task-ids` and verify that all required sites are available.

## Inspecting trajectories

Generate an HTML report from the saved task 232 demo without making another agent call.

```bash
python scripts/generate_trajectory_html.py \
  --trajectory-dir eval_sets/demo_task_232_trajectories \
  --output-dir eval_sets/demo_task_232_trajectories/html
```

Start with the workbook row for a failed task. Find the matching trajectory and compare the final answer with the last page observation. For task 232, check whether the agent selected the most recent **pending** order or simply copied the first order number. Add `--emit-prompt-stats` to a future run to inspect prompt sizes, or `--no-screenshots` to reduce disk usage.

## REAL benchmark

Clone the tested SDK revision into the repository root. The validator loads its task definitions and scoring code directly. Use a clean environment because an installed agisdk package can take precedence.

```bash
git clone https://github.com/agi-inc/agisdk.git agisdk
git -C agisdk checkout 97a245dcbccd3e1cf4d5ee00d5b1707942258518

python scripts/convert_agisdk_tasks_to_eval.py \
  --task-refs "v1.dashdish-2" \
  --output eval_sets/real.test.json

python scripts/run_evaluation.py \
  --agent-module my_agent \
  --eval-file eval_sets/real.test.json \
  --skip-auto-login \
  --trajectory-dir eval_sets/real_trajectories \
  --output-file eval_sets/real_trajectories/results.txt

python -m standalone_eval.agisdk.run_eval_dir \
  --trajectories-dir eval_sets/real_trajectories \
  --report-name agisdk_validation_report.xlsx
```

The agent needs access to the REAL webclone specified by the task. Keep URL restrictions enabled. For a larger run, replace the converter's `--task-refs` argument with `--task-ids-file eval_sets/sample_29_easy_agisdk_task_ids.txt`. Set `OPENAI_API_KEY` for tasks with an OpenAI judge, even when Claude drives the browser.

## Interpreting results

- WebArena checks the recorded answer, URL or page content against the original task configuration.
- REAL checks the answer and session state captured from the webclone's `/finish` endpoint before the browser closes. If `env_state` is missing, rerun the task to capture it. See the [REAL validator](standalone_eval/agisdk/README.md) for the trajectory format.
- Inspect validator errors before treating a zero as an agent failure. Use a fresh trajectory directory per experiment to avoid scoring old runs.
- Keep credentials, browser sessions, screenshots, trajectories and generated reports local. Commit reusable task definitions and sample IDs.
