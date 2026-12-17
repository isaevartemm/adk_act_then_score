#!/usr/bin/env python3
"""
Sample 100 random task IDs from config_files/ and save them to a txt file.
"""

import json
import random
from pathlib import Path

CONFIG_DIR = Path("config_files")
OUTPUT_FILE = Path("eval_sets/sample_100_task_ids.txt")
SAMPLE_SIZE = 100
SEED = 42

config_files = sorted(CONFIG_DIR.glob("*.json"))
print(f"Found {len(config_files)} config files.")

rng = random.Random(SEED)
sampled = rng.sample(config_files, min(SAMPLE_SIZE, len(config_files)))
sampled = sorted(sampled)

task_ids = []
for cf in sampled:
    with open(cf) as f:
        task_ids.append(json.load(f).get("task_id", -1))

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
with open(OUTPUT_FILE, "w") as f:
    f.write(f"seed={SEED}\n")
    f.write(f"sample_size={len(task_ids)}\n")
    f.write("task_ids:\n")
    for tid in task_ids:
        f.write(f"{tid}\n")

print(f"Saved {len(task_ids)} task IDs → {OUTPUT_FILE}")
