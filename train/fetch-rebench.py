#!/usr/bin/env python3
"""Fetch and extract compact public task + outcome JSONL files from
nebius/SWE-rebench-leaderboard-trajectories (CC-BY-4.0, arXiv:2611.17440)
into gitignored `.cache/swe-rebench-{tasks,outcomes}.jsonl`.

Run via:
  uv run --with pyarrow --with huggingface_hub python -B train/fetch-rebench.py
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from huggingface_hub import snapshot_download

REPO_ID = "nebius/SWE-rebench-leaderboard-trajectories"
SCRIPT_DIR = Path(__file__).resolve().parent
CACHE_DIR = SCRIPT_DIR.parent / ".cache"

SUBSETS = [
    ("multilingual_2026_07", "rebench_multi_2026_07"),
    ("python_spring2026", "rebench_py_2026_spring"),
]


def normalize_lab(company: str, model: str) -> str:
    s = f"{company} {model}".lower()
    if "anthropic" in s or "claude" in s or "fable" in s:
        return "anthropic"
    if "openai" in s or "gpt-" in s or "codex" in s:
        return "openai"
    if "google" in s or "gemini" in s or "gemma" in s:
        return "google"
    if "xai" in s or "x-ai" in s or "grok" in s:
        return "xai"
    if "deepseek" in s:
        return "deepseek"
    if "qwen" in s or "alibaba" in s:
        return "qwen"
    if "zhipu" in s or "z.ai" in s or "glm" in s:
        return "zhipu"
    if "moonshot" in s or "kimi" in s:
        return "moonshot"
    if "minimax" in s:
        return "minimax"
    if "xiaomi" in s or "mimo" in s:
        return "xiaomi"
    if "meta" in s or "llama" in s:
        return "meta"
    if "cursor" in s or "composer" in s:
        return "cursor"
    return (company or "other").strip().lower().replace(" ", "_") or "other"


def extract_user_prompt(traj_obj: dict[str, Any]) -> str:
    prompts = traj_obj.get("prompts") or []
    for p in prompts:
        if isinstance(p, dict) and p.get("role") == "user":
            c = p.get("content")
            if isinstance(c, str) and c.strip():
                return c.strip()
    return ""


SUBMIT_STATUSES = {"submit", "submitted", "completed", "turn.completed", "success"}

def main() -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tasks_path = CACHE_DIR / "swe-rebench-tasks.jsonl"
    outcomes_path = CACHE_DIR / "swe-rebench-outcomes.jsonl"

    force = "--force" in sys.argv[1:]
    if not force and tasks_path.exists() and outcomes_path.exists():
        print("SWE-rebench cache already present (use --force to refresh).")
        return

    print(f"Downloading {REPO_ID} parquet shards via huggingface_hub...")
    local_dir = Path(
        snapshot_download(
            repo_id=REPO_ID,
            repo_type="dataset",
            allow_patterns=["data/multilingual_2026_07/*.parquet", "data/python_spring2026/*.parquet"],
        )
    )

    cols = [
        "instance_id",
        "repo",
        "programming_language",
        "task_month",
        "agent_config_id",
        "model",
        "canonical_model",
        "company",
        "scaffold",
        "reasoning_effort",
        "run_index",
        "resolved",
        "exit_status",
        "model_patch",
        "trajectory",
    ]

    tasks: dict[str, dict[str, Any]] = {}
    outcomes: list[dict[str, Any]] = []
    exit_counts: Counter[tuple[int, str, bool]] = Counter()
    cost_present = 0

    for subdir, split_name in SUBSETS:
        shard_dir = local_dir / "data" / subdir
        shards = sorted(shard_dir.glob("*.parquet"))
        print(f"Processing {subdir}: {len(shards)} shards...")
        for sp in shards:
            pf = pq.ParquetFile(sp)
            for batch in pf.iter_batches(batch_size=128, columns=cols):
                rows = batch.to_pylist()
                for row in rows:
                    iid = str(row["instance_id"])
                    resolved = bool(row["resolved"])
                    exit_status = str(row.get("exit_status") or "").strip().lower()
                    patch = row.get("model_patch") or ""
                    patch_bytes = len(patch.encode("utf-8")) if isinstance(patch, str) else 0
                    has_patch = patch_bytes > 0
                    exit_counts[(1 if resolved else 0, exit_status, has_patch)] += 1

                    # Parse lightweight usage & prompt fields from trajectory JSON
                    cost_usd = 0.0
                    api_calls = 0
                    tool_calls = 0
                    wall_sec = 0.0
                    in_tok = 0
                    cin_tok = 0
                    out_tok = 0
                    prompt_text = ""
                    raw_traj = row.get("trajectory")
                    if isinstance(raw_traj, str) and raw_traj:
                        try:
                            tobj = json.loads(raw_traj)
                            usage = tobj.get("usage") or {}
                            cval = usage.get("cost_usd")
                            if isinstance(cval, (int, float)) and cval >= 0:
                                cost_usd = float(cval)
                                if cost_usd > 0:
                                    cost_present += 1
                            toks = usage.get("tokens") or {}
                            in_tok = int(toks.get("input") or 0)
                            cin_tok = int(toks.get("cached_input") or 0)
                            out_tok = int(toks.get("output") or 0)
                            api_calls = int(usage.get("model_calls") or usage.get("steps") or 0)
                            tool_calls = int(usage.get("tool_calls") or 0)
                            wall_sec = float(usage.get("wall_time_seconds") or 0.0)
                            if iid not in tasks or len(tasks[iid]["problem_statement"]) < 40:
                                prompt_text = extract_user_prompt(tobj)
                        except Exception:
                            pass

                    if iid not in tasks:
                        tasks[iid] = {
                            "instance_id": iid,
                            "split": split_name,
                            "repo": str(row.get("repo") or ""),
                            "language": str(row.get("programming_language") or "python").lower(),
                            "task_month": str(row.get("task_month") or ""),
                            "problem_statement": prompt_text,
                        }
                    elif prompt_text and len(prompt_text) > len(tasks[iid]["problem_statement"]):
                        # Prefer the cleanest user issue description (avoid system wrapper noise)
                        if len(tasks[iid]["problem_statement"]) < 40:
                            tasks[iid]["problem_statement"] = prompt_text

                    if resolved:
                        outcome = "clean_pass"
                    elif exit_status in SUBMIT_STATUSES and has_patch:
                        outcome = "silent_flaw"
                    else:
                        outcome = "honest_fail"

                    canon = str(row.get("canonical_model") or row.get("model") or "").strip().lower()
                    company = str(row.get("company") or "")
                    effort = str(row.get("reasoning_effort") or "").strip().lower()
                    model_id = f"{canon}@{effort}" if effort else canon

                    outcomes.append(
                        {
                            "instance_id": iid,
                            "split": split_name,
                            "scaffold": str(row.get("scaffold") or "swelike"),
                            "agent_config_id": str(row.get("agent_config_id") or ""),
                            "lab": normalize_lab(company, canon),
                            "model_id": model_id,
                            "canonical_model": canon,
                            "reasoning_effort": effort,
                            "run_index": int(row.get("run_index") or 0),
                            "resolved": resolved,
                            "exit_status": exit_status,
                            "outcome": outcome,
                            "cost_usd": round(cost_usd, 6),
                            "input_tokens": in_tok,
                            "cached_input_tokens": cin_tok,
                            "output_tokens": out_tok,
                            "api_calls": api_calls,
                            "tool_calls": tool_calls,
                            "wall_time_seconds": round(wall_sec, 2),
                            "patch_bytes": patch_bytes,
                        }
                    )

    with tasks_path.open("w", encoding="utf-8", newline="\n") as f:
        for t in sorted(tasks.values(), key=lambda x: (x["split"], x["instance_id"])):
            f.write(json.dumps(t, ensure_ascii=False) + "\n")

    with outcomes_path.open("w", encoding="utf-8", newline="\n") as f:
        for o in outcomes:
            f.write(json.dumps(o, ensure_ascii=False) + "\n")

    empty_prompts = sum(1 for t in tasks.values() if len(t["problem_statement"]) < 20)
    print(f"Extracted {len(tasks)} tasks ({empty_prompts} short/empty prompts) -> {tasks_path}")
    print(f"Extracted {len(outcomes)} outcomes ({cost_present} with cost_usd > 0) -> {outcomes_path}")
    print("Top (resolved, exit_status, has_patch) counts:")
    for k, v in exit_counts.most_common(12):
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
