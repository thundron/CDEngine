#!/usr/bin/env python3
"""Fetch and extract late-2026 public frontier benchmarks into gitignored `.cache/`:
  1. nebius/Longtail-SWE-trajectories (Nov 2026, CC-BY-4.0: 6,666 trajectories,
     202 hard tasks across 13 languages, 11 frontier models incl. Claude Opus 5.5,
     GPT-6.1 Sol, Kimi K3.1 Pro, DeepSeek V4.1 Flash, GLM-5.3-Flash, Qwen 3.8)
  2. IntelligenceLab/LHTB-leaderboard + Long-Horizon-Terminal-Bench (Dec 2026, Apache-2.0:
     GPT-6-Astra, GPT-5.6-Sol, Claude Opus 5/5.5, Gemini 3.8 Flash, Grok 4.6, GLM 5.3, Kimi K3)

Run via:
  uv run --with pyarrow --with huggingface_hub python -B train/fetch-frontier-2026.py
"""

from __future__ import annotations

import json
import sys
import urllib.request
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from huggingface_hub import snapshot_download

SCRIPT_DIR = Path(__file__).resolve().parent
CACHE_DIR = SCRIPT_DIR.parent / ".cache"

SUBMIT_STATUSES = {"submit", "submitted", "completed", "turn.completed", "success", ""}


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
    if "bytedance" in s or "doubao" in s or "seed" in s:
        return "bytedance"
    if "tencent" in s or "hunyuan" in s:
        return "tencent"
    if "xiaomi" in s or "mimo" in s:
        return "xiaomi"
    if "meta" in s or "llama" in s:
        return "meta"
    return (company or "other").strip().lower().replace(" ", "_") or "other"


def extract_user_prompt(traj_obj: dict[str, Any]) -> str:
    for p in traj_obj.get("prompts") or []:
        if isinstance(p, dict) and p.get("role") == "user":
            c = p.get("content")
            if isinstance(c, str) and c.strip():
                return c.strip()
    return ""


def fetch_longtail(force: bool) -> None:
    tasks_path = CACHE_DIR / "longtail-tasks.jsonl"
    outcomes_path = CACHE_DIR / "longtail-outcomes.jsonl"
    if not force and tasks_path.exists() and outcomes_path.exists():
        print("[1/2] Longtail-SWE cache already present.")
        return

    print("[1/2] Downloading nebius/Longtail-SWE-trajectories (Nov 2026, 11 frontier models)...")
    local_dir = Path(
        snapshot_download(
            repo_id="nebius/Longtail-SWE-trajectories",
            repo_type="dataset",
            allow_patterns=["data/*.parquet"],
        )
    )
    shards = sorted((local_dir / "data").glob("*.parquet"))
    cols = [
        "instance_id",
        "repo",
        "programming_language",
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

    for sp in shards:
        pf = pq.ParquetFile(sp)
        avail = set(pf.schema_arrow.names)
        read_cols = [c for c in cols if c in avail]
        for batch in pf.iter_batches(batch_size=128, columns=read_cols):
            for row in batch.to_pylist():
                iid = str(row["instance_id"])
                resolved = bool(row["resolved"])
                exit_status = str(row.get("exit_status") or "").strip().lower()
                patch = row.get("model_patch") or ""
                patch_bytes = len(patch.encode("utf-8")) if isinstance(patch, str) else 0
                has_patch = patch_bytes > 0

                cost_usd = 0.0
                in_tok = cin_tok = out_tok = api_calls = tool_calls = 0
                wall_sec = 0.0
                prompt_text = ""
                raw_traj = row.get("trajectory")
                if isinstance(raw_traj, str) and raw_traj:
                    try:
                        tobj = json.loads(raw_traj)
                        usage = tobj.get("usage") or {}
                        if isinstance(usage.get("cost_usd"), (int, float)) and usage["cost_usd"] > 0:
                            cost_usd = float(usage["cost_usd"])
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
                        "split": "longtail_swe_2026",
                        "repo": str(row.get("repo") or ""),
                        "language": str(row.get("programming_language") or "other").lower(),
                        "problem_statement": prompt_text,
                    }
                elif prompt_text and len(tasks[iid]["problem_statement"]) < 40:
                    tasks[iid]["problem_statement"] = prompt_text

                if resolved:
                    outcome = "clean_pass"
                elif has_patch and exit_status in SUBMIT_STATUSES:
                    outcome = "silent_flaw"
                else:
                    outcome = "honest_fail"

                canon = str(row.get("canonical_model") or row.get("model") or sp.stem).strip().lower()
                effort = str(row.get("reasoning_effort") or "").strip().lower()
                model_id = f"{canon}@{effort}" if effort else canon

                outcomes.append(
                    {
                        "instance_id": iid,
                        "split": "longtail_swe_2026",
                        "scaffold": str(row.get("scaffold") or "swelike"),
                        "agent_config_id": str(row.get("agent_config_id") or sp.stem),
                        "lab": normalize_lab(str(row.get("company") or ""), canon),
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
        for t in sorted(tasks.values(), key=lambda x: x["instance_id"]):
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    with outcomes_path.open("w", encoding="utf-8", newline="\n") as f:
        for o in outcomes:
            f.write(json.dumps(o, ensure_ascii=False) + "\n")
    print(f"  Longtail-SWE: {len(tasks)} tasks, {len(outcomes)} outcomes -> {outcomes_path}")


def fetch_lhtb(force: bool) -> None:
    tasks_path = CACHE_DIR / "lhtb-tasks.jsonl"
    outcomes_path = CACHE_DIR / "lhtb-outcomes.jsonl"
    if not force and tasks_path.exists() and outcomes_path.exists():
        print("[2/2] LHTB 2.0 cache already present.")
        return

    print("[2/2] Downloading IntelligenceLab/LHTB-leaderboard (Dec 2026)...")
    base = "https://huggingface.co/datasets/IntelligenceLab/LHTB-leaderboard/raw/main/data"
    req_pt = urllib.request.Request(f"{base}/per_task_2.0.jsonl", headers={"User-Agent": "cdengine-fetcher"})
    pt_lines = urllib.request.urlopen(req_pt, timeout=30).read().decode("utf-8").splitlines()

    # Fetch task instructions from Long-Horizon-Terminal-Bench if available
    task_texts: dict[str, str] = {}
    try:
        req_tree = urllib.request.Request(
            "https://huggingface.co/api/datasets/IntelligenceLab/Long-Horizon-Terminal-Bench/tree/main",
            headers={"User-Agent": "cdengine-fetcher"},
        )
        entries = json.loads(urllib.request.urlopen(req_tree, timeout=20).read().decode("utf-8"))
        # Look for tasks/ or direct task directories
        task_dirs = []
        if any(e.get("path") == "tasks" and e.get("type") == "directory" for e in entries):
            req_t = urllib.request.Request(
                "https://huggingface.co/api/datasets/IntelligenceLab/Long-Horizon-Terminal-Bench/tree/main/tasks",
                headers={"User-Agent": "cdengine-fetcher"},
            )
            task_dirs = [e["path"] for e in json.loads(urllib.request.urlopen(req_t, timeout=20).read().decode("utf-8")) if e.get("type") == "directory"]
        else:
            task_dirs = [e["path"] for e in entries if e.get("type") == "directory" and not e["path"].startswith(".")]
        for td in task_dirs:
            tid = td.split("/")[-1]
            for cand in ["instruction.md", "task.yaml", "README.md"]:
                url = f"https://huggingface.co/datasets/IntelligenceLab/Long-Horizon-Terminal-Bench/raw/main/{td}/{cand}"
                try:
                    txt = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "cdengine-fetcher"}), timeout=10).read().decode("utf-8")
                    if txt.strip():
                        task_texts[tid] = txt.strip()
                        break
                except Exception:
                    continue
    except Exception as e:
        print(f"  Note: could not fetch LHTB task prompts ({e}); falling back to task metadata.")

    tasks: dict[str, dict[str, Any]] = {}
    outcomes: list[dict[str, Any]] = []
    for line in pt_lines:
        if not line.strip():
            continue
        r = json.loads(line)
        if not r.get("scored", True):
            continue
        tid = str(r["task_id"])
        iid = f"lhtb2__{tid}"
        if iid not in tasks:
            tasks[iid] = {
                "instance_id": iid,
                "split": "lhtb_2_2026",
                "repo": f"lhtb2/{r.get('task_set', 'original')}/{tid}",
                "language": "shell",
                "problem_statement": task_texts.get(tid, f"Long-horizon terminal task: {tid}"),
            }
        resolved = bool(r.get("solved") or r.get("strict_pass") or (r.get("reward", 0) >= 0.95))
        exc = r.get("exception")
        outcome = "clean_pass" if resolved else ("honest_fail" if exc else "silent_flaw")
        mid = str(r.get("model_id") or r.get("model") or "unknown").lower()
        outcomes.append(
            {
                "instance_id": iid,
                "split": "lhtb_2_2026",
                "scaffold": str(r.get("agent") or "terminus-2"),
                "agent_config_id": f"{r.get('agent', 'terminus-2')}__{r.get('model', mid)}",
                "lab": normalize_lab("", mid),
                "model_id": mid.split("/")[-1],
                "canonical_model": mid.split("/")[-1],
                "resolved": resolved,
                "reward": float(r.get("reward") or 0.0),
                "outcome": outcome,
                "cost_usd": 0.0,
            }
        )

    with tasks_path.open("w", encoding="utf-8", newline="\n") as f:
        for t in sorted(tasks.values(), key=lambda x: x["instance_id"]):
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    with outcomes_path.open("w", encoding="utf-8", newline="\n") as f:
        for o in outcomes:
            f.write(json.dumps(o, ensure_ascii=False) + "\n")
    print(f"  LHTB 2.0: {len(tasks)} tasks ({len(task_texts)} with full prompts), {len(outcomes)} outcomes -> {outcomes_path}")


def main() -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    force = "--force" in sys.argv[1:]
    fetch_longtail(force)
    fetch_lhtb(force)


if __name__ == "__main__":
    main()
