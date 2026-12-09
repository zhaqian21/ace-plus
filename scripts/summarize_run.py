#!/usr/bin/env python3
"""Summarize ACE run accuracy, playbook size, and exact token usage."""
import argparse
import glob
import json
import os
from collections import defaultdict
import tiktoken


def count_tokens(text: str) -> int:
    try:
        enc = tiktoken.get_encoding("cl100k_base")
        return len(enc.encode(text))
    except Exception:
        return len(text) // 4


def main():
    parser = argparse.ArgumentParser(description="Summarize ACE experiment run")
    parser.add_argument("--run_dir", type=str, required=True, help="Path to ace_run_* directory")
    args = parser.parse_args()

    run_dir = args.run_dir
    if not os.path.isdir(run_dir):
        raise FileNotFoundError(f"Run directory not found: {run_dir}")

    print("=" * 64)
    print(f"ACE RUN SUMMARY: {run_dir}")
    print("=" * 64)

    # 1. Summarize JSON result files
    for fname in ["run_results.json", "train_results.json", "test_results.json", "final_results.json"]:
        fpath = os.path.join(run_dir, fname)
        if os.path.exists(fpath):
            with open(fpath, "r", encoding="utf-8") as f:
                data = json.load(f)
            print(f"\n--- {fname} ---")
            for k in [
                "initial_test_accuracy",
                "final_test_accuracy",
                "best_val_accuracy",
                "test_accuracy",
                "accuracy",
            ]:
                if k in data:
                    print(f"  {k}: {data[k]}")
            for sub in ["initial_test_results", "final_test_results", "test_results"]:
                if isinstance(data.get(sub), dict) and "accuracy" in data[sub]:
                    r = data[sub]
                    print(f"  {sub}: acc={r.get('accuracy'):.4f} ({r.get('correct')}/{r.get('total')})")

    # 2. Summarize Playbook size
    pb_path = os.path.join(run_dir, "best_playbook.txt")
    if os.path.exists(pb_path):
        with open(pb_path, "r", encoding="utf-8") as f:
            pb = f.read()
        bullet_lines = [ln for ln in pb.splitlines() if ln.strip().startswith("[")]
        print(f"\n--- best_playbook.txt ---")
        print(f"  Bullets: {len(bullet_lines)} | Chars: {len(pb)} | Est. Tokens: {count_tokens(pb)}")

    # 3. Summarize Token Usage from detailed_llm_logs
    log_dir = os.path.join(run_dir, "detailed_llm_logs")
    role_stats = defaultdict(lambda: {"calls": 0, "prompt": 0, "completion": 0})
    total_calls = 0
    total_prompt = 0
    total_completion = 0

    if os.path.isdir(log_dir):
        for jf in glob.glob(os.path.join(log_dir, "*.json")):
            try:
                with open(jf, "r", encoding="utf-8") as f:
                    entry = json.load(f)
            except Exception:
                continue
            role = entry.get("role", "unknown")
            pt = int(entry.get("prompt_num_tokens") or 0)
            ct = int(entry.get("response_num_tokens") or 0)
            role_stats[role]["calls"] += 1
            role_stats[role]["prompt"] += pt
            role_stats[role]["completion"] += ct
            total_calls += 1
            total_prompt += pt
            total_completion += ct

    total_tokens = total_prompt + total_completion
    print(f"\n--- Token Usage ({total_calls} logged API calls) ---")
    for role, st in sorted(role_stats.items()):
        rt = st["prompt"] + st["completion"]
        print(
            f"  {role:12s}: calls={st['calls']:4d} | prompt={st['prompt']:9,d} | "
            f"completion={st['completion']:8,d} | total={rt:9,d}"
        )
    print(
        f"  {'TOTAL':12s}: calls={total_calls:4d} | prompt={total_prompt:9,d} | "
        f"completion={total_completion:8,d} | total={total_tokens:9,d} ({total_tokens / 1e6:.3f}M)"
    )
    print("=" * 64)


if __name__ == "__main__":
    main()
