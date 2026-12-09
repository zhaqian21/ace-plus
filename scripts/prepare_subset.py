#!/usr/bin/env python3
"""Create reproducible fixed-seed subsets for ACE finance benchmarks."""
import argparse
import json
import os
import random


def load_jsonl(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def save_jsonl(path: str, lines):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for line in lines:
            f.write(line + "\n")


def main():
    parser = argparse.ArgumentParser(description="Sample fixed-seed finance subsets")
    parser.add_argument("--task", type=str, default="formula", choices=["formula", "finer"])
    parser.add_argument("--train_n", type=int, default=100)
    parser.add_argument("--val_n", type=int, default=30)
    parser.add_argument("--test_n", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tag", type=str, default="")
    parser.add_argument(
        "--base_config",
        type=str,
        default="./eval/finance/data/sample_config.json",
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default="./eval/finance/data/subsets",
    )
    args = parser.parse_args()

    with open(args.base_config, "r", encoding="utf-8") as f:
        base_cfg = json.load(f)

    task_cfg = base_cfg[args.task]
    rng = random.Random(args.seed)

    suffix = f"_{args.tag}" if args.tag else ""
    out_task_cfg = {}

    for split_key, count in [
        ("train_data", args.train_n),
        ("val_data", args.val_n),
        ("test_data", args.test_n),
    ]:
        src_path = task_cfg[split_key]
        lines = load_jsonl(src_path)
        if count > len(lines):
            raise ValueError(
                f"Requested {count} samples for {args.task}/{split_key}, "
                f"but only {len(lines)} available in {src_path}"
            )
        sampled = rng.sample(lines, count)
        split_name = split_key.replace("_data", "")
        out_path = os.path.join(
            args.out_dir,
            f"{args.task}_{split_name}_{count}_seed{args.seed}{suffix}.jsonl",
        )
        save_jsonl(out_path, sampled)
        out_task_cfg[split_key] = out_path.replace("\\", "/")
        print(f"[{args.task}/{split_name}] {len(lines)} -> {len(sampled)} saved to {out_path}")

    cfg_path = os.path.join(
        args.out_dir,
        f"subset_config_{args.task}_seed{args.seed}{suffix}.json",
    )
    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump({args.task: out_task_cfg}, f, indent=2, ensure_ascii=False)
    print(f"Wrote subset config: {cfg_path}")


if __name__ == "__main__":
    main()
