#!/usr/bin/env python3
"""One-command 5-sample end-to-end smoke test runner for ACE-Plus PR validation."""
import argparse
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description="Run 5-sample ACE-Plus smoke test")
    parser.add_argument("--task", choices=["formula", "finer"], default="formula")
    parser.add_argument("--api_provider", default="longcat")
    parser.add_argument("--model", default="LongCat-2.5")
    parser.add_argument("--max_tokens", type=int, default=2048)
    args = parser.parse_args()

    cfg = f"./eval/finance/data/subsets/subset_config_{args.task}_seed42_smoke.json"
    save_path = f"./results/smoke_{args.task}_pr_check"
    cmd = [
        sys.executable, "-m", "eval.finance.run",
        "--task_name", args.task,
        "--mode", "offline",
        "--api_provider", args.api_provider,
        "--generator_model", args.model,
        "--reflector_model", args.model,
        "--curator_model", args.model,
        "--config_path", cfg,
        "--num_epochs", "1",
        "--batch_size", "5",
        "--eval_steps", "5",
        "--save_steps", "5",
        "--max_num_rounds", "1",
        "--max_tokens", str(args.max_tokens),
        "--playbook_token_budget", "12000",
        "--test_workers", "5",
        "--save_path", save_path,
    ]
    print("Running:", " ".join(cmd))
    raise SystemExit(subprocess.call(cmd))


if __name__ == "__main__":
    main()
