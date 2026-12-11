#!/usr/bin/env python3
"""Sweep Top-K and Hybrid Q-value retrieval hyperparameters on 30 Val samples."""
import argparse
import json
import os
import time
from eval.finance.data_processor import DataProcessor
from ace.core.generator import Generator
from ace.core.retriever import PlaybookRetriever
from utils import initialize_clients, evaluate_test_set


DEFAULT_PATHS = {
    "finer": (
        "./eval/finance/data/subsets/finer_val_30_seed42.jsonl",
        "./results/finer_longcat25_seed42/ace_run_20261209_153950_finer_offline/best_playbook.txt",
    ),
    "formula": (
        "./eval/finance/data/subsets/formula_val_30_seed42.jsonl",
        "./results/formula_longcat25_seed42/ace_run_20261209_132017_formula_offline/best_playbook.txt",
    ),
}


def main():
    parser = argparse.ArgumentParser(description="Sweep retrieval k on 30 Val samples")
    parser.add_argument("--task", choices=["finer", "formula"], default="finer")
    args = parser.parse_args()

    val_path, pb_path = DEFAULT_PATHS[args.task]
    raw = [json.loads(l) for l in open(val_path, encoding="utf-8") if l.strip()]
    dp = DataProcessor(args.task)
    val_samples = dp.process_task_data(raw)
    playbook = open(pb_path, encoding="utf-8").read()

    gen_client, _, _ = initialize_clients("longcat")

    # Pre-load embedding model once and reuse across configs
    base_retriever = PlaybookRetriever(top_k=10, mode="semantic")

    configs = [
        ("Baseline (k=0)", "", None),
        ("Full ACE (k=102)", playbook, None),
        ("Semantic k=5", playbook, ("semantic", 5, 5)),
        ("Semantic k=10", playbook, ("semantic", 10, 10)),
        ("Semantic k=15", playbook, ("semantic", 15, 15)),
        ("Semantic k=20", playbook, ("semantic", 20, 20)),
        ("Hybrid+Q k=5 (cand=15)", playbook, ("hybrid", 5, 15)),
        ("Hybrid+Q k=10 (cand=20)", playbook, ("hybrid", 10, 20)),
        ("Hybrid+Q k=15 (cand=30)", playbook, ("hybrid", 15, 30)),
        ("Hybrid+Q k=20 (cand=40)", playbook, ("hybrid", 20, 40)),
    ]

    summary = []
    for name, pb, r_cfg in configs:
        if r_cfg is not None:
            mode, k, cand_k = r_cfg
            base_retriever.mode = mode
            base_retriever.top_k = k
            base_retriever.candidate_k = cand_k
            ret = base_retriever
        else:
            ret = None

        gen = Generator(gen_client, "longcat", "LongCat-2.5", max_tokens=2048, retriever=ret)
        out_root = f"./results/val_sweep_{args.task}"
        log_dir = f"{out_root}/{name.replace(' ', '_').replace('(', '').replace(')', '').replace('=', '').replace('+', '_')}"
        os.makedirs(log_dir, exist_ok=True)
        t0 = time.time()
        res, _ = evaluate_test_set(
            dp, gen, pb, val_samples,
            max_tokens=2048, log_dir=log_dir, max_workers=30, use_json_mode=False
        )
        elapsed = time.time() - t0
        # Count tokens from log_dir
        tot_tok = 0
        for fn in os.listdir(log_dir):
            if fn.endswith(".json"):
                try:
                    d = json.load(open(os.path.join(log_dir, fn), encoding="utf-8"))
                    tot_tok += (d.get("prompt_num_tokens") or 0) + (d.get("response_num_tokens") or 0)
                except Exception:
                    pass
        row = {
            "config": name,
            "tag_acc": round(res["accuracy"] * 100, 2),
            "exact_4_4": f"{res['correct']}/{res['total']}",
            "no_answer": res.get("no_answer", 0),
            "tokens_k": round(tot_tok / 1000, 1),
            "sec": round(elapsed, 1),
        }
        summary.append(row)
        print(f"==> {name:24s} | TagAcc={row['tag_acc']:5.2f}% | Exact={row['exact_4_4']:5s} | tok={row['tokens_k']:6.1f}K | {row['sec']:4.1f}s")

    print("\n" + "=" * 78)
    print(f"{args.task.upper()} 30-VAL RETRIEVAL HYPERPARAMETER SWEEP SUMMARY")
    print("=" * 78)
    for row in summary:
        print(f"{row['config']:24s} | Acc={row['tag_acc']:5.2f}% | Exact={row['exact_4_4']:5s} | no_ans={row['no_answer']} | tok={row['tokens_k']:6.1f}K | {row['sec']:4.1f}s")
    os.makedirs(f"./results/val_sweep_{args.task}", exist_ok=True)
    json.dump(summary, open(f"./results/val_sweep_{args.task}/sweep_summary.json", "w", encoding="utf-8"), indent=2)


if __name__ == "__main__":
    main()
