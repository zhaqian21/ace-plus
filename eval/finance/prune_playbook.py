#!/usr/bin/env python3
"""
Post-hoc counterfactual pruning of a trained ACE playbook (finance tasks).

Pipeline (each phase is cached under --save_path so the run can be resumed):

Checkpointing: every finished API call is appended to <save_path>/call_cache.jsonl
(keyed by playbook hash + question hash) and each valuation wave's plan is
saved before it runs, so a killed run resumes without repeating finished
calls. Concurrency adapts to rate limits (AIMD, see eval/finance/resumable.py).

1. Valuation pool: held-out questions (default: Formula val pool) with any
   question that also appears in --exclude_data (train / test) removed.
2. Full baseline: generator + full playbook on every pool question (cached
   per-question correctness).
3. UCB-guided leave-out valuation (see ace/core/rule_valuation.py): in each
   wave, select disjoint groups of ~sqrt(M) bullets, remove each group, and
   re-evaluate on a random batch of pool questions. The accuracy drop vs. the
   cached full baseline becomes the reward for every bullet in the group.
4. Build pruned playbooks:
     low_lcb   remove the lowest-LCB fraction       (the method)
     high_lcb  remove the highest-LCB fraction      (control: should hurt)
     random    remove a random fraction             (control)
     counts    remove harmful>helpful or untagged   (naive counter baseline)
5. Evaluate every variant (and the full playbook) on the test set and report
   accuracy, playbook tokens, and paired bootstrap 95% CIs vs. full.

Example:
    python -m eval.finance.prune_playbook \
        --task_name formula --api_provider longcat --model LongCat-2.5 \
        --playbook_path results/formula_longcat25_seed42/<run>/best_playbook.txt \
        --save_path results/pruning_longcat_formula
"""
import argparse
import json
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Sequence, Tuple

from .data_processor import DataProcessor, load_data
from .resumable import AdaptiveConcurrencyLimiter, CallCache, RateLimitAwareClient, text_hash

from ace.core.generator import Generator
from ace.core.rule_valuation import (
    PlaybookRuleSet,
    UCBRuleValuator,
    leave_out_reward,
    paired_bootstrap_ci,
    select_prune_ids,
)
from utils import count_tokens, evaluate_single_test_sample, initialize_clients

DEFAULT_DATA = {
    "formula": {
        "val_data": ["./eval/finance/data/formula_val_subset_300.jsonl"],
        "exclude_data": [
            "./eval/finance/data/formula_test.jsonl",
            "./eval/finance/data/formula_train_subset_500.jsonl",
        ],
        "test_data": "./eval/finance/data/formula_test.jsonl",
    },
    "finer": {
        "val_data": ["./eval/finance/data/finer_val_batched_500_samples.jsonl"],
        "exclude_data": [
            "./eval/finance/data/finer_test_subset_006_seed42.jsonl",
            "./eval/finance/data/finer_train_batched_1000_samples.jsonl",
        ],
        "test_data": "./eval/finance/data/finer_test_subset_006_seed42.jsonl",
    },
}

ALL_VARIANTS = ["full", "low_lcb", "high_lcb", "random", "counts"]


def parse_args():
    p = argparse.ArgumentParser(description="Post-hoc counterfactual pruning of an ACE playbook")
    p.add_argument("--task_name", required=True, choices=sorted(DEFAULT_DATA))
    p.add_argument("--api_provider", default="longcat",
                   choices=["sambanova", "together", "openai", "commonstack", "longcat"])
    p.add_argument("--model", required=True, help="Generator model name")
    p.add_argument("--playbook_path", required=True)
    p.add_argument("--save_path", required=True)
    p.add_argument("--val_data", nargs="*", default=None, help="Valuation pool JSONL file(s)")
    p.add_argument("--exclude_data", nargs="*", default=None,
                   help="JSONL files whose questions must not appear in the valuation pool")
    p.add_argument("--test_data", default=None)
    p.add_argument("--max_pool", type=int, default=0, help="Cap the valuation pool size (0 = all)")
    p.add_argument("--max_test", type=int, default=0, help="Cap the test set size (0 = all, for smoke tests)")
    # Valuation
    p.add_argument("--waves", type=int, default=15, help="Number of valuation waves")
    p.add_argument("--groups_per_wave", type=int, default=4, help="Disjoint leave-out groups per wave")
    p.add_argument("--batch_per_group", type=int, default=20, help="Pool questions per leave-out probe")
    p.add_argument("--group_size", type=int, default=0, help="Rules per group (0 = floor(sqrt(M)))")
    p.add_argument("--beta", type=float, default=0.2, help="UCB exploration coefficient")
    p.add_argument("--alpha", type=float, default=0.2, help="EMA step size")
    # Pruning / evaluation
    p.add_argument("--prune_frac", type=float, default=1 / 3)
    p.add_argument("--variants", nargs="*", default=ALL_VARIANTS, choices=ALL_VARIANTS)
    p.add_argument("--skip_test", action="store_true", help="Stop after valuation and pruned playbooks")
    p.add_argument("--workers", type=int, default=64,
                   help="Maximum concurrent API requests (adaptive limiter upper bound)")
    p.add_argument("--min_workers", type=int, default=8,
                   help="Lower bound the adaptive limiter may shrink to on rate limits")
    p.add_argument("--max_tokens", type=int, default=4096)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _dump(path: str, obj) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def _load(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _question_key(sample: Dict) -> str:
    return (sample.get("context") or "").strip()


def build_pool(task: str, val_files: Sequence[str], exclude_files: Sequence[str], max_pool: int, seed: int):
    """Held-out valuation pool, deduplicated and disjoint from exclude files."""
    excluded = set()
    for path in exclude_files:
        excluded.update(_question_key(r) for r in load_data(path))
    seen, raw = set(), []
    for path in val_files:
        for r in load_data(path):
            key = _question_key(r)
            if key and key not in excluded and key not in seen:
                seen.add(key)
                raw.append(r)
    if max_pool and len(raw) > max_pool:
        raw = random.Random(seed).sample(raw, max_pool)
    return DataProcessor(task).process_task_data(raw)


def evaluate_jobs(jobs: List[Tuple[str, int, Dict, str]], generator, processor, max_tokens, workers,
                  cache: CallCache, limiter: AdaptiveConcurrencyLimiter = None) -> Dict[Tuple[str, int], bool]:
    """
    Evaluate (job_key, index, sample, playbook) tuples in parallel.

    Results already in ``cache`` are reused without an API call; every new
    result is written to the cache as soon as it finishes. Failed calls are
    retried once; a sample that still fails counts as wrong and is *not*
    cached, so it is retried on the next run.
    """
    results: Dict[Tuple[str, int], bool] = {}
    pb_hashes: Dict[int, str] = {}
    todo = []
    for job in jobs:
        key, idx, sample, playbook = job
        pb_h = pb_hashes.setdefault(id(playbook), text_hash(playbook))
        ck = CallCache.make_key(pb_h, text_hash(sample["question"] + "\n" + sample.get("context", "")))
        cached = cache.get(ck)
        if cached is not None:
            results[(key, idx)] = cached
        else:
            todo.append((job, ck))
    if len(todo) < len(jobs):
        print(f"  [cache] reused {len(jobs) - len(todo)}/{len(jobs)} results, {len(todo)} calls to run")
    if not todo:
        return results

    def run(item):
        (key, idx, sample, playbook), ck = item
        args = (idx, sample, generator, playbook, max_tokens, None, False)
        for _ in range(2):
            res, err = evaluate_single_test_sample(args, processor)
            if res is not None:
                ok = bool(res["is_correct"])
                cache.put(ck, ok)
                return (key, idx), ok
            print(err)
        return (key, idx), False

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(run, item) for item in todo]
        for done, fut in enumerate(as_completed(futures), 1):
            k, ok = fut.result()
            results[k] = ok
            if done % 100 == 0:
                extra = ""
                if limiter is not None:
                    s = limiter.snapshot()
                    extra = f" (concurrency={s['limit']}, rate_limited={s['rate_limited']})"
                print(f"  ... {done}/{len(todo)} calls done{extra}")
    return results


# ---------------------------------------------------------------------------
# Phases
# ---------------------------------------------------------------------------

def phase_full_baseline(save, pool, playbook, generator, processor, args, cache, limiter) -> List[bool]:
    path = os.path.join(save, "valuation_full_baseline.json")
    if os.path.exists(path):
        cached = _load(path)
        if cached.get("pool_size") == len(pool):
            print(f"[baseline] loaded cached full baseline ({cached['accuracy']:.4f})")
            return cached["correct"]
    print(f"[baseline] full playbook on {len(pool)} pool questions")
    res = evaluate_jobs([("full", i, s, playbook) for i, s in enumerate(pool)],
                        generator, processor, args.max_tokens, args.workers, cache, limiter)
    correct = [res[("full", i)] for i in range(len(pool))]
    acc = sum(correct) / len(correct)
    _dump(path, {"pool_size": len(pool), "accuracy": acc, "correct": correct})
    print(f"[baseline] pool accuracy = {acc:.4f}")
    return correct


def _wave_plan(save, wave, valuator, group_size, pool_size, args):
    """
    Load or create the plan (groups + question batches) for one wave.

    The plan is written before any call of the wave runs, so a run that is
    killed mid-wave resumes with the same groups and batches and the call
    cache covers the probes that already finished.
    """
    plan_dir = os.path.join(save, "valuation_plans")
    os.makedirs(plan_dir, exist_ok=True)
    path = os.path.join(plan_dir, f"wave_{wave:03d}.json")
    if os.path.exists(path):
        return _load(path)["probes"]
    groups = valuator.select_groups(group_size, args.groups_per_wave)
    probes = []
    for g, group in enumerate(groups):
        rng = random.Random(f"{args.seed}-wave{wave}-group{g}")
        batch = rng.sample(range(pool_size), min(args.batch_per_group, pool_size))
        probes.append({"group_idx": g, "group": group, "batch": batch})
    _dump(path, {"wave": wave, "probes": probes})
    return probes


def phase_valuation(save, pool, full_correct, ruleset, generator, processor, args, cache, limiter) -> UCBRuleValuator:
    ids = ruleset.bullet_ids
    valuator = UCBRuleValuator(ids, beta=args.beta, alpha=args.alpha, seed=args.seed)
    group_size = args.group_size or UCBRuleValuator.default_group_size(len(ids))
    log_path = os.path.join(save, "valuation_log.jsonl")

    # Resume: replay logged probes in order (a wave is logged only when complete).
    done_waves = 0
    if os.path.exists(log_path):
        with open(log_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                valuator.update(rec["group"], rec["reward"])
                done_waves = max(done_waves, rec["wave"] + 1)
        print(f"[valuation] resumed {done_waves} waves from log")

    print(f"[valuation] M={len(ids)} rules, group_size={group_size}, "
          f"{args.groups_per_wave} groups x {args.batch_per_group} questions per wave, {args.waves} waves")
    for wave in range(done_waves, args.waves):
        t0 = time.time()
        plan = _wave_plan(save, wave, valuator, group_size, len(pool), args)
        probes = [(p["group_idx"], p["group"], p["batch"]) for p in plan]
        jobs = []
        for g, group, batch in probes:
            sub_playbook = ruleset.render(exclude=group)
            jobs.extend((f"w{wave}g{g}", i, pool[i], sub_playbook) for i in batch)
        res = evaluate_jobs(jobs, generator, processor, args.max_tokens, args.workers, cache, limiter)

        with open(log_path, "a", encoding="utf-8") as f:
            for g, group, batch in probes:
                sub = [res[(f"w{wave}g{g}", i)] for i in batch]
                full = [full_correct[i] for i in batch]
                reward, delta = leave_out_reward(full, sub)
                valuator.update(group, reward)
                f.write(json.dumps({"wave": wave, "group_idx": g, "group": group, "batch": batch,
                                    "full_acc": sum(full) / len(full), "sub_acc": sum(sub) / len(sub),
                                    "delta": delta, "reward": reward}) + "\n")
        _dump(os.path.join(save, "rule_values.json"), valuator.to_dict())
        pulls = [valuator.stats[r].n for r in ids]
        print(f"[valuation] wave {wave + 1}/{args.waves} done in {time.time() - t0:.0f}s "
              f"(pulls/rule min={min(pulls)} max={max(pulls)})")

    _dump(os.path.join(save, "rule_values.json"), valuator.to_dict())
    return valuator


def phase_build_variants(save, ruleset, valuator, args) -> Dict[str, Dict]:
    ranking = valuator.ranking()
    removed = {
        "full": [],
        "low_lcb": select_prune_ids(ranking, args.prune_frac, "low"),
        "high_lcb": select_prune_ids(ranking, args.prune_frac, "high"),
        "random": select_prune_ids(ranking, args.prune_frac, "random", seed=args.seed),
        "counts": ruleset.counter_pruned_ids(),
    }
    out_dir = os.path.join(save, "playbooks")
    os.makedirs(out_dir, exist_ok=True)
    variants = {}
    for name in args.variants:
        text = ruleset.render(exclude=removed[name])
        path = os.path.join(out_dir, f"{name}.txt")
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
        variants[name] = {
            "path": path,
            "removed": removed[name],
            "num_rules": len(ruleset.bullet_ids) - len(removed[name]),
            "tokens": count_tokens(text),
            "text": text,
        }
        print(f"[variants] {name:9s} rules={variants[name]['num_rules']:3d} tokens={variants[name]['tokens']}")
    return variants


def phase_test(save, test, variants, generator, processor, args, cache, limiter) -> Dict:
    cache_dir = os.path.join(save, "test_results")
    os.makedirs(cache_dir, exist_ok=True)
    per_item: Dict[str, List[bool]] = {}
    pending = []
    for name, v in variants.items():
        path = os.path.join(cache_dir, f"{name}.json")
        if os.path.exists(path):
            cached = _load(path)
            if cached.get("n") == len(test) and cached.get("tokens") == v["tokens"]:
                per_item[name] = cached["correct"]
                print(f"[test] loaded cached {name}: {sum(cached['correct'])}/{len(test)}")
                continue
        pending.append(name)

    for name in pending:
        # One variant at a time: its per-variant file is saved as soon as it
        # finishes, and the call cache covers partially finished variants.
        jobs = [(name, i, s, variants[name]["text"]) for i, s in enumerate(test)]
        print(f"[test] evaluating {name} on {len(test)} questions")
        res = evaluate_jobs(jobs, generator, processor, args.max_tokens, args.workers, cache, limiter)
        correct = [res[(name, i)] for i in range(len(test))]
        per_item[name] = correct
        _dump(os.path.join(cache_dir, f"{name}.json"),
              {"n": len(test), "tokens": variants[name]["tokens"], "correct": correct})

    summary = {"n_test": len(test), "variants": {}}
    full_tokens = variants["full"]["tokens"] if "full" in variants else None
    for name, v in variants.items():
        correct = per_item[name]
        entry = {
            "accuracy": sum(correct) / len(correct),
            "correct": sum(correct),
            "num_rules": v["num_rules"],
            "tokens": v["tokens"],
            "token_reduction_vs_full": (1 - v["tokens"] / full_tokens) if full_tokens else None,
        }
        if "full" in per_item and name != "full":
            entry["vs_full"] = paired_bootstrap_ci(correct, per_item["full"], seed=args.seed)
        summary["variants"][name] = entry
    return summary


def write_report(save, summary, meta) -> None:
    summary = {**meta, **summary}
    _dump(os.path.join(save, "summary.json"), summary)
    lines = [
        f"# Counterfactual pruning: {meta['task_name']} / {meta['model']}",
        "",
        f"- Playbook: `{meta['playbook_path']}` ({meta['num_rules']} rules)",
        f"- Valuation pool: {meta['pool_size']} held-out questions, full-playbook accuracy {meta['pool_full_acc']:.2%}",
        f"- Valuation: {meta['waves']} waves x {meta['groups_per_wave']} groups x {meta['batch_per_group']} questions, "
        f"group size {meta['group_size']}, beta={meta['beta']}, alpha={meta['alpha']}",
        f"- Test: {summary['n_test']} questions; CI = paired bootstrap 95% vs. full",
        "",
        "| Variant | Rules | Tokens | Token change | Accuracy | Diff vs full | 95% CI | W/L |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | :---: | :---: |",
    ]
    for name, e in summary["variants"].items():
        red = e["token_reduction_vs_full"]
        tok_change = "-" if red is None or name == "full" else f"-{red:.1%}"
        if "vs_full" in e:
            v = e["vs_full"]
            diff = f"{v['diff'] * 100:+.1f}"
            ci = f"[{v['ci_low'] * 100:+.1f}, {v['ci_high'] * 100:+.1f}]"
            wl = f"{v['wins']}/{v['losses']}"
        else:
            diff, ci, wl = "-", "-", "-"
        lines.append(f"| {name} | {e['num_rules']} | {e['tokens']} | {tok_change} | "
                     f"{e['accuracy']:.2%} ({e['correct']}) | {diff} | {ci} | {wl} |")
    with open(os.path.join(save, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    args = parse_args()
    os.makedirs(args.save_path, exist_ok=True)
    defaults = DEFAULT_DATA[args.task_name]
    val_files = args.val_data or defaults["val_data"]
    exclude_files = args.exclude_data if args.exclude_data is not None else defaults["exclude_data"]
    test_file = args.test_data or defaults["test_data"]

    with open(args.playbook_path, "r", encoding="utf-8") as f:
        ruleset = PlaybookRuleSet(f.read())
    print(f"Loaded playbook with {len(ruleset.bullet_ids)} rules "
          f"({count_tokens(ruleset.text)} tokens) from {args.playbook_path}")

    processor = DataProcessor(args.task_name)
    pool = build_pool(args.task_name, val_files, exclude_files, args.max_pool, args.seed)
    print(f"Valuation pool: {len(pool)} held-out questions")

    client, _, _ = initialize_clients(args.api_provider)
    limiter = AdaptiveConcurrencyLimiter(max_limit=args.workers, min_limit=args.min_workers)
    generator = Generator(RateLimitAwareClient(client, limiter), args.api_provider, args.model,
                          max_tokens=args.max_tokens)
    cache = CallCache(os.path.join(args.save_path, "call_cache.jsonl"))
    print(f"Call cache: {len(cache)} results loaded; max concurrency {args.workers}")

    full_correct = phase_full_baseline(args.save_path, pool, ruleset.text, generator, processor, args, cache, limiter)
    valuator = phase_valuation(args.save_path, pool, full_correct, ruleset, generator, processor, args, cache, limiter)
    variants = phase_build_variants(args.save_path, ruleset, valuator, args)

    meta = {
        "task_name": args.task_name, "model": args.model, "api_provider": args.api_provider,
        "playbook_path": args.playbook_path, "num_rules": len(ruleset.bullet_ids),
        "pool_size": len(pool), "pool_full_acc": sum(full_correct) / len(full_correct),
        "waves": args.waves, "groups_per_wave": args.groups_per_wave,
        "batch_per_group": args.batch_per_group,
        "group_size": args.group_size or UCBRuleValuator.default_group_size(len(ruleset.bullet_ids)),
        "beta": args.beta, "alpha": args.alpha, "prune_frac": args.prune_frac,
        "removed": {k: v["removed"] for k, v in variants.items()},
    }
    if args.skip_test:
        _dump(os.path.join(args.save_path, "summary.json"), meta)
        print("Skipping test evaluation (--skip_test)")
        return

    test = processor.process_task_data(load_data(test_file))
    if args.max_test:
        test = test[:args.max_test]
    summary = phase_test(args.save_path, test, variants, generator, processor, args, cache, limiter)
    write_report(args.save_path, summary, meta)


if __name__ == "__main__":
    main()
