# Counterfactual Rule Pruning (post-hoc)

This adds a post-hoc pruning tool for trained ACE playbooks. It estimates how much each bullet actually contributes to accuracy by **removing it and re-evaluating** (leave-out), and then drops the bullets with the lowest conservative utility.

It follows the rule-valuation idea of RACE ([Chen et al., arXiv:2612.03366](https://arxiv.org/abs/2612.03366)), applied to a frozen playbook rather than during training.

## Why

ACE tags bullets as `helpful` / `harmful` based on the LLM's own reflection. Most bullets are never tagged:

| Playbook | Bullets | helpful ≥ harmful, tagged | harmful > helpful | Never tagged |
| :--- | ---: | ---: | ---: | ---: |
| LongCat-2.5, Formula (offline, 3 epochs) | 102 | 38 | 2 | **62** |

Pruning by these counters removes many bullets that still help implicitly. Leave-out valuation measures that effect directly.

## Method

Files: [`ace/core/rule_valuation.py`](../ace/core/rule_valuation.py), [`eval/finance/prune_playbook.py`](../eval/finance/prune_playbook.py).

1. **Valuation pool**: held-out questions that do not appear in the train or test files (Formula: `formula_val_subset_300.jsonl`, 300 questions, 0 overlap with `formula_test.jsonl` / `formula_train_subset_500.jsonl`).
2. **Full baseline**: run the generator with the full playbook once on every pool question and cache per-question correctness.
3. **UCB-guided grouped leave-out**: each wave selects disjoint groups of `k = floor(sqrt(M))` bullets (never-probed bullets first, then highest UCB). Each group is removed and the generator is re-run on a random batch of pool questions.
   - Reward: `q = clip(0.5 + 0.5 * (acc_full - acc_without_group), 0, 1)`
   - Update every bullet in the group: `mu <- (1 - a) * mu + a * q` with `a = max(alpha, 1/n)`
   - Confidence bounds: `UCB/LCB = mu ± beta * sqrt(log(T + 1) / max(1, n))`
4. **Prune**: rank bullets by LCB and build variants:
   - `low_lcb`: remove the lowest-LCB third (the method)
   - `high_lcb`: remove the highest-LCB third (control, should hurt)
   - `random`: remove a random third (control)
   - `counts`: remove bullets with `harmful > helpful` or never tagged (naive baseline)
5. **Test**: evaluate all variants and the full playbook on the test set; report accuracy, playbook tokens and a **paired bootstrap 95% CI** of the accuracy difference vs. the full playbook.

Differences from RACE:
- Valuation is post-hoc on a frozen playbook, and each probe uses a batch of held-out questions instead of a single training sample (lower reward variance).
- The EMA step uses `max(alpha, 1/n)` so the neutral prior does not dominate when each bullet is probed only a few times.
- No tree-structured rollouts or gated curation; those apply to training and are out of scope here.

### Checkpointing and rate limits

Helpers: [`eval/finance/resumable.py`](../eval/finance/resumable.py).

- **Per-call cache**: every finished API call is appended (and fsynced) to `<save_path>/call_cache.jsonl`, keyed by `hash(playbook text) : hash(question)`. A killed run loses only the calls that were in flight; on restart, cached results are reused without an API call. Failed calls are not cached, so they are retried.
- **Wave plans**: each valuation wave's groups and question batches are written to `valuation_plans/wave_XXX.json` before the wave runs, so a run killed mid-wave resumes with the same probes.
- **Per-variant test files**: test variants run one at a time and each is saved to `test_results/<variant>.json` as soon as it finishes.
- **Adaptive concurrency**: `--workers` is the maximum number of in-flight requests. An AIMD limiter multiplies the limit by 0.7 on a rate-limit error (at most once per 10 s) and adds 1 after every 20 successful calls, never going below `--min_workers`. Back-off sleeps inside `llm.timed_llm_call` do not hold a slot.

Verified by killing a run mid-baseline (39/40 calls cached), resuming (`[cache] reused 39/40 results, 1 calls to run`), and re-running (`reused 40/40`, valuation `resumed 2 waves from log`, finished test variants `reused 20/20`).

## Usage

```bash
python -m eval.finance.prune_playbook \
    --task_name formula \
    --api_provider longcat \
    --model LongCat-2.5 \
    --playbook_path results/formula_longcat25_seed42/<run>/best_playbook.txt \
    --save_path results/pruning_longcat_formula \
    --waves 8 --groups_per_wave 10 --batch_per_group 30 --workers 96
```

Key options:

| Option | Default | Meaning |
| :--- | :--- | :--- |
| `--waves` | 15 | Valuation waves |
| `--groups_per_wave` | 4 | Disjoint leave-out groups per wave (10 × 10 covers all 102 bullets every wave) |
| `--batch_per_group` | 20 | Pool questions per probe |
| `--group_size` | `floor(sqrt(M))` | Bullets removed per probe |
| `--beta` / `--alpha` | 0.2 / 0.2 | UCB exploration / EMA step |
| `--prune_frac` | 1/3 | Share of bullets removed by `low_lcb` / `high_lcb` / `random` |
| `--variants` | all | Subset of `full low_lcb high_lcb random counts` |
| `--max_pool`, `--max_test` | 0 (all) | Caps for smoke tests |

Unit tests (offline, no API calls):

```bash
python -m unittest tests.test_rule_valuation -v
```

## Results

### Results: LongCat-2.5 on Formula

Setup: LongCat-2.5 offline playbook (`formula_longcat25_seed42`, 102 bullets, 12,252 tokens). Valuation pool: 300 held-out questions (full-playbook accuracy 90.67%). Valuation: 8 waves × 10 groups × 30 questions, group size 10 (≈8 probes per bullet, 2,400 calls). Test: full Formula test set (200 questions).

| Variant | Rules | Tokens | Token change | Accuracy | Diff vs full | 95% CI (paired bootstrap) | W/L |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| full | 102 | 12,252 | – | 85.0% (170) | – | – | – |
| low_lcb (method) | 68 | 8,343 | −31.9% | 85.0% (170) | +0.0 | [−3.5, +3.5] | 7/7 |
| high_lcb (control) | 68 | 7,783 | −36.5% | 84.0% (168) | −1.0 | [−5.0, +3.0] | 7/9 |
| random (control) | 68 | 8,201 | −33.1% | 83.5% (167) | −1.5 | [−5.0, +2.0] | 5/8 |
| counts (naive) | 38 | 4,203 | −65.7% | 86.0% (172) | +1.0 | [−2.5, +4.5] | 8/6 |

Findings:
- Removing the lowest-LCB third keeps accuracy unchanged (85.0%) with 32% fewer tokens.
- The ranking itself is **not** validated on this playbook: `low_lcb`, `high_lcb` and `random` differ by 1–3 questions, all inside the CI.
- The valuation signal was weak: removing a 10-bullet group lowered pool accuracy by 3.3 points on average (sd 4.5 across probes), and the final utilities span only 0.500–0.532. The pool is near ceiling (90.7%) and each bullet got ~8 probes.
- Counter-based pruning did **not** hurt here (86.0% with 38 bullets), unlike RACE's GDVBench result and our earlier FiNER ablation. Most bullets of this Formula playbook appear redundant for LongCat-2.5.

Next steps to get a discriminative ranking: larger groups or more probes per bullet, a valuation pool restricted to questions the full playbook gets wrong or answers inconsistently, and FiNER, where counter-based pruning previously lost accuracy.
