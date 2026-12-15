# Post-Hoc Counterfactual Rule Pruning Experiments

This document summarizes the empirical validation of **post-hoc counterfactual rule pruning** (inspired by [RACE, arXiv:2612.03366](https://arxiv.org/abs/2612.03366)) across three LLMs (**`LongCat-2.5`**, **`Qwen3-14B`**, **`Qwen3.8-27B`**) and two financial reasoning benchmarks (**Formula 200** and **FiNER 441 / 1,764 tags**).

## 1. Method & Engineering Highlights

- **Grouped Leave-Out Valuation (`UCBRuleValuator`)**: Rather than dropping one rule at a time (O(M) cost), each valuation wave samples `G` rule groups of size `k`, evaluates the leave-out playbook on a held-out validation pool (`300` Formula / `498` FiNER questions), and updates per-rule empirical mean & UCB/LCB confidence bounds.
- **Pruning Variants (at ~33% rule reduction)**:
  - `full`: Unmodified best offline ACE playbook.
  - `low_lcb` *(ours)*: Prune rules with the lowest LCB marginal utility (least helpful / harmful rules).
  - `high_lcb` *(sanity control)*: Prune rules with the highest LCB marginal utility (should degrade performance if valuation is informative).
  - `random` *(chance control)*: Prune the same number of rules uniformly at random (3-seed control `42 / 123 / 2026` on `Qwen3-14B`).
  - `counts` *(heuristic baseline)*: Keep only rules with positive `helpful > harmful` counters.
- **Statistical Rigor**: Paired bootstrap 95% confidence intervals (2,000 resamples) over identical test questions, reporting both continuous tag-level accuracy (`TagAcc`) and strict full-question exact match (`Exact`) on FiNER.
- **Systems Optimizations**:
  - Resumable per-call JSONL cache (`CallCache`) + wave plans (`valuation_plans/wave_*.json`) + AIMD concurrency limiter.
  - **1-call-per-playbook Prefix-Cache Warmup** (`split_warmup_items`): primes KV prefix cache before concurrent fan-out, raising vLLM Prefix Cache hit rates to **93–94%** (`Qwen3-14B`) and **85–87%** (`Qwen3.8-27B`).
  - **`vllm` Provider Support**: OpenAI-compatible local/Colab vLLM serving (`VLLM_BASE_URL`, `VLLM_API_KEY`, `VLLM_ENABLE_THINKING=0`).

---

## 2. FiNER 441 Results (TagAcc & Exact Match, N = 441 / 1,764 tags)

### 2.1 `LongCat-2.5` (`102` rules / `10,697` tok, 5 waves × 10 × 30)
> Artifacts: [`results/pruning_longcat_finer/`](../results/pruning_longcat_finer/summary.md)

| Variant | Rules | Tokens | Token Δ | TagAcc | Δ vs Full (95% CI) | Exact Match | Exact Δ (95% CI) |
| :--- | ---: | ---: | ---: | ---: | :---: | ---: | :---: |
| `full` | 102 | 10,697 | — | 76.81% | — | 48.07% (212) | — |
| **`low_lcb` (ours)** | **68** | **7,235** | **-32.4%** | **78.34%** | **+1.53% `[-0.28, +3.34]`** | **51.25% (226)** | **+3.2% `[+0.2, +6.3]` ✅** |
| `random` (seed 42) | 68 | 7,077 | -33.8% | 77.44% | +0.62% `[-1.30, +2.55]` | 48.98% (216) | +0.9% `[-2.3, +4.1]` |
| `high_lcb` (control) | 68 | 7,173 | -32.9% | 76.13% | -0.68% `[-2.61, +1.25]` | 46.94% (207) | -1.1% `[-3.9, +1.8]` |

- **Strict monotonic ordering on BOTH metrics**: `low_lcb > random > full > high_lcb`.
- **Direct paired `low_lcb vs. high_lcb`**: TagAcc **`+2.21% [+0.06, +4.42]` ✅**, Exact **`+4.31% [+0.91, +7.71]` ✅**.

### 2.2 `Qwen3-14B` BF16 (`106` rules / `8,722` tok, 5 waves × 10 × 30)
> Artifacts: [`results/pruning_qwen3_14b/finer/`](../results/pruning_qwen3_14b/finer/summary.md) & [`random_3seeds.json`](../results/pruning_qwen3_14b/finer/random_3seeds.json)

| Variant | Rules | Tokens | Token Δ | TagAcc | Δ vs Full (95% CI) | Exact Match |
| :--- | ---: | ---: | ---: | ---: | :---: | ---: |
| `full` | 106 | 8,722 | — | 63.95% | — | 29.71% (131) |
| **`low_lcb` (ours)** | **71** | **5,989** | **-31.3%** | **62.53%** | **-1.42% `[-4.02, +1.25]`** | 26.53% (117) |
| `counts` | 23 | 1,819 | -79.1% | 61.85% | -2.10% `[-4.42, +0.23]` | 27.44% (121) |
| `random` (3-seed mean ± sd) | 71 | ~5,838 | -33.1% | **60.49% ± 1.36%** | `59.18% / 60.37% / 61.90%` | 27.59% mean |
| `high_lcb` (control) | 71 | 5,780 | -33.7% | 60.15% | -3.80% `[-6.24, -1.36]` ❌ | 27.21% (120) |

- **`low_lcb` is the ONLY 1/3 pruning variant without a statistically significant drop vs. `full`**, and beats **all 3 random seeds (3-0)** (`low_lcb vs. random(s42)` = **`+3.34% [+0.51, +6.18]` ✅**).

---

## 3. Formula 200 Results (Accuracy, N = 200)

### 3.1 `LongCat-2.5` (`102` rules / `12,252` tok, 8 waves × 10 × 30, pool `90.67%`)
> Artifacts: [`results/pruning_longcat_formula/`](../results/pruning_longcat_formula/summary.md)

| Variant | Rules | Tokens | Token Δ | Accuracy | Δ vs Full (95% CI) |
| :--- | ---: | ---: | ---: | ---: | :---: |
| `full` | 102 | 12,252 | — | 85.00% (170) | — |
| `counts` | 38 | 4,203 | -65.7% | **86.00% (172)** | +1.0% `[-2.5, +4.5]` |
| `low_lcb` | 68 | 8,343 | -31.9% | 85.00% (170) | +0.0% `[-3.5, +3.5]` |
| `high_lcb` | 68 | 7,783 | -36.5% | 84.00% (168) | -1.0% `[-5.0, +3.0]` |
| `random` (seed 42) | 68 | 8,201 | -33.1% | 83.50% (167) | -1.5% `[-5.0, +2.0]` |

### 3.2 `Qwen3-14B` BF16 (`36` rules / `3,267` tok, 8 waves × 6 × 30, pool `67.67%`)
> Artifacts: [`results/pruning_qwen3_14b/formula/`](../results/pruning_qwen3_14b/formula/summary.md) & [`random_3seeds.json`](../results/pruning_qwen3_14b/formula/random_3seeds.json)

| Variant | Rules | Tokens | Token Δ | Accuracy | Δ vs Full (95% CI) |
| :--- | ---: | ---: | ---: | ---: | :---: |
| `full` | 36 | 3,267 | — | 71.00% (142) | — |
| `counts` | 11 | 1,149 | -64.8% | 72.00% (144) | +1.00% `[-3.50, +5.50]` |
| `random` (3-seed mean ± sd) | 24 | ~2,172 | -33.5% | 71.83% ± 3.06% | `74.5% / 68.5% / 72.5%` |
| `low_lcb` | 24 | 2,287 | -30.0% | 71.00% (142) | +0.00% `[-3.50, +3.50]` |
| `high_lcb` | 24 | 2,086 | -36.1% | 69.00% (138) | -2.00% `[-5.50, +1.50]` |

*(3-seed random control confirmed that `seed=42`'s `74.5%` was single-seed variance; mean is `71.83% ± 3.06%`, statistically indistinguishable from `full` and `low_lcb`.)*

### 3.3 `Qwen3.8-27B` BF16 (Logged Run Summary)
- **Formula 200** (`70` rules / `6,555` tok, 5 waves × 8 × 30, pool `89.33%`):
  - `full`: **86.00% (172)** | `counts` (`46` rules, `-39.6%` tok): **85.50% (171)** `[-2.50, +1.00]` | `low_lcb` (`47` rules, `-36.5%` tok): **83.00% (166)** `[-6.00, -0.50]` | `high_lcb` (`47` rules, `-31.7%` tok): **83.00% (166)** `[-5.50, -1.00]` | `random` (`47` rules, `-33.1%` tok): **80.00% (160)** `[-9.50, -3.00]`.
  - Both `low_lcb` and `high_lcb` beat `random` by `+3.0%`, while `counts` nearly ties `full` because `46/70` rules carried positive counters.
- **FiNER 441** (`63` rules / `6,720` tok): Pre-reclaim logged `full` = `76.92%`, `counts` (`40` rules, `-38.1%` tok) = `76.93%`; raw JSON artifacts were lost during a Colab G4 idle reclaim and remain to be re-run when G4/H100 capacity opens.

---

## 4. Key Takeaways

1. **Counterfactual pruning shines on large, noisy playbooks (FiNER, 100+ rules)**: On both `LongCat-2.5` and `Qwen3-14B`, `low_lcb` cuts ~31–32% of playbook tokens while consistently outperforming both `high_lcb` and `random` (significant on `LongCat-2.5` Exact Match `+3.2%` and `Qwen3-14B` vs. `random` `+3.34%`).
2. **Ceiling effect on Formula 200**: When strong models (`LongCat-2.5`, `Qwen3.8-27B`) already sit near ~90% on the validation pool, 5–8 waves of leave-out probing produce weaker per-rule signal; in that regime, simple positive-counter filtering (`counts`) is a strong zero-cost baseline.
